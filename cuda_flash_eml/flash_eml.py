"""Flash-EML-KAN: PyTorch Autograd Modules backed by Native Fused CUDA C++ Kernels.

Provides:
  - FlashEMLEdgeLayer: Drop-in replacement for ConformalEMLEdgeLayer with O(N*(D_in+D_out))
    memory (zero 3D (N, D_in, D_out) intermediate materialization), FP32 and BF16 support,
    fused forward + recomputing analytical backward.
  - FlashBilinearAugment: Fused bounded bilinear cross-node augmentation p_r = psi(h_{2r})*psi(h_{2r+1}).
  - FlashBoundedBilinearEMLKAN: Deep or 2-layer Bounded Bilinear EML-KAN for large-scale PDEs
    and neural surrogates on GPU.
  - FlashEMLKANFFN: Drop-in Transformer Feed-Forward Network replacement using Flash-EML-KAN.
"""
from __future__ import annotations

import ctypes
import math
from typing import Optional

import torch
from torch import nn

from nvrtc_loader import get_flash_eml_module


def _c_ptr(t: torch.Tensor) -> ctypes.c_void_p:
    return ctypes.c_void_p(int(t.data_ptr()))


def _choose_split_n(N: int, D_in: int, D_out: int) -> int:
    n_edges = D_in * D_out
    if n_edges >= 656 or N < 2048:
        return 1
    target_blocks = 656
    sp = max(1, min(64, (target_blocks + n_edges - 1) // n_edges))
    max_sp = max(1, N // 1024)
    return min(sp, max_sp)


class _FlashEMLEdgeFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        w0: torch.Tensor,
        we: torch.Tensor,
        wl: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        c: torch.Tensor,
        d: torch.Tensor,
        bias: torch.Tensor,
        tau: float,
        beta: float,
        delta: float,
        use_bypass: bool,
    ) -> torch.Tensor:
        orig_shape = x.shape
        x2d = x.reshape(-1, orig_shape[-1]).contiguous()
        N, D_in = x2d.shape
        K, _, D_out = we.shape
        dtype = x2d.dtype
        if dtype not in (torch.float32, torch.bfloat16):
            raise TypeError(f"FlashEMLEdgeLayer supports float32 and bfloat16, got {dtype}")
        if K > 4:
            raise ValueError(f"FlashEMLEdgeLayer supports K <= 4, got K={K}")

        w0_c = w0.contiguous()
        we_c = we.contiguous()
        wl_c = wl.contiguous()
        a_c = a.contiguous()
        b_c = b.contiguous()
        c_c = c.contiguous()
        d_c = d.contiguous()
        bias_c = bias.contiguous()

        y2d = torch.empty((N, D_out), dtype=dtype, device=x2d.device)
        mod = get_flash_eml_module()
        sfx = "f32" if dtype == torch.float32 else "bf16"

        args = [
            _c_ptr(x2d), _c_ptr(w0_c), _c_ptr(we_c), _c_ptr(wl_c),
            _c_ptr(a_c), _c_ptr(b_c), _c_ptr(c_c), _c_ptr(d_c), _c_ptr(bias_c),
            _c_ptr(y2d),
            ctypes.c_int(N), ctypes.c_int(D_in), ctypes.c_int(D_out), ctypes.c_int(K),
            ctypes.c_float(1.0 / tau), ctypes.c_float(beta), ctypes.c_float(1.0 / beta),
            ctypes.c_float(delta), ctypes.c_int(1 if use_bypass else 0),
        ]
        if D_out >= 16:
            grid = ((N + 7) // 8, (D_out + 31) // 32, 1)
            block = (32, 8, 1)
            mod.launch(f"flash_eml_fwd_tiled_{sfx}", grid, block, args)
        else:
            grid = ((N + 7) // 8, D_out, 1)
            block = (32, 8, 1)
            mod.launch(f"flash_eml_fwd_narrow_{sfx}", grid, block, args)

        ctx.save_for_backward(x2d, w0_c, we_c, wl_c, a_c, b_c, c_c, d_c)
        ctx.meta = (orig_shape, tau, beta, delta, use_bypass, dtype)
        return y2d.reshape(*orig_shape[:-1], D_out)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x2d, w0_c, we_c, wl_c, a_c, b_c, c_c, d_c = ctx.saved_tensors
        orig_shape, tau, beta, delta, use_bypass, dtype = ctx.meta
        N, D_in = x2d.shape
        K, _, D_out = we_c.shape

        dy2d = grad_out.reshape(N, D_out).contiguous()
        if dy2d.dtype != dtype:
            dy2d = dy2d.to(dtype)

        mod = get_flash_eml_module()
        sfx = "f32" if dtype == torch.float32 else "bf16"

        # 1. Input gradient dX (zero atomics!)
        dx2d = None
        if ctx.needs_input_grad[0]:
            dx2d = torch.empty((N, D_in), dtype=dtype, device=x2d.device)
            args_x = [
                _c_ptr(x2d), _c_ptr(dy2d), _c_ptr(w0_c), _c_ptr(we_c), _c_ptr(wl_c),
                _c_ptr(a_c), _c_ptr(b_c), _c_ptr(c_c), _c_ptr(d_c), _c_ptr(dx2d),
                ctypes.c_int(N), ctypes.c_int(D_in), ctypes.c_int(D_out), ctypes.c_int(K),
                ctypes.c_float(1.0 / tau), ctypes.c_float(beta), ctypes.c_float(1.0 / beta),
                ctypes.c_float(delta), ctypes.c_int(1 if use_bypass else 0),
            ]
            if D_out >= 8:
                grid_x = ((N + 7) // 8, D_in, 1)
                block_x = (32, 8, 1)
                mod.launch(f"flash_eml_bwd_x_coalesced_{sfx}", grid_x, block_x, args_x)
            else:
                grid_x = ((N + 7) // 8, (D_in + 31) // 32, 1)
                block_x = (32, 8, 1)
                mod.launch(f"flash_eml_bwd_x_{sfx}", grid_x, block_x, args_x)

        # 2. Parameter gradients (accumulated in FP32 for precision!)
        need_w = any(ctx.needs_input_grad[1:8])
        dw0 = dwe = dwl = da = db = dc = dd = None
        if need_w:
            split_n = _choose_split_n(N, D_in, D_out)
            alloc = torch.zeros if split_n > 1 else torch.empty
            dw0_f = alloc((D_in, D_out), dtype=torch.float32, device=x2d.device)
            if not use_bypass:
                dw0_f.zero_()
            dwe_f = alloc((K, D_in, D_out), dtype=torch.float32, device=x2d.device)
            dwl_f = alloc((K, D_in, D_out), dtype=torch.float32, device=x2d.device)
            da_f  = alloc((K, D_in, D_out), dtype=torch.float32, device=x2d.device)
            db_f  = alloc((K, D_in, D_out), dtype=torch.float32, device=x2d.device)
            dc_f  = alloc((K, D_in, D_out), dtype=torch.float32, device=x2d.device)
            dd_f  = alloc((K, D_in, D_out), dtype=torch.float32, device=x2d.device)

            # Transpose to (D_in, N) and (D_out, N) for 100% unit-stride warp coalescing!
            x_t = x2d.t().contiguous()
            dy_t = dy2d.t().contiguous()
            args_w = [
                _c_ptr(x_t), _c_ptr(dy_t), _c_ptr(we_c), _c_ptr(wl_c),
                _c_ptr(a_c), _c_ptr(b_c), _c_ptr(c_c), _c_ptr(d_c),
                _c_ptr(dw0_f), _c_ptr(dwe_f), _c_ptr(dwl_f),
                _c_ptr(da_f), _c_ptr(db_f), _c_ptr(dc_f), _c_ptr(dd_f),
                ctypes.c_int(N), ctypes.c_int(D_in), ctypes.c_int(D_out), ctypes.c_int(K),
                ctypes.c_float(1.0 / tau), ctypes.c_float(beta), ctypes.c_float(1.0 / beta),
                ctypes.c_float(delta), ctypes.c_int(1 if use_bypass else 0), ctypes.c_int(split_n),
            ]
            mod.launch(f"flash_eml_bwd_w_{sfx}", (D_out, D_in, split_n), (256, 1, 1), args_w)
            del x_t, dy_t
            dw0 = dw0_f.to(dtype) if ctx.needs_input_grad[1] else None
            dwe = dwe_f.to(dtype) if ctx.needs_input_grad[2] else None
            dwl = dwl_f.to(dtype) if ctx.needs_input_grad[3] else None
            da  = da_f.to(dtype)  if ctx.needs_input_grad[4] else None
            db  = db_f.to(dtype)  if ctx.needs_input_grad[5] else None
            dc  = dc_f.to(dtype)  if ctx.needs_input_grad[6] else None
            dd  = dd_f.to(dtype)  if ctx.needs_input_grad[7] else None

        dbias = dy2d.float().sum(dim=0).to(dtype) if ctx.needs_input_grad[8] else None
        dx_out = dx2d.reshape(orig_shape) if dx2d is not None else None
        return dx_out, dw0, dwe, dwl, da, db, dc, dd, dbias, None, None, None, None


class _FlashBilinearAugFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, h: torch.Tensor, rho: float) -> torch.Tensor:
        orig_shape = h.shape
        h2d = h.reshape(-1, orig_shape[-1]).contiguous()
        N, W = h2d.shape
        M = W // 2
        dtype = h2d.dtype
        out2d = torch.empty((N, W + M), dtype=dtype, device=h2d.device)
        mod = get_flash_eml_module()
        sfx = "f32" if dtype == torch.float32 else "bf16"
        args = [
            _c_ptr(h2d), _c_ptr(out2d),
            ctypes.c_int(N), ctypes.c_int(W), ctypes.c_int(M), ctypes.c_float(1.0 / rho),
        ]
        mod.launch(f"flash_bilinear_aug_fwd_{sfx}", ((N + 7) // 8, 1, 1), (32, 8, 1), args)
        ctx.save_for_backward(h2d)
        ctx.meta = (orig_shape, rho, dtype)
        return out2d.reshape(*orig_shape[:-1], W + M)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (h2d,) = ctx.saved_tensors
        orig_shape, rho, dtype = ctx.meta
        N, W = h2d.shape
        M = W // 2
        g2d = grad_out.reshape(N, W + M).contiguous()
        if g2d.dtype != dtype:
            g2d = g2d.to(dtype)
        dh2d = torch.empty((N, W), dtype=dtype, device=h2d.device)
        mod = get_flash_eml_module()
        sfx = "f32" if dtype == torch.float32 else "bf16"
        args = [
            _c_ptr(h2d), _c_ptr(g2d), _c_ptr(dh2d),
            ctypes.c_int(N), ctypes.c_int(W), ctypes.c_int(M), ctypes.c_float(1.0 / rho),
        ]
        mod.launch(f"flash_bilinear_aug_bwd_{sfx}", ((N + 7) // 8, 1, 1), (32, 8, 1), args)
        return dh2d.reshape(orig_shape), None


class FlashEMLEdgeLayer(nn.Module):
    """Fused CUDA Bounded EML Operator-Edge Layer (FP32 / BF16, zero 3D intermediates)."""

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        K: int = 2,
        tau: float = 2.6,
        beta: float = 4.0,
        delta: float = 1e-5,
        use_bypass: bool = True,
    ):
        super().__init__()
        self.in_dim = int(in_dim)
        self.out_dim = int(out_dim)
        self.K = int(K)
        self.tau = float(tau)
        self.beta = float(beta)
        self.delta = float(delta)
        self.use_bypass = bool(use_bypass)

        s0 = 1.0 / math.sqrt(max(in_dim, 1))
        self.w0 = nn.Parameter(torch.randn(in_dim, out_dim) * (0.5 * s0))
        self.we = nn.Parameter(torch.randn(K, in_dim, out_dim) * (0.18 * s0 / math.sqrt(max(K, 1))))
        self.wl = nn.Parameter(torch.randn(K, in_dim, out_dim) * (0.18 * s0 / math.sqrt(max(K, 1))))
        if K == 1:
            a_init = torch.full((1, in_dim, out_dim), 0.55)
            b_init = torch.zeros(1, in_dim, out_dim)
            c_init = torch.full((1, in_dim, out_dim), 0.75)
            d_init = torch.full((1, in_dim, out_dim), 1.50)
        else:
            a_init = torch.linspace(-0.60, 0.60, K).view(K, 1, 1).repeat(1, in_dim, out_dim)
            b_init = torch.linspace(-0.30, 0.30, K).view(K, 1, 1).repeat(1, in_dim, out_dim)
            c_init = torch.linspace(0.50, 1.05, K).view(K, 1, 1).repeat(1, in_dim, out_dim)
            d_init = torch.linspace(1.10, 2.00, K).view(K, 1, 1).repeat(1, in_dim, out_dim)
        self.a = nn.Parameter(a_init + 0.08 * torch.randn_like(a_init))
        self.b = nn.Parameter(b_init + 0.08 * torch.randn_like(b_init))
        self.c = nn.Parameter(c_init + 0.08 * torch.randn_like(c_init))
        self.d = nn.Parameter(d_init + 0.08 * torch.randn_like(d_init))
        self.bias = nn.Parameter(torch.zeros(out_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.is_cuda and x.dtype in (torch.float32, torch.bfloat16):
            # Cast weights on the fly if running under torch.amp.autocast(bf16)
            dt = x.dtype
            w0 = self.w0 if self.w0.dtype == dt else self.w0.to(dt)
            we = self.we if self.we.dtype == dt else self.we.to(dt)
            wl = self.wl if self.wl.dtype == dt else self.wl.to(dt)
            a  = self.a  if self.a.dtype == dt  else self.a.to(dt)
            b  = self.b  if self.b.dtype == dt  else self.b.to(dt)
            c  = self.c  if self.c.dtype == dt  else self.c.to(dt)
            d  = self.d  if self.d.dtype == dt  else self.d.to(dt)
            bi = self.bias if self.bias.dtype == dt else self.bias.to(dt)
            return _FlashEMLEdgeFn.apply(x, w0, we, wl, a, b, c, d, bi, self.tau, self.beta, self.delta, self.use_bypass)
        return self.forward_eager(x)

    def forward_eager(self, x: torch.Tensor) -> torch.Tensor:
        """Exact reference PyTorch implementation (materializes 3D (N, D_in, D_out) tensors)."""
        orig_shape = x.shape
        x2d = x.reshape(-1, orig_shape[-1])
        z = x2d.unsqueeze(-1)
        acc = (z * self.w0.unsqueeze(0)) if self.use_bypass else torch.zeros(
            x2d.shape[0], self.in_dim, self.out_dim, dtype=x.dtype, device=x.device
        )
        for k in range(self.K):
            u = self.a[k].unsqueeze(0) * z + self.b[k].unsqueeze(0)
            v = self.c[k].unsqueeze(0) * z + self.d[k].unsqueeze(0)
            s = u / self.tau
            s2 = s * s
            ek = torch.exp(u * torch.rsqrt(torch.sqrt(1.0 + s2 * s2)))
            sp = torch.nn.functional.softplus(self.beta * v, threshold=40.0) / self.beta
            lk = torch.log(sp + self.delta)
            acc = acc + self.we[k].unsqueeze(0) * ek - self.wl[k].unsqueeze(0) * lk
        out = acc.sum(dim=1) + self.bias
        return out.reshape(*orig_shape[:-1], self.out_dim)

    def lip_reg(self) -> torch.Tensor:
        return (
            (self.we * self.a).square().mean()
            + (self.wl * self.c).square().mean()
            + 0.25 * (self.we.square().mean() + self.wl.square().mean())
            + 0.05 * (self.a.square().mean() + self.c.square().mean())
        )


def flash_bilinear_augment(h: torch.Tensor, rho: float = 2.8) -> torch.Tensor:
    if h.is_cuda and h.dtype in (torch.float32, torch.bfloat16):
        return _FlashBilinearAugFn.apply(h, rho)
    m = h.shape[-1] // 2
    u = h[..., 0 : 2 * m : 2]
    v = h[..., 1 : 2 * m : 2]
    su = u / rho
    sv = v / rho
    pu = u * torch.rsqrt(torch.sqrt(1.0 + (su * su) ** 2))
    pv = v * torch.rsqrt(torch.sqrt(1.0 + (sv * sv) ** 2))
    return torch.cat([h, pu * pv], dim=-1)


class FlashBoundedBilinearEMLKAN(nn.Module):
    """GPU-Fused Bounded Bilinear EML-KAN (supports multi-output & multi-layer PDE / FFN)."""

    def __init__(
        self,
        in_dim: int,
        width: int = 32,
        out_dim: int = 1,
        K: int = 2,
        tau: float = 2.6,
        beta: float = 4.0,
        rho: float = 2.8,
        delta: float = 1e-5,
        use_bilinear: bool = True,
    ):
        super().__init__()
        self.in_dim = in_dim
        self.width = width
        self.out_dim = out_dim
        self.rho = rho
        self.use_bilinear = bool(use_bilinear and width >= 2)
        self.n_pairs = (width // 2) if self.use_bilinear else 0
        self.layer1 = FlashEMLEdgeLayer(in_dim, width, K=K, tau=tau, beta=beta, delta=delta)
        self.layer2 = FlashEMLEdgeLayer(width + self.n_pairs, out_dim, K=K, tau=tau, beta=beta, delta=delta)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.layer1(x)
        if self.use_bilinear:
            h = flash_bilinear_augment(h, self.rho)
        return self.layer2(h)

    def forward_eager(self, x: torch.Tensor) -> torch.Tensor:
        h = self.layer1.forward_eager(x)
        if self.use_bilinear:
            m = self.n_pairs
            u = h[..., 0 : 2 * m : 2]
            v = h[..., 1 : 2 * m : 2]
            su, sv = u / self.rho, v / self.rho
            pu = u * torch.rsqrt(torch.sqrt(1.0 + (su * su) ** 2))
            pv = v * torch.rsqrt(torch.sqrt(1.0 + (sv * sv) ** 2))
            h = torch.cat([h, pu * pv], dim=-1)
        return self.layer2.forward_eager(h)

    def lip_reg(self) -> torch.Tensor:
        return self.layer1.lip_reg() + self.layer2.lip_reg()


class FlashEMLKANFFN(nn.Module):
    """Drop-in Transformer Feed-Forward Network using Flash-EML-KAN + Bounded Bilinear Mix."""

    def __init__(
        self,
        d_model: int,
        d_bottleneck: int = 32,
        K: int = 2,
        tau: float = 2.6,
        beta: float = 4.0,
        rho: float = 2.8,
        delta: float = 1e-5,
        dropout: float = 0.0,
        use_flash: bool = True,
    ):
        super().__init__()
        self.d_model = d_model
        self.d_bottleneck = d_bottleneck
        self.rho = rho
        self.use_flash = use_flash
        self.n_pairs = d_bottleneck // 2
        self.fc1 = FlashEMLEdgeLayer(d_model, d_bottleneck, K=K, tau=tau, beta=beta, delta=delta)
        self.fc2 = FlashEMLEdgeLayer(d_bottleneck + self.n_pairs, d_model, K=K, tau=tau, beta=beta, delta=delta)
        self.drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_flash:
            h = self.fc1(x)
            h = flash_bilinear_augment(h, self.rho)
            h = self.drop(h)
            return self.fc2(h)
        h = self.fc1.forward_eager(x)
        m = self.n_pairs
        u, v = h[..., 0 : 2 * m : 2], h[..., 1 : 2 * m : 2]
        pu = u * torch.rsqrt(torch.sqrt(1.0 + (u / self.rho) ** 4))
        pv = v * torch.rsqrt(torch.sqrt(1.0 + (v / self.rho) ** 4))
        h = torch.cat([h, pu * pv], dim=-1)
        h = self.drop(h)
        return self.fc2.forward_eager(h)

