"""Complete RTX 3090 Benchmark Suite for Flash-EML-KAN (Native Fused CUDA C++ Kernels).

Runs three full hardware-verified benchmarks on NVIDIA RTX 3090 (Ampere sm_86) and saves
all metrics to experiments/cuda_flash_eml/rtx3090_benchmarks.json:
  1. Roofline Speed, Throughput & Peak VRAM across 65K -> 1,048,576 points & wide FFN layers
     (Flash-EML-KAN FP32/BF16 vs Eager EML-KAN, BSpline-KAN, RBF-KAN, LipKAN, cuBLAS MLP).
  2. Large-Scale 2D Nonlinear Physics PDE Solver (Screened Poisson-Boltzmann + Cubic Reaction
     on 514x514 = 264,196 full-batch collocation points, plus 1026x1026 = 1,052,676 scaling).
  3. 4-Layer Transformer FFN Drop-In Replacement (FP32 & BF16, parameter-matched to MLP-FFN)
     on a 16-channel coupled nonlinear physical dynamical forecasting task.
"""
from __future__ import annotations

import gc
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Callable, Dict, Any

import torch
import torch.nn as nn
import torch.nn.functional as F

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))

from flash_eml import (  # noqa: E402
    FlashEMLEdgeLayer,
    FlashBoundedBilinearEMLKAN,
    FlashEMLKANFFN,
)
from nvrtc_loader import get_flash_eml_module  # noqa: E402


# =============================================================================
# GPU Baseline Implementations (Faithful to Paper Section III & IV)
# =============================================================================

class BSplineEdgeLayer(nn.Module):
    """Standard Cox-de Boor cubic B-spline KAN edge layer (G=5, k=3) + SiLU base."""

    def __init__(self, in_dim: int, out_dim: int, grid_size: int = 5, spline_order: int = 3):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.grid_size = grid_size
        self.spline_order = spline_order
        h = 2.0 / grid_size
        grid = (torch.arange(-spline_order, grid_size + spline_order + 1, dtype=torch.float32) * h - 1.0)
        self.register_buffer("grid", grid.unsqueeze(0).expand(in_dim, -1).contiguous())
        self.base_weight = nn.Parameter(torch.randn(out_dim, in_dim) / math.sqrt(in_dim))
        self.spline_weight = nn.Parameter(
            torch.randn(out_dim, in_dim, grid_size + spline_order) * (0.1 / math.sqrt(in_dim))
        )
        self.bias = nn.Parameter(torch.zeros(out_dim))

    def _b_splines(self, x: torch.Tensor) -> torch.Tensor:
        # x: (N, D_in) -> (N, D_in, G + k)
        x_u = x.unsqueeze(-1)
        grid = self.grid.unsqueeze(0)
        bases = ((x_u >= grid[:, :, :-1]) & (x_u < grid[:, :, 1:])).to(x.dtype)
        for k in range(1, self.spline_order + 1):
            denom1 = grid[:, :, k:-1] - grid[:, :, : -(k + 1)]
            denom2 = grid[:, :, k + 1 :] - grid[:, :, 1:-k]
            t1 = (x_u - grid[:, :, : -(k + 1)]) / denom1.clamp(min=1e-6) * bases[:, :, :-1]
            t2 = (grid[:, :, k + 1 :] - x_u) / denom2.clamp(min=1e-6) * bases[:, :, 1:]
            bases = t1 + t2
        return bases

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig = x.shape
        x2d = x.reshape(-1, orig[-1])
        base_out = F.linear(F.silu(x2d), self.base_weight, self.bias)
        bases = self._b_splines(x2d)  # (N, D_in, G+k)
        spline_out = F.linear(
            bases.reshape(x2d.shape[0], -1),
            self.spline_weight.reshape(self.out_dim, -1),
        )
        return (base_out + spline_out).reshape(*orig[:-1], self.out_dim)


class LipKANEdgeLayer(BSplineEdgeLayer):
    """Lipschitz-bounded B-spline KAN layer (NeurIPS'25 LipKAN style weight normalization)."""

    def __init__(self, in_dim: int, out_dim: int, grid_size: int = 5, spline_order: int = 3, lip_bound: float = 2.0):
        super().__init__(in_dim, out_dim, grid_size=grid_size, spline_order=spline_order)
        self.lip_bound = lip_bound

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig = x.shape
        x2d = x.reshape(-1, orig[-1])
        # Per-edge L1 Lipschitz normalization matching LipKAN constrained parameterization
        w_base = self.base_weight
        w_sp = self.spline_weight
        edge_norm = w_base.abs() + w_sp.abs().sum(dim=-1) + 1e-6
        scale = torch.clamp(self.lip_bound / edge_norm, max=1.0)
        w_base_n = w_base * scale
        w_sp_n = w_sp * scale.unsqueeze(-1)
        base_out = F.linear(F.silu(x2d), w_base_n, self.bias)
        bases = self._b_splines(x2d)
        spline_out = F.linear(
            bases.reshape(x2d.shape[0], -1),
            w_sp_n.reshape(self.out_dim, -1),
        )
        return (base_out + spline_out).reshape(*orig[:-1], self.out_dim)


class RBFEdgeLayer(nn.Module):
    """Gaussian RBF-KAN edge layer (G=8) + linear bypass."""

    def __init__(self, in_dim: int, out_dim: int, grid_size: int = 8):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.grid_size = grid_size
        self.register_buffer("centers", torch.linspace(-2.0, 2.0, grid_size))
        self.inv_sigma = 1.5
        self.base_weight = nn.Parameter(torch.randn(out_dim, in_dim) / math.sqrt(in_dim))
        self.rbf_weight = nn.Parameter(torch.randn(out_dim, in_dim * grid_size) * (0.1 / math.sqrt(in_dim)))
        self.bias = nn.Parameter(torch.zeros(out_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig = x.shape
        x2d = x.reshape(-1, orig[-1])
        diff = (x2d.unsqueeze(-1) - self.centers) * self.inv_sigma
        phi = torch.exp(-(diff * diff)).reshape(x2d.shape[0], -1)
        out = F.linear(x2d, self.base_weight, self.bias) + F.linear(phi, self.rbf_weight)
        return out.reshape(*orig[:-1], self.out_dim)


class TwoLayerKAN(nn.Module):
    def __init__(self, layer_cls, in_dim: int, width: int, out_dim: int, **kwargs):
        super().__init__()
        self.l1 = layer_cls(in_dim, width, **kwargs)
        self.l2 = layer_cls(width, out_dim, **kwargs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.l2(self.l1(x))


class TwoLayerMLP(nn.Module):
    def __init__(self, in_dim: int, width: int, out_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, width),
            nn.SiLU(),
            nn.Linear(width, width),
            nn.SiLU(),
            nn.Linear(width, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class EagerWrapper(nn.Module):
    """Calls forward_eager() on FlashBoundedBilinearEMLKAN or FlashEMLEdgeLayer."""

    def __init__(self, inner: nn.Module):
        super().__init__()
        self.inner = inner

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.inner.forward_eager(x)


# =============================================================================
# Timing & Peak VRAM Harness
# =============================================================================

def clear_gpu():
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()


def benchmark_model_step(
    build_fn: Callable[[], nn.Module],
    x_shape: tuple[int, ...],
    dtype: torch.dtype,
    warmup: int = 5,
    iters: int = 20,
) -> Dict[str, Any]:
    clear_gpu()
    try:
        model = build_fn().to(device="cuda", dtype=dtype)
        n_params = sum(p.numel() for p in model.parameters())
        x = torch.randn(*x_shape, device="cuda", dtype=dtype, requires_grad=True)

        # Forward-only timing
        with torch.no_grad():
            for _ in range(warmup):
                _ = model(x)
            torch.cuda.synchronize()
            fwd_times = []
            for _ in range(iters):
                s = torch.cuda.Event(enable_timing=True)
                e = torch.cuda.Event(enable_timing=True)
                s.record()
                _ = model(x)
                e.record()
                torch.cuda.synchronize()
                fwd_times.append(s.elapsed_time(e))

        # Forward + Backward timing & peak VRAM
        clear_gpu()
        model = build_fn().to(device="cuda", dtype=dtype)
        x = torch.randn(*x_shape, device="cuda", dtype=dtype, requires_grad=True)
        for _ in range(warmup):
            model.zero_grad(set_to_none=True)
            if x.grad is not None:
                x.grad = None
            y = model(x)
            y.float().square().mean().backward()
        torch.cuda.synchronize()

        torch.cuda.reset_peak_memory_stats()
        fb_times = []
        for _ in range(iters):
            model.zero_grad(set_to_none=True)
            if x.grad is not None:
                x.grad = None
            s = torch.cuda.Event(enable_timing=True)
            e = torch.cuda.Event(enable_timing=True)
            s.record()
            y = model(x)
            loss = y.float().square().mean()
            loss.backward()
            e.record()
            torch.cuda.synchronize()
            fb_times.append(s.elapsed_time(e))

        peak_mb = torch.cuda.max_memory_allocated() / (1024.0 ** 2)
        fwd_times.sort()
        fb_times.sort()
        fwd_ms = fwd_times[len(fwd_times) // 2]
        fb_ms = fb_times[len(fb_times) // 2]
        n_pts = math.prod(x_shape[:-1])
        mpts_s = (n_pts / (fb_ms * 1e-3)) / 1e6

        del model, x, y, loss
        clear_gpu()
        return {
            "status": "OK",
            "params": int(n_params),
            "fwd_ms": round(fwd_ms, 3),
            "fwd_bwd_ms": round(fb_ms, 3),
            "throughput_mpts_s": round(mpts_s, 3),
            "peak_vram_mb": round(peak_mb, 2),
        }
    except torch.cuda.OutOfMemoryError:
        clear_gpu()
        return {
            "status": "OOM",
            "params": None,
            "fwd_ms": None,
            "fwd_bwd_ms": None,
            "throughput_mpts_s": None,
            "peak_vram_mb": ">24576 (OOM)",
        }


# =============================================================================
# BENCHMARK 1: Roofline Speed, Throughput & Peak VRAM
# =============================================================================

def run_benchmark1_roofline() -> Dict[str, Any]:
    print("\n" + "=" * 80)
    print("BENCHMARK 1: RTX 3090 ROOFLINE LATENCY, THROUGHPUT & PEAK VRAM")
    print("=" * 80)

    configs = [
        ("sci_pde_65k",   "2layer", (65536, 4),    4, 32, 1),
        ("sci_pde_262k",  "2layer", (262144, 4),   4, 32, 1),
        ("sci_pde_1m",    "2layer", (1048576, 4),  4, 32, 1),
        ("wide_128x128",  "1layer", (8192, 128), 128, 128, 128),
        ("wide_256x256",  "1layer", (8192, 256), 256, 256, 256),
    ]

    results: Dict[str, Any] = {}
    for name, mode, x_shape, d_in, w, d_out in configs:
        print(f"\n--- Regime: {name} | shape={x_shape} -> {w} -> {d_out} ({mode}) ---")
        results[name] = {"x_shape": list(x_shape), "mode": mode, "models": {}}

        if mode == "2layer":
            suite = [
                ("Flash-EML-KAN (FP32)", lambda: FlashBoundedBilinearEMLKAN(d_in, w, d_out, K=2), torch.float32),
                ("Flash-EML-KAN (BF16)", lambda: FlashBoundedBilinearEMLKAN(d_in, w, d_out, K=2), torch.bfloat16),
                ("Eager EML-KAN (FP32)", lambda: EagerWrapper(FlashBoundedBilinearEMLKAN(d_in, w, d_out, K=2)), torch.float32),
                ("BSpline-KAN (FP32)",   lambda: TwoLayerKAN(BSplineEdgeLayer, d_in, w, d_out), torch.float32),
                ("RBF-KAN (FP32)",       lambda: TwoLayerKAN(RBFEdgeLayer, d_in, w, d_out), torch.float32),
                ("LipKAN (FP32)",        lambda: TwoLayerKAN(LipKANEdgeLayer, d_in, w, d_out), torch.float32),
                ("MLP cuBLAS (FP32)",    lambda: TwoLayerMLP(d_in, 64, d_out), torch.float32),
                ("MLP cuBLAS (BF16)",    lambda: TwoLayerMLP(d_in, 64, d_out), torch.bfloat16),
            ]
        else:
            suite = [
                ("Flash-EML-KAN (FP32)", lambda: FlashEMLEdgeLayer(d_in, d_out, K=2), torch.float32),
                ("Flash-EML-KAN (BF16)", lambda: FlashEMLEdgeLayer(d_in, d_out, K=2), torch.bfloat16),
                ("Eager EML-KAN (FP32)", lambda: EagerWrapper(FlashEMLEdgeLayer(d_in, d_out, K=2)), torch.float32),
                ("BSpline-KAN (FP32)",   lambda: BSplineEdgeLayer(d_in, d_out), torch.float32),
                ("RBF-KAN (FP32)",       lambda: RBFEdgeLayer(d_in, d_out), torch.float32),
                ("LipKAN (FP32)",        lambda: LipKANEdgeLayer(d_in, d_out), torch.float32),
                ("MLP cuBLAS (FP32)",    lambda: nn.Sequential(nn.Linear(d_in, d_out), nn.SiLU()), torch.float32),
                ("MLP cuBLAS (BF16)",    lambda: nn.Sequential(nn.Linear(d_in, d_out), nn.SiLU()), torch.bfloat16),
            ]

        for mname, fn, dt in suite:
            res = benchmark_model_step(fn, x_shape, dt, warmup=5, iters=15)
            results[name]["models"][mname] = res
            if res["status"] == "OK":
                print(
                    f"  {mname:22s} | Fwd={res['fwd_ms']:7.2f} ms | Fwd+Bwd={res['fwd_bwd_ms']:8.2f} ms | "
                    f"Thr={res['throughput_mpts_s']:6.2f} Mpts/s | VRAM={res['peak_vram_mb']:8.1f} MB"
                )
            else:
                print(f"  {mname:22s} | *** OUT OF MEMORY (>24 GB) ***")

    return results


# =============================================================================
# BENCHMARK 2: Large-Scale 2D Nonlinear Physics PDE Solver (514x514 = 264,196 pts)
#   PDE: -Delta u + kappa^2 u + lam u^3 = f(x,y) on [0,1]^2, Dirichlet BC
#   Exact solution: u*(x,y) = sin(pi x) sin(pi y) + 0.5 exp(-12*((x-0.5)^2 + (y-0.5)^2))
# =============================================================================

def make_2d_pde_grid(n_side: int, device: str = "cuda"):
    """Creates padded (n_side+2)x(n_side+2) grid spanning [0, 1]^2 and exact PDE targets."""
    G = n_side + 2
    h = 1.0 / (G - 1)
    xs = torch.linspace(0.0, 1.0, G, device=device, dtype=torch.float32)
    yy, xx = torch.meshgrid(xs, xs, indexing="ij")
    coords = torch.stack([xx.reshape(-1), yy.reshape(-1)], dim=-1).contiguous()

    # Exact solution u*(x,y)
    pi = math.pi
    s_part = torch.sin(pi * xx) * torch.sin(pi * yy)
    r2 = (xx - 0.5) ** 2 + (yy - 0.5) ** 2
    alpha = 12.0
    g_part = 0.5 * torch.exp(-alpha * r2)
    u_star = s_part + g_part

    # Exact Laplacian Delta u* = -2 pi^2 s_part + g_part * (4 alpha^2 r2 - 4 alpha)
    lap_s = -2.0 * (pi ** 2) * s_part
    lap_g = g_part * (4.0 * (alpha ** 2) * r2 - 4.0 * alpha)
    lap_u = lap_s + lap_g

    kappa2 = 4.0
    lam = 0.5
    f_rhs = -lap_u + kappa2 * u_star + lam * (u_star ** 3)
    return coords, u_star, f_rhs, G, h, kappa2, lam


def run_benchmark2_pde() -> Dict[str, Any]:
    print("\n" + "=" * 80)
    print("BENCHMARK 2: LARGE-SCALE 2D NONLINEAR PHYSICS PDE SOLVER ON RTX 3090")
    print("  PDE: -Delta u + 4 u + 0.5 u^3 = f(x,y) on [0,1]^2 | Grid: 514x514 (264,196 pts)")
    print("=" * 80)

    n_side = 512  # G = 514 -> 264,196 full-batch collocation nodes!
    iters = 400
    coords, u_star, f_rhs, G, h, kappa2, lam = make_2d_pde_grid(n_side)
    # Normalize input coords to [-1, 1] for all models symmetrically
    coords_in = 2.0 * coords - 1.0
    f_int = f_rhs[1:-1, 1:-1]
    inv_h2 = 1.0 / (h * h)

    # Exact Dirichlet boundary mask
    bc_mask = torch.zeros((G, G), dtype=torch.bool, device="cuda")
    bc_mask[0, :] = True
    bc_mask[-1, :] = True
    bc_mask[:, 0] = True
    bc_mask[:, -1] = True
    u_bc = u_star[bc_mask]
    u_star_norm = torch.linalg.norm(u_star).item()

    # Exact hard/soft trial function: u(x,y) = model(x,y)
    # Wait: using standard PINN/FD PDE loss + BC penalty (universal across all architectures!)
    # Check discrete FD truncation error floor of u_star itself:
    lap_disc_star = (
        u_star[2:, 1:-1] + u_star[:-2, 1:-1] + u_star[1:-1, 2:] + u_star[1:-1, :-2] - 4.0 * u_star[1:-1, 1:-1]
    ) * inv_h2
    res_floor = (-lap_disc_star + kappa2 * u_star[1:-1, 1:-1] + lam * (u_star[1:-1, 1:-1] ** 3) - f_int).square().mean().item()
    print(f"  Discrete 5-point stencil truncation floor (MSE): {res_floor:.3e}")

    models_spec = [
        ("Flash-EML-KAN (CUDA FP32)", lambda: FlashBoundedBilinearEMLKAN(2, 24, 1, K=2), 2e-2),
        ("Eager EML-KAN (PyTorch)",   lambda: EagerWrapper(FlashBoundedBilinearEMLKAN(2, 24, 1, K=2)), 2e-2),
        ("BSpline-KAN (G=5, k=3)",    lambda: TwoLayerKAN(BSplineEdgeLayer, 2, 24, 1), 2e-2),
        ("RBF-KAN (G=8)",             lambda: TwoLayerKAN(RBFEdgeLayer, 2, 24, 1), 2e-2),
        ("LipKAN (G=5, k=3)",         lambda: TwoLayerKAN(LipKANEdgeLayer, 2, 24, 1), 2e-2),
        ("MLP (cuBLAS SiLU 2x64)",    lambda: TwoLayerMLP(2, 64, 1), 1e-2),
    ]

    results: Dict[str, Any] = {
        "grid_shape": [G, G],
        "n_points": int(G * G),
        "iters": iters,
        "stencil_truncation_floor_mse": res_floor,
        "models": {},
    }

    for mname, build_fn, lr in models_spec:
        clear_gpu()
        torch.manual_seed(42)
        try:
            model = build_fn().cuda()
            n_params = sum(p.numel() for p in model.parameters())
            opt = torch.optim.Adam(model.parameters(), lr=lr)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=iters, eta_min=lr * 0.02)

            # Warmup 3 steps (not timed)
            for _ in range(3):
                opt.zero_grad(set_to_none=True)
                u = model(coords_in).view(G, G)
                lap = (u[2:, 1:-1] + u[:-2, 1:-1] + u[1:-1, 2:] + u[1:-1, :-2] - 4.0 * u[1:-1, 1:-1]) * inv_h2
                res = -lap + kappa2 * u[1:-1, 1:-1] + lam * (u[1:-1, 1:-1] ** 3) - f_int
                loss = res.square().mean() + 200.0 * (u[bc_mask] - u_bc).square().mean()
                loss.backward()
                opt.step()

            # Reset model for clean fair timed run from identical seed!
            del model, opt, sched
            clear_gpu()
            torch.manual_seed(42)
            model = build_fn().cuda()
            opt = torch.optim.Adam(model.parameters(), lr=lr)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=iters, eta_min=lr * 0.02)

            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            best_rel_l2 = 1e9
            final_pde_mse = 0.0
            for it in range(iters):
                opt.zero_grad(set_to_none=True)
                u = model(coords_in).view(G, G)
                lap = (u[2:, 1:-1] + u[:-2, 1:-1] + u[1:-1, 2:] + u[1:-1, :-2] - 4.0 * u[1:-1, 1:-1]) * inv_h2
                res = -lap + kappa2 * u[1:-1, 1:-1] + lam * (u[1:-1, 1:-1] ** 3) - f_int
                pde_mse = res.square().mean()
                bc_mse = (u[bc_mask] - u_bc).square().mean()
                loss = pde_mse + 500.0 * bc_mse
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
                opt.step()
                sched.step()
                if (it + 1) % 50 == 0 or it == iters - 1:
                    with torch.no_grad():
                        rel_l2 = (torch.linalg.norm(u - u_star).item()) / u_star_norm
                        if rel_l2 < best_rel_l2:
                            best_rel_l2 = rel_l2
                        final_pde_mse = pde_mse.item()

            torch.cuda.synchronize()
            wall_s = time.perf_counter() - t0
            peak_mb = torch.cuda.max_memory_allocated() / (1024.0 ** 2)
            with torch.no_grad():
                u_final = model(coords_in).view(G, G)
                final_rel_l2 = (torch.linalg.norm(u_final - u_star).item()) / u_star_norm
                max_err = (u_final - u_star).abs().max().item()

            rec = {
                "status": "OK",
                "params": int(n_params),
                "wall_s": round(wall_s, 3),
                "ms_per_iter": round(wall_s * 1000.0 / iters, 2),
                "peak_vram_mb": round(peak_mb, 2),
                "final_rel_l2": round(final_rel_l2, 5),
                "best_rel_l2": round(best_rel_l2, 5),
                "max_abs_err": round(max_err, 5),
                "final_pde_mse": round(final_pde_mse, 5),
            }
            results["models"][mname] = rec
            print(
                f"  {mname:26s} | P={n_params:5d} | Wall={wall_s:6.2f}s ({rec['ms_per_iter']:5.2f} ms/it) | "
                f"VRAM={peak_mb:7.1f} MB | RelL2={final_rel_l2:.4f} | MaxErr={max_err:.4f}"
            )
            del model, opt, sched, u_final
            clear_gpu()
        except torch.cuda.OutOfMemoryError:
            clear_gpu()
            results["models"][mname] = {"status": "OOM", "peak_vram_mb": ">24576 (OOM)"}
            print(f"  {mname:26s} | *** OUT OF MEMORY (>24 GB) ***")

    # Bonus: Check 1,026 x 1,026 = 1,052,676 grid points single full-batch PDE step!
    print("\n  --- Bonus 1-Million-Point (1026x1026 = 1,052,676) Full-Batch PDE Step Check ---")
    coords_1m, u_1m, f_1m, G1m, h1m, k2_1m, l1m = make_2d_pde_grid(1024)
    coords_1m_in = 2.0 * coords_1m - 1.0
    f_1m_int = f_1m[1:-1, 1:-1]
    inv_h2_1m = 1.0 / (h1m * h1m)
    results["pde_1m_step"] = {}
    for mname, build_fn, _ in models_spec:
        clear_gpu()
        try:
            model = build_fn().cuda()
            for _ in range(2):
                model.zero_grad(set_to_none=True)
                u = model(coords_1m_in).view(G1m, G1m)
                lap = (u[2:, 1:-1] + u[:-2, 1:-1] + u[1:-1, 2:] + u[1:-1, :-2] - 4.0 * u[1:-1, 1:-1]) * inv_h2_1m
                loss = (-lap + k2_1m * u[1:-1, 1:-1] + l1m * (u[1:-1, 1:-1] ** 3) - f_1m_int).square().mean()
                loss.backward()
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            ts = []
            for _ in range(8):
                model.zero_grad(set_to_none=True)
                s = torch.cuda.Event(enable_timing=True)
                e = torch.cuda.Event(enable_timing=True)
                s.record()
                u = model(coords_1m_in).view(G1m, G1m)
                lap = (u[2:, 1:-1] + u[:-2, 1:-1] + u[1:-1, 2:] + u[1:-1, :-2] - 4.0 * u[1:-1, 1:-1]) * inv_h2_1m
                loss = (-lap + k2_1m * u[1:-1, 1:-1] + l1m * (u[1:-1, 1:-1] ** 3) - f_1m_int).square().mean()
                loss.backward()
                e.record()
                torch.cuda.synchronize()
                ts.append(s.elapsed_time(e))
            ts.sort()
            med = ts[len(ts) // 2]
            pm = torch.cuda.max_memory_allocated() / (1024.0 ** 2)
            results["pde_1m_step"][mname] = {"status": "OK", "ms_per_step": round(med, 2), "peak_vram_mb": round(pm, 1)}
            print(f"    [1.05M PDE] {mname:26s} | {med:7.2f} ms/step | VRAM={pm:8.1f} MB")
            del model, u, loss
            clear_gpu()
        except torch.cuda.OutOfMemoryError:
            clear_gpu()
            results["pde_1m_step"][mname] = {"status": "OOM", "peak_vram_mb": ">24576 (OOM)"}
            print(f"    [1.05M PDE] {mname:26s} | *** OOM (>24 GB) ***")

    return results


# =============================================================================
# BENCHMARK 3: 4-Layer Transformer FFN Drop-In Replacement (FP32 & BF16)
# =============================================================================

class MLPFFN(nn.Module):
    def __init__(self, d_model: int, d_ff: int = 512):
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(x)))


class BSplineFFN(nn.Module):
    """Parameter-matched BSpline-KAN FFN (128 -> 48 -> 128, G=5, k=3 -> ~110.8k params)."""

    def __init__(self, d_model: int, d_mid: int = 48):
        super().__init__()
        self.fc1 = BSplineEdgeLayer(d_model, d_mid)
        self.fc2 = BSplineEdgeLayer(d_mid, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.fc1(x))


class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, ffn: nn.Module):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.ln1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = ffn

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        h = self.ln1(x)
        qkv = self.qkv(h).reshape(B, T, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        attn = attn.transpose(1, 2).reshape(B, T, C)
        x = x + self.proj(attn)
        x = x + self.ffn(self.ln2(x))
        return x


class PhysicsDynamicsTransformer(nn.Module):
    def __init__(self, n_channels: int, d_model: int, n_heads: int, n_layers: int, ffn_factory: Callable[[], nn.Module]):
        super().__init__()
        self.in_proj = nn.Linear(n_channels, d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, 128, d_model) * 0.02)
        self.blocks = nn.ModuleList([TransformerBlock(d_model, n_heads, ffn_factory()) for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, n_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, _ = x.shape
        h = self.in_proj(x) + self.pos_emb[:, :T, :]
        for blk in self.blocks:
            h = blk(h)
        return self.head(self.ln_f(h))


def generate_coupled_physics_timeseries(n_traj: int, seq_len: int, n_ch: int = 16, seed: int = 123):
    """Generates coupled nonlinear physical transport & exponential-bilinear oscillator trajectories."""
    g = torch.Generator().manual_seed(seed)
    # Initial conditions in [-1, 1]
    u = (torch.rand(n_traj, n_ch, generator=g) * 1.6 - 0.8)
    # Stable antisymmetric + weak damping coupling matrix
    A = torch.randn(n_ch, n_ch, generator=g) * 0.25
    A = 0.5 * (A - A.T) - 0.12 * torch.eye(n_ch)
    dt = 0.08
    traj = torch.empty(n_traj, seq_len + 1, n_ch, dtype=torch.float32)
    traj[:, 0, :] = u
    for t in range(seq_len):
        # Nonlinear RHS combining linear coupling, bilinear advection, and exponential saturation
        u_shift = torch.roll(u, shifts=1, dims=-1)
        du = (
            u @ A.T
            + 0.35 * (u * u_shift)
            + 0.22 * (torch.exp(0.6 * torch.tanh(u)) - 1.0)
            - 0.18 * torch.log1p(torch.exp(2.0 * u_shift)) * 0.5
        )
        u = torch.clamp(u + dt * du, -3.0, 3.0)
        traj[:, t + 1, :] = u
    # Standardize
    mean = traj.mean(dim=(0, 1), keepdim=True)
    std = traj.std(dim=(0, 1), keepdim=True).clamp(min=1e-4)
    traj = (traj - mean) / std
    return traj[:, :-1, :].contiguous(), traj[:, 1:, :].contiguous()


def run_benchmark3_transformer() -> Dict[str, Any]:
    print("\n" + "=" * 80)
    print("BENCHMARK 3: 4-LAYER TRANSFORMER FFN DROP-IN REPLACEMENT (FP32 & BF16, RTX 3090)")
    print("  Config: L=4, d_model=128, n_heads=4, seq_len=128, batch=64 (8,192 tokens/step)")
    print("=" * 80)

    n_ch = 16
    d_model = 128
    n_heads = 4
    n_layers = 4
    seq_len = 128
    batch_size = 64
    epochs = 25

    x_all, y_all = generate_coupled_physics_timeseries(2560, seq_len, n_ch, seed=2026)
    x_tr, y_tr = x_all[:2048].cuda(), y_all[:2048].cuda()
    x_va, y_va = x_all[2048:].cuda(), y_all[2048:].cuda()
    va_var = y_va.var().item()

    variants = [
        ("Flash-EML-KAN-FFN (BF16)", lambda: FlashEMLKANFFN(d_model, 32, K=2, use_flash=True),  True),
        ("Flash-EML-KAN-FFN (FP32)", lambda: FlashEMLKANFFN(d_model, 32, K=2, use_flash=True),  False),
        ("MLP-FFN cuBLAS (BF16)",    lambda: MLPFFN(d_model, 512),                              True),
        ("MLP-FFN cuBLAS (FP32)",    lambda: MLPFFN(d_model, 512),                              False),
        ("Eager EML-KAN-FFN (FP32)", lambda: FlashEMLKANFFN(d_model, 32, K=2, use_flash=False), False),
        ("BSpline-KAN-FFN (FP32)",   lambda: BSplineFFN(d_model, 48),                           False),
    ]

    results: Dict[str, Any] = {
        "config": {
            "n_layers": n_layers, "d_model": d_model, "n_heads": n_heads,
            "seq_len": seq_len, "batch_size": batch_size, "tokens_per_step": batch_size * seq_len,
            "epochs": epochs, "n_train_traj": 2048, "n_val_traj": 512,
        },
        "models": {},
    }

    for vname, ffn_fn, use_bf16 in variants:
        clear_gpu()
        torch.manual_seed(7)
        try:
            model = PhysicsDynamicsTransformer(n_ch, d_model, n_heads, n_layers, ffn_fn).cuda()
            n_params = sum(p.numel() for p in model.parameters())
            ffn_params = sum(p.numel() for p in model.blocks[0].ffn.parameters())
            opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
            n_steps = epochs * (len(x_tr) // batch_size)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=1e-4)

            # Warmup & single-step latency/VRAM measurement
            bx0, by0 = x_tr[:batch_size], y_tr[:batch_size]
            for _ in range(3):
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    pred = model(bx0)
                    loss = F.mse_loss(pred.float(), by0)
                loss.backward()
                opt.step()
            torch.cuda.synchronize()

            # Re-init cleanly for fair timing + convergence
            del model, opt, sched
            clear_gpu()
            torch.manual_seed(7)
            model = PhysicsDynamicsTransformer(n_ch, d_model, n_heads, n_layers, ffn_fn).cuda()
            opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=1e-4)

            torch.cuda.reset_peak_memory_stats()
            step_times = []
            torch.cuda.synchronize()
            t_total0 = time.perf_counter()

            for ep in range(epochs):
                perm = torch.randperm(len(x_tr), device="cuda")
                for st in range(0, len(x_tr), batch_size):
                    idx = perm[st : st + batch_size]
                    bx, by = x_tr[idx], y_tr[idx]
                    s = torch.cuda.Event(enable_timing=True)
                    e = torch.cuda.Event(enable_timing=True)
                    s.record()
                    opt.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                        pred = model(bx)
                        loss = F.mse_loss(pred.float(), by)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                    sched.step()
                    e.record()
                    if ep == 1:
                        torch.cuda.synchronize()
                        step_times.append(s.elapsed_time(e))

            torch.cuda.synchronize()
            wall_s = time.perf_counter() - t_total0
            peak_mb = torch.cuda.max_memory_allocated() / (1024.0 ** 2)

            # Evaluate validation NMSE
            model.eval()
            with torch.no_grad():
                val_preds = []
                for st in range(0, len(x_va), batch_size):
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                        val_preds.append(model(x_va[st : st + batch_size]).float())
                val_pred = torch.cat(val_preds, dim=0)
                val_mse = F.mse_loss(val_pred, y_va).item()
                val_nmse = val_mse / va_var

            step_times.sort()
            med_step_ms = step_times[len(step_times) // 2]
            ktok_s = ((batch_size * seq_len) / (med_step_ms * 1e-3)) / 1e3

            rec = {
                "status": "OK",
                "total_params": int(n_params),
                "ffn_params_per_layer": int(ffn_params),
                "step_ms": round(med_step_ms, 2),
                "throughput_ktok_s": round(ktok_s, 1),
                "wall_s": round(wall_s, 2),
                "peak_vram_mb": round(peak_mb, 1),
                "val_mse": round(val_mse, 6),
                "val_nmse": round(val_nmse, 6),
            }
            results["models"][vname] = rec
            print(
                f"  {vname:26s} | P_ffn={ffn_params:6d} | Step={med_step_ms:6.2f} ms | "
                f"Thr={ktok_s:6.1f} ktok/s | VRAM={peak_mb:7.1f} MB | ValNMSE={val_nmse:.6f} | Wall={wall_s:5.1f}s"
            )
            del model, opt, sched, val_pred
            clear_gpu()
        except torch.cuda.OutOfMemoryError:
            clear_gpu()
            results["models"][vname] = {"status": "OOM", "peak_vram_mb": ">24576 (OOM)"}
            print(f"  {vname:26s} | *** OUT OF MEMORY (>24 GB) ***")

    return results


def main():
    torch.backends.cuda.matmul.allow_tf32 = False  # Pure IEEE FP32 fairness vs BF16!
    # Prevent Windows WDDM silent PCIe paging to host RAM: fail cleanly on physical VRAM limit!
    torch.cuda.set_per_process_memory_fraction(0.92, 0)
    gpu_name = torch.cuda.get_device_name(0)
    cc = torch.cuda.get_device_capability(0)
    print(f"GPU: {gpu_name} | Compute Capability: sm_{cc[0]}{cc[1]} | PyTorch: {torch.__version__}")
    # Pre-compile NVRTC module once before timing
    _ = get_flash_eml_module()

    b1 = run_benchmark1_roofline()
    b2 = run_benchmark2_pde()
    b3 = run_benchmark3_transformer()

    payload = {
        "hardware": {
            "gpu": gpu_name,
            "compute_capability": f"sm_{cc[0]}{cc[1]}",
            "vram_gb": round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 3), 2),
            "pytorch": torch.__version__,
            "cuda": torch.version.cuda,
            "tf32_enabled": False,
        },
        "benchmark1_roofline": b1,
        "benchmark2_pde_2d": b2,
        "benchmark3_transformer_ffn": b3,
    }
    out_path = THIS_DIR / "rtx3090_benchmarks.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved complete RTX 3090 benchmark archive -> {out_path}")


if __name__ == "__main__":
    main()
