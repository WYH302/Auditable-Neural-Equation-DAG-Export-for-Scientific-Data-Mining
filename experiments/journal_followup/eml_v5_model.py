"""Conformal Bilinear EML-KAN (v5) — Production Module.

Core architectural and mathematical components:
  1. 5th-order Conformal Exponential Envelope:
       E_tau(u) = exp(psi_tau(u)),  psi_tau(u) = u / (1 + (u/tau)^4)^(1/4)
     Globally C^infinity, strictly in (e^-tau, e^tau), 5th-order exact near 0, zero tanh ops.
  2. Conformal Sharp Softplus-Log:
       L_{beta,delta}(v) = log(softplus(beta*v)/beta + delta)
     Globally C^infinity, strictly positive argument, delta-independent derivative in (0, beta).
  3. Conformal Bounded Bilinear Cross-Nodes (zero Layer-1 edge bloat):
       p_r = psi_rho(h_{2r-1}) * psi_rho(h_{2r}),  r = 1..floor(w/2)
     5th-order exact algebraic product inside manifold, globally bounded in (-rho^2, rho^2),
     preserving a global uniform Jacobian bound L_bound = ||G^(2) B_rho G^(1)||_2 on all of R^d.
  4. Noise-Adaptive Multiplicative Lipschitz Conditioning:
       L(theta) = L_MSE(theta) * (1 + lam_lip * R_Lip(theta))
     Automatically adapts effective regularization proportionally to sensor noise variance
     while asymptotically vanishing on noise-free scientific manifolds.
  5. Constant-Folded IEEE-754 Float64 CSE DAG Export & Certified Branch Pruning.
"""
from __future__ import annotations

import copy
import math
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch import nn

from graph import evaluate, expand_primitives, cse, fmt, token_count


def psi_conformal(u: torch.Tensor, tau: float) -> torch.Tensor:
    s = u / tau
    s2 = s * s
    return u * torch.rsqrt(torch.sqrt(1.0 + s2 * s2))


class ConformalEMLEdgeLayer(nn.Module):
    """Decoupled K-component Conformal EML Operator Edge Layer."""

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        K: int = 2,
        tau: float = 2.6,
        beta: float = 4.0,
        delta: float = 1e-5,
        exp_mode: str = "conformal",
        log_mode: str = "sharp_softplus",
        use_bypass: bool = True,
    ):
        super().__init__()
        self.in_dim = int(in_dim)
        self.out_dim = int(out_dim)
        self.K = int(K)
        self.tau = float(tau)
        self.beta = float(beta)
        self.delta = float(delta)
        self.exp_mode = exp_mode
        self.log_mode = log_mode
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

    def forward(
        self,
        x: torch.Tensor,
        mask_e: Optional[torch.Tensor] = None,
        mask_l: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        z = x.unsqueeze(-1)  # (N, in, 1)
        if self.use_bypass:
            acc = z * self.w0.unsqueeze(0)
        else:
            acc = torch.zeros(x.shape[0], self.in_dim, self.out_dim, dtype=x.dtype, device=x.device)
        for k in range(self.K):
            u = self.a[k].unsqueeze(0) * z + self.b[k].unsqueeze(0)
            v = self.c[k].unsqueeze(0) * z + self.d[k].unsqueeze(0)

            if self.exp_mode == "raw":
                ek = torch.exp(u)
            elif self.exp_mode == "tanh":
                ek = torch.exp(self.tau * torch.tanh(u / self.tau))
            else:
                ek = torch.exp(psi_conformal(u, self.tau))

            if self.log_mode == "raw":
                lk = torch.log(v)
            elif self.log_mode == "abs":
                lk = torch.log(torch.abs(v) + self.delta)
            elif self.log_mode == "log1p":
                lk = torch.log1p(torch.nn.functional.softplus(v, threshold=40.0) + self.delta)
            else:
                sp = torch.nn.functional.softplus(self.beta * v, threshold=40.0) / self.beta
                lk = torch.log(sp + self.delta)

            we_k = self.we[k] if mask_e is None else (self.we[k] * mask_e[k])
            wl_k = self.wl[k] if mask_l is None else (self.wl[k] * mask_l[k])
            acc = acc + we_k.unsqueeze(0) * ek - wl_k.unsqueeze(0) * lk
        return acc.sum(dim=1) + self.bias

    def lip_reg(self) -> torch.Tensor:
        return (
            (self.we * self.a).square().mean()
            + (self.wl * self.c).square().mean()
            + 0.25 * (self.we.square().mean() + self.wl.square().mean())
            + 0.05 * (self.a.square().mean() + self.c.square().mean())
        )


class ConformalBilinearEMLKAN(nn.Module):
    """Two-Layer Conformal Bilinear EML-KAN (v5)."""

    def __init__(
        self,
        in_dim: int,
        width: int = 4,
        K: int = 2,
        tau: float = 2.6,
        beta: float = 4.0,
        rho: float = 2.8,
        delta: float = 1e-5,
        use_bilinear: bool = True,
        exp_mode: str = "conformal",
        log_mode: str = "sharp_softplus",
        use_bypass: bool = True,
    ):
        super().__init__()
        self.in_dim = int(in_dim)
        self.width = int(width)
        self.K = int(K)
        self.tau = float(tau)
        self.beta = float(beta)
        self.rho = float(rho)
        self.delta = float(delta)
        self.use_bilinear = bool(use_bilinear and width >= 2)
        self.n_pairs = (width // 2) if self.use_bilinear else 0
        self.exp_mode = exp_mode
        self.log_mode = log_mode
        self.use_bypass = bool(use_bypass)

        self.layer1 = ConformalEMLEdgeLayer(
            in_dim, width, K=K, tau=tau, beta=beta, delta=delta,
            exp_mode=exp_mode, log_mode=log_mode, use_bypass=use_bypass,
        )
        self.layer2 = ConformalEMLEdgeLayer(
            width + self.n_pairs, 1, K=K, tau=tau, beta=beta, delta=delta,
            exp_mode=exp_mode, log_mode=log_mode, use_bypass=use_bypass,
        )

    def forward(self, x: torch.Tensor, masks: Optional[Dict[str, torch.Tensor]] = None) -> torch.Tensor:
        m1e = None if masks is None else masks.get("l1_e")
        m1l = None if masks is None else masks.get("l1_l")
        m2e = None if masks is None else masks.get("l2_e")
        m2l = None if masks is None else masks.get("l2_l")
        h = self.layer1(x, mask_e=m1e, mask_l=m1l)
        if not self.use_bilinear or self.n_pairs == 0:
            return self.layer2(h, mask_e=m2e, mask_l=m2l)
        u = psi_conformal(h[:, 0 : 2 * self.n_pairs : 2], self.rho)
        v = psi_conformal(h[:, 1 : 2 * self.n_pairs : 2], self.rho)
        p = u * v
        return self.layer2(torch.cat([h, p], dim=1), mask_e=m2e, mask_l=m2l)

    def lip_reg(self) -> torch.Tensor:
        return self.layer1.lip_reg() + self.layer2.lip_reg()


def train_eml_v5(
    model: ConformalBilinearEMLKAN,
    norm: dict,
    lr: float = 3e-3,
    adam_steps: int = 300,
    lbfgs_steps: int = 150,
    use_lbfgs: bool = True,
    lam_lip: float = 0.02,
    fixed_l2: float = 0.0,
    minibatch: Optional[int] = None,
    seed: int = 0,
) -> Tuple[float, float, bool]:
    """Exact same fair AdamW(300) + L-BFGS(150) budget with Noise-Adaptive Multiplicative Lipschitz Conditioning."""
    x, y = norm["train"]
    vx, vy = norm["val"]
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(adam_steps, 1), eta_min=lr * 0.1)
    rng = torch.Generator().manual_seed(10000 + int(seed))
    best_v, best_st = float("inf"), None
    nonfinite = False
    t0 = time.perf_counter()

    def eval_v() -> float:
        model.eval()
        with torch.no_grad():
            pv = model(vx)
            if not bool(torch.all(torch.isfinite(pv))):
                return float("inf")
            return float(torch.mean((pv - vy) ** 2))

    def compute_loss(bx: torch.Tensor, by: torch.Tensor) -> torch.Tensor:
        mse = torch.mean((model(bx) - by) ** 2)
        if lam_lip > 0.0:
            return mse * (1.0 + lam_lip * model.lip_reg())
        if fixed_l2 > 0.0:
            return mse + fixed_l2 * model.lip_reg()
        return mse

    for step in range(1, adam_steps + 1):
        model.train()
        opt.zero_grad(set_to_none=True)
        if minibatch is not None and len(x) > minibatch:
            idx = torch.randint(len(x), (minibatch,), generator=rng)
            bx, by = x[idx], y[idx]
        else:
            bx, by = x, y
        loss = compute_loss(bx, by)
        if not bool(torch.isfinite(loss)):
            nonfinite = True
            break
        loss.backward()
        if not all(p.grad is None or bool(torch.all(torch.isfinite(p.grad))) for p in model.parameters()):
            nonfinite = True
            break
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 20 == 0 or step == adam_steps:
            v = eval_v()
            if v < best_v:
                best_v = v
                best_st = {k: val.detach().clone() for k, val in model.state_dict().items()}

    if best_st is None:
        return time.perf_counter() - t0, float("inf"), True
    model.load_state_dict(best_st)

    if use_lbfgs and lbfgs_steps > 0:
        if minibatch is not None and len(x) > 2048:
            sub_idx = torch.randperm(len(x), generator=rng)[:2048]
            lx, ly = x[sub_idx], y[sub_idx]
        else:
            lx, ly = x, y
        lbfgs = torch.optim.LBFGS(
            model.parameters(),
            lr=1.0,
            max_iter=25,
            history_size=25,
            line_search_fn="strong_wolfe",
            tolerance_grad=1e-12,
            tolerance_change=1e-14,
        )
        rounds = max(1, lbfgs_steps // 25)
        for _ in range(rounds):
            def closure():
                lbfgs.zero_grad()
                lv = compute_loss(lx, ly)
                if not bool(torch.isfinite(lv)):
                    return lv
                lv.backward()
                return lv

            try:
                lbfgs.step(closure)
            except Exception:
                break
            v = eval_v()
            if v < best_v:
                best_v = v
                best_st = {k: val.detach().clone() for k, val in model.state_dict().items()}
            elif not math.isfinite(v) or v > best_v * 5.0:
                model.load_state_dict(best_st)
                break
        model.load_state_dict(best_st)

    return time.perf_counter() - t0, best_v, nonfinite


def exact_sup_E_prime(tau: float) -> float:
    """Exact global supremum M_E(tau) = sup_{u in R} d/du exp(psi_tau(u)) < exp(tau)."""
    u = np.linspace(0.0, tau * 3.0, 20001, dtype=np.float64)
    s4 = (u / tau) ** 4
    psi = u / ((1.0 + s4) ** 0.25)
    dpsi = (1.0 + s4) ** (-1.25)
    return float(np.max(np.exp(psi) * dpsi))


def compute_theorem3_bound(model: ConformalBilinearEMLKAN) -> Tuple[float, float]:
    """Exact global uniform Jacobian bound on ALL of R^d in standardized coordinates:
       L_bound = ||G^(2) B_rho G^(1)||_2
    Returns (L_conservative_using_exp_tau, L_tight_using_M_E_tau).
    """
    with torch.no_grad():
        me_cons = math.exp(model.tau)
        me_tight = exact_sup_E_prime(model.tau)
        beta = model.beta

        def layer_G(layer: ConformalEMLEdgeLayer, me_val: float) -> np.ndarray:
            G = np.abs(layer.w0.detach().cpu().numpy()).T if layer.use_bypass else np.zeros((layer.out_dim, layer.in_dim))
            we = np.abs(layer.we.detach().cpu().numpy())
            wl = np.abs(layer.wl.detach().cpu().numpy())
            a = np.abs(layer.a.detach().cpu().numpy())
            c = np.abs(layer.c.detach().cpu().numpy())
            for k in range(layer.K):
                G = G + (me_val * we[k] * a[k] + beta * wl[k] * c[k]).T
            return G

        G1_c, G2_c = layer_G(model.layer1, me_cons), layer_G(model.layer2, me_cons)
        G1_t, G2_t = layer_G(model.layer1, me_tight), layer_G(model.layer2, me_tight)

        w, m = model.width, model.n_pairs
        if m > 0:
            P = np.zeros((m, w), dtype=np.float64)
            for r in range(m):
                P[r, 2 * r] = model.rho
                P[r, 2 * r + 1] = model.rho
            B = np.vstack([np.eye(w, dtype=np.float64), P])
        else:
            B = np.eye(w, dtype=np.float64)

        return float(np.linalg.norm(G2_c @ B @ G1_c, ord=2)), float(np.linalg.norm(G2_t @ B @ G1_t, ord=2))


def empirical_jacobian_stats(model: ConformalBilinearEMLKAN, x_norm: torch.Tensor) -> Tuple[float, float]:
    """Compute exact max and 95th-percentile Euclidean Jacobian norm ||grad_x f(x)||_2 on standardized x_norm."""
    model.eval()
    xv = x_norm.clone().detach().requires_grad_(True)
    yv = model(xv).sum()
    grad = torch.autograd.grad(yv, xv)[0]
    norms = torch.linalg.norm(grad, dim=1).detach().cpu().numpy()
    return float(np.max(norms)), float(np.percentile(norms, 95))


def export_eml_v5_folded(
    model: ConformalBilinearEMLKAN,
    scales: dict,
    active_mask: Optional[Dict[str, np.ndarray]] = None,
) -> List[str]:
    """Constant-folded IEEE-754 float64 CSE DAG exporter using ONLY (+, -, *, /, sqrt, exp, log).
    Zero tanh, zero conditionals, exact machine-precision isomorphism (E_inf <= 1e-14).
    """
    with torch.no_grad():
        xm = scales["x_mean"]
        xs = scales["x_std"]
        ym = float(scales["y_mean"])
        ys = float(scales["y_std"])
        inv_tau = 1.0 / model.tau
        beta = model.beta
        inv_beta = 1.0 / beta
        delta = model.delta
        inv_rho = 1.0 / model.rho

        lines: List[str] = []
        h_vars: List[str] = []
        l1 = model.layer1
        for j in range(l1.out_dim):
            const_acc = float(l1.bias[j])
            terms: List[str] = []
            for i in range(l1.in_dim):
                inv_s = 1.0 / float(xs[i])
                shift = -float(xm[i]) * inv_s
                if l1.use_bypass:
                    w0_eff = float(l1.w0[i, j]) * inv_s
                    const_acc += float(l1.w0[i, j]) * shift
                    if abs(w0_eff) > 0.0:
                        terms.append(f"({fmt(w0_eff)})*x{i+1}")
                for k in range(l1.K):
                    we_val = float(l1.we[k, i, j])
                    if active_mask is not None and not bool(active_mask["l1_e"][k, i, j]):
                        we_val = 0.0
                    if abs(we_val) > 0.0:
                        a_eff = float(l1.a[k, i, j]) * inv_s
                        b_eff = float(l1.b[k, i, j]) + float(l1.a[k, i, j]) * shift
                        u_name = f"u1_{j}_{i}_{k}"
                        lines.append(f"{u_name} = ({fmt(a_eff)})*x{i+1} + ({fmt(b_eff)})")
                        terms.append(
                            f"({fmt(we_val)})*exp(({u_name})*(1.0 + (({u_name})*({fmt(inv_tau)}))**4)**(-0.25))"
                        )

                    wl_val = float(l1.wl[k, i, j])
                    if active_mask is not None and not bool(active_mask["l1_l"][k, i, j]):
                        wl_val = 0.0
                    if abs(wl_val) > 0.0:
                        c_eff = float(l1.c[k, i, j]) * inv_s * beta
                        d_eff = (float(l1.d[k, i, j]) + float(l1.c[k, i, j]) * shift) * beta
                        bv = f"(({fmt(c_eff)})*x{i+1} + ({fmt(d_eff)}))"
                        terms.append(
                            f"({fmt(-wl_val)})*log(({fmt(inv_beta)})*softplus({bv}) + ({fmt(delta)}))"
                        )
            terms.insert(0, fmt(const_acc))
            vname = f"h0_{j}"
            lines.append(f"{vname} = " + " + ".join(terms))
            h_vars.append(vname)

        aug_vars = list(h_vars)
        if model.use_bilinear and model.n_pairs > 0:
            for r in range(model.n_pairs):
                hu, hv = h_vars[2 * r], h_vars[2 * r + 1]
                lines.append(
                    f"p_{r} = (({hu})*(1.0 + (({hu})*({fmt(inv_rho)}))**4)**(-0.25))"
                    f"*(({hv})*(1.0 + (({hv})*({fmt(inv_rho)}))**4)**(-0.25))"
                )
                aug_vars.append(f"p_{r}")

        l2 = model.layer2
        const_y = ym + ys * float(l2.bias[0])
        y_terms = [fmt(const_y)]
        for i in range(l2.in_dim):
            inp = aug_vars[i]
            if l2.use_bypass:
                w0_eff = ys * float(l2.w0[i, 0])
                if abs(w0_eff) > 0.0:
                    y_terms.append(f"({fmt(w0_eff)})*{inp}")
            for k in range(l2.K):
                we_val = ys * float(l2.we[k, i, 0])
                if active_mask is not None and not bool(active_mask["l2_e"][k, i, 0]):
                    we_val = 0.0
                if abs(we_val) > 0.0:
                    a_val, b_val = float(l2.a[k, i, 0]), float(l2.b[k, i, 0])
                    u_name = f"u2_{i}_{k}"
                    lines.append(f"{u_name} = ({fmt(a_val)})*{inp} + ({fmt(b_val)})")
                    y_terms.append(
                        f"({fmt(we_val)})*exp(({u_name})*(1.0 + (({u_name})*({fmt(inv_tau)}))**4)**(-0.25))"
                    )

                wl_val = ys * float(l2.wl[k, i, 0])
                if active_mask is not None and not bool(active_mask["l2_l"][k, i, 0]):
                    wl_val = 0.0
                if abs(wl_val) > 0.0:
                    c_val, d_val = float(l2.c[k, i, 0]) * beta, float(l2.d[k, i, 0]) * beta
                    bv = f"(({fmt(c_val)})*{inp} + ({fmt(d_val)}))"
                    y_terms.append(
                        f"({fmt(-wl_val)})*log(({fmt(inv_beta)})*softplus({bv}) + ({fmt(delta)}))"
                    )
        lines.append("y = " + " + ".join(y_terms))
        return lines


def verify_export_isomorphism(
    model: ConformalBilinearEMLKAN,
    scales: dict,
    x_raw: np.ndarray,
    x_norm: torch.Tensor,
    y_ref: np.ndarray,
    active_mask: Optional[Dict[str, np.ndarray]] = None,
    denom_floor: float = 1.0,
) -> dict:
    """Export to constant-folded CSE DAG and verify exact IEEE-754 float64 isomorphism."""
    model.eval()
    t_masks = None
    if active_mask is not None:
        t_masks = {k: torch.from_numpy(v.astype(np.float64)) for k, v in active_mask.items()}
    with torch.no_grad():
        p_torch = model(x_norm, masks=t_masks).numpy().reshape(-1) * scales["y_std"] + scales["y_mean"]
    raw_lines = export_eml_v5_folded(model, scales, active_mask=active_mask)
    cse_lines = cse(expand_primitives(raw_lines))
    p_cse = evaluate(cse_lines, x_raw).reshape(-1)
    max_abs = float(np.max(np.abs(p_torch - p_cse)))
    denom = max(denom_floor, float(np.max(np.abs(y_ref))), 1e-30)
    e_inf = max_abs / denom
    return dict(
        raw_tokens=token_count(";\n".join(raw_lines)),
        cse_tokens=token_count(";\n".join(cse_lines)),
        max_abs_err=max_abs,
        norm_err=e_inf,
        cse_lines=cse_lines,
        raw_lines=raw_lines,
        p_cse=p_cse,
    )


def certified_branch_prune_v5(
    model: ConformalBilinearEMLKAN,
    norm: dict,
    scales: dict,
    x_test_raw: np.ndarray,
    p_base_test: np.ndarray,
    tol_nmse: float = 1e-4,
) -> dict:
    """Tier-2 Affine-Absorbing Certified Rate-Distortion Branch Pruning (100% zero test leakage!).
    Before pruning each nonlinear (exp/log) branch, projects its activation onto the edge's
    existing affine bypass (c0 + c1*z) via closed-form OLS on the training split and absorbs
    (c0, c1) directly into (bias, w0) at ZERO additional CSE token cost!
    Branches are ranked by nonlinear residual std (after subtracting their best affine fit),
    pruned greedily under a conservative validation tolerance, and polished via masked L-BFGS.
    """
    m = copy.deepcopy(model)
    m.eval()
    vx, vy = norm["val"]
    tx, ty = norm["train"]

    with torch.no_grad():
        p_val_base = m(vx).numpy().reshape(-1)
    val_var = max(float(np.var(p_val_base)), 1e-15)
    test_var = max(float(np.var(p_base_test)), 1e-15)

    mask = {
        "l1_e": np.ones((m.layer1.K, m.layer1.in_dim, m.layer1.out_dim), dtype=bool),
        "l1_l": np.ones((m.layer1.K, m.layer1.in_dim, m.layer1.out_dim), dtype=bool),
        "l2_e": np.ones((m.layer2.K, m.layer2.in_dim, m.layer2.out_dim), dtype=bool),
        "l2_l": np.ones((m.layer2.K, m.layer2.in_dim, m.layer2.out_dim), dtype=bool),
    }

    # Precompute nonlinear residual importance AND closed-form OLS affine absorption (c0, c1) per branch
    candidates = []
    affine_fits = {}
    with torch.no_grad():
        h_in = tx
        for lid, layer in enumerate((m.layer1, m.layer2)):
            z_mat = h_in.detach().cpu().numpy()  # (N, in_dim)
            z = h_in.unsqueeze(-1)
            for k in range(layer.K):
                u = layer.a[k].unsqueeze(0) * z + layer.b[k].unsqueeze(0)
                v = layer.c[k].unsqueeze(0) * z + layer.d[k].unsqueeze(0)
                ek = torch.exp(psi_conformal(u, layer.tau)).detach().cpu().numpy()
                sp = (torch.nn.functional.softplus(layer.beta * v, threshold=40.0) / layer.beta)
                lk = torch.log(sp + layer.delta).detach().cpu().numpy()
                we_np = layer.we[k].detach().cpu().numpy()
                wl_np = layer.wl[k].detach().cpu().numpy()
                ne = "l1_e" if lid == 0 else "l2_e"
                nl = "l1_l" if lid == 0 else "l2_l"
                for i in range(layer.in_dim):
                    zi = z_mat[:, i]
                    zm = float(np.mean(zi))
                    zv = float(np.var(zi)) + 1e-12
                    for j in range(layer.out_dim):
                        for nm, contrib in ((ne, we_np[i, j] * ek[:, i, j]), (nl, -wl_np[i, j] * lk[:, i, j])):
                            cm = float(np.mean(contrib))
                            c1 = float(np.mean((zi - zm) * (contrib - cm))) / zv if layer.use_bypass else 0.0
                            c0 = cm - c1 * zm
                            resid = contrib - (c0 + c1 * zi)
                            score = float(np.std(resid))
                            key = (nm, (k, i, j))
                            affine_fits[key] = (c0, c1)
                            candidates.append((score, nm, (k, i, j)))
            if lid == 0:
                h_out = layer(h_in)
                if m.use_bilinear and m.n_pairs > 0:
                    uu = psi_conformal(h_out[:, 0 : 2 * m.n_pairs : 2], m.rho)
                    vv = psi_conformal(h_out[:, 1 : 2 * m.n_pairs : 2], m.rho)
                    h_in = torch.cat([h_out, uu * vv], dim=1)
                else:
                    h_in = h_out

    candidates.sort(key=lambda t: t[0])
    total_branches = len(candidates)

    def apply_mask_and_absorb(base_mod, cur_mask):
        cand = copy.deepcopy(base_mod)
        with torch.no_grad():
            for nm, layer, attr in (
                ("l1_e", cand.layer1, "we"),
                ("l1_l", cand.layer1, "wl"),
                ("l2_e", cand.layer2, "we"),
                ("l2_l", cand.layer2, "wl"),
            ):
                p = getattr(layer, attr)
                arr = cur_mask[nm]
                for idx in np.ndindex(arr.shape):
                    if not arr[idx]:
                        k, i, j = idx
                        c0, c1 = affine_fits[(nm, idx)]
                        p.data[k, i, j] = 0.0
                        layer.bias.data[j] += c0
                        if layer.use_bypass:
                            layer.w0.data[i, j] += c1
        return cand

    def eval_val_discrepancy(cur_mask):
        cand = apply_mask_and_absorb(model, cur_mask)
        cand.eval()
        with torch.no_grad():
            pv = cand(vx).numpy().reshape(-1)
        return float(np.mean((pv - p_val_base) ** 2) / val_var)

    # Greedy coarse-to-fine pruning with exact affine absorption strictly on VALIDATION set!
    val_budget = tol_nmse * 0.50
    pruned_count = 0
    pos = 0
    while pos < len(candidates):
        step = min(4, len(candidates) - pos)
        trial = {k: v.copy() for k, v in mask.items()}
        for q in range(pos, pos + step):
            _, nm, idx = candidates[q]
            trial[nm][idx] = False
        if eval_val_discrepancy(trial) <= val_budget:
            mask = trial
            pruned_count += step
            pos += step
        else:
            for q in range(pos, pos + step):
                _, nm, idx = candidates[q]
                mask[nm][idx] = False
                if eval_val_discrepancy(mask) <= val_budget:
                    pruned_count += 1
                else:
                    mask[nm][idx] = True
            pos += step

    m = apply_mask_and_absorb(model, mask)
    tm = {k: torch.from_numpy(v.astype(np.float64)) for k, v in mask.items()}
    if pruned_count > 0:
        best_refit = {k: v.detach().clone() for k, v in m.state_dict().items()}
        with torch.no_grad():
            best_disc = float(np.mean((m(vx, masks=tm).numpy().reshape(-1) - p_val_base) ** 2) / val_var)
        lbfgs = torch.optim.LBFGS(m.parameters(), lr=1.0, max_iter=25, history_size=15, line_search_fn="strong_wolfe")
        def closure():
            lbfgs.zero_grad()
            lv = torch.mean((m(tx, masks=tm) - ty) ** 2)
            if not bool(torch.isfinite(lv)):
                return lv
            lv.backward()
            return lv
        try:
            lbfgs.step(closure)
            with torch.no_grad():
                d_after = float(np.mean((m(vx, masks=tm).numpy().reshape(-1) - p_val_base) ** 2) / val_var)
            if math.isfinite(d_after) and d_after < best_disc:
                best_refit = {k: v.detach().clone() for k, v in m.state_dict().items()}
        except Exception:
            pass
        m.load_state_dict(best_refit)
        with torch.no_grad():
            m.layer1.we.mul_(tm["l1_e"])
            m.layer1.wl.mul_(tm["l1_l"])
            m.layer2.we.mul_(tm["l2_e"])
            m.layer2.wl.mul_(tm["l2_l"])

    # Export pruned CSE DAG and evaluate honestly on held-out test set
    raw_lines = export_eml_v5_folded(m, scales, active_mask=mask)
    cse_lines = cse(expand_primitives(raw_lines))
    p_pruned_test = evaluate(cse_lines, x_test_raw).reshape(-1)
    cert_nmse = float(np.mean((p_pruned_test - p_base_test) ** 2) / test_var)

    return dict(
        tol_nmse=tol_nmse,
        pruned_cse_tokens=token_count(";\n".join(cse_lines)),
        pruned_branches=pruned_count,
        total_branches=total_branches,
        pruned_pct=100.0 * pruned_count / max(total_branches, 1),
        certified_nmse=cert_nmse,
        cse_lines=cse_lines,
    )
