"""IEEE Transactions Master Upgrade Campaign (P5 + P6 + P7 + P8):
  - P5: Two additional modern KAN baselines (Wav-KAN: Mexican-hat wavelet KAN, rKAN: smooth Padé rational KAN)
        under the exact same fair two-stage AdamW(300) + L-BFGS(150) protocol across:
        * Clean 14-equation controlled suite (252 runs) + float64 CSE & E_inf verification + CPU throughput
        * 1% / 5% / 10% Gaussian sensor noise robustness (756 trainings, leak-free noisy train/val vs clean test/OOD)
        * 5-fold CV (140 folds) + paired Wilcoxon tests against EML-KAN
  - P6: Hyperparameter Sensitivity Analysis across tau in {1.5, 2.0, 2.5, 3.0, 4.0},
        delta in {1e-8, 1e-6, 1e-4, 1e-2}, and T in {1, 2, 3, 4} (462 float64 runs at w=4)
  - P7: Empirical Verification of Theorem 3 (Closed-form Global Lipschitz Constant L_net vs Empirical Max
        Jacobian Norm ||grad_x f(x)||_2 across ALL 7 architectures under clean and 10% sensor noise)
  - P8: Higher-Dimensional Scientific Scaling (d in {2, 4, 6, 8, 10}, clean & 5% sensor noise, 150 runs)
        + Multi-Tolerance Certified Pruning Rate-Distortion Curve (eps in {1e-2, 1e-3, 1e-4, 1e-5, 1e-6})

Saves strictly into experiments/results_v3_upgrade/ieee_trans/ without touching results_v2/ or official/.
"""
import json
import math
import os
import pathlib
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
from scipy.stats import wilcoxon
import torch
from torch import nn

HERE = pathlib.Path(__file__).resolve().parent
PROJ_EXP = HERE.parents[1]
sys.path.insert(0, str(HERE))

from datasets import FUNCTIONS
from models import MLP, RBFKAN
from ablation_and_cv import BSplineKAN, ChebyKAN
from upgrade_v3_official_part1 import (
    EMLKANv3, EMLKANv3Edge, make_dataset, train_model,
    export_eml_v3_folded, certified_prune_with_refit
)
from graph import evaluate, expand_primitives, cse, fmt, token_count

OFFICIAL_DIR = PROJ_EXP / "results_v3_upgrade" / "official"
OUT = PROJ_EXP / "results_v3_upgrade" / "ieee_trans"
OUT.mkdir(parents=True, exist_ok=True)


# =============================================================================
# P5 NEW MODERN KAN BASELINES: Wav-KAN (Mexican-hat) & rKAN (Smooth Padé [3/2])
# =============================================================================
class WavKANLayer(nn.Module):
    """Mexican-hat Wavelet KAN layer (Bozorgasl & Chen, 2024):
    psi(t) = (1 - t^2) * exp(-0.5 * t^2), t = (u - mu) / (softplus(s) + 0.1).
    Uses M=4 wavelets + SiLU linear bypass -> 13 params/edge (matches EML-KAN T=2!).
    """
    def __init__(self, in_dim, out_dim, num_wavelets=4):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.M = num_wavelets
        s0 = 1.0 / math.sqrt(max(in_dim, 1))
        self.w_base = nn.Parameter(torch.randn(in_dim, out_dim) * (0.4 * s0))
        self.w_wav = nn.Parameter(torch.randn(num_wavelets, in_dim, out_dim) * (0.25 * s0 / math.sqrt(num_wavelets)))
        centers = torch.linspace(-2.0, 2.0, num_wavelets).view(num_wavelets, 1, 1).repeat(1, in_dim, out_dim)
        self.mu = nn.Parameter(centers)
        self.log_s = nn.Parameter(torch.zeros(num_wavelets, in_dim, out_dim))
        self.bias = nn.Parameter(torch.zeros(out_dim))

    def forward(self, x):
        z = x.unsqueeze(-1)  # (N, in, 1)
        base = torch.nn.functional.silu(z) * self.w_base.unsqueeze(0)
        acc = base
        for m in range(self.M):
            scale = torch.nn.functional.softplus(self.log_s[m]).unsqueeze(0) + 0.1
            t = (z - self.mu[m].unsqueeze(0)) / scale
            psi = (1.0 - t * t) * torch.exp(-0.5 * t * t)
            acc = acc + self.w_wav[m].unsqueeze(0) * psi
        return acc.sum(dim=1) + self.bias


class WavKAN(nn.Module):
    def __init__(self, in_dim, width=4, num_wavelets=4):
        super().__init__()
        self.layer1 = WavKANLayer(in_dim, width, num_wavelets)
        self.layer2 = WavKANLayer(width, 1, num_wavelets)

    def forward(self, x):
        return self.layer2(self.layer1(x))


class RationalKANLayer(nn.Module):
    """Smooth Pole-Free Padé [4/4] Rational KAN layer (inspired by Aghaei rKAN, 2024):
    phi(u) = w0*u + (p0 + p1*u + p2*u^2 + p3*u^3 + p4*u^4) / (1 + (q1*u)^2 + (q2*u^2)^2).
    Strictly positive C-infinity denominator prevents poles/cusps under L-BFGS.
    """
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        s0 = 1.0 / math.sqrt(max(in_dim, 1))
        self.w0 = nn.Parameter(torch.randn(in_dim, out_dim) * (0.4 * s0))
        self.p = nn.Parameter(torch.zeros(5, in_dim, out_dim))
        with torch.no_grad():
            self.p[1].normal_(0.0, 0.3 * s0)
            self.p[2].normal_(0.0, 0.1 * s0)
        self.q = nn.Parameter(torch.full((2, in_dim, out_dim), 0.35))
        self.bias = nn.Parameter(torch.zeros(out_dim))

    def forward(self, x):
        u = x.unsqueeze(-1)  # (N, in, 1)
        u2 = u * u
        u3 = u2 * u
        u4 = u2 * u2
        num = (self.p[0].unsqueeze(0)
               + self.p[1].unsqueeze(0) * u
               + self.p[2].unsqueeze(0) * u2
               + self.p[3].unsqueeze(0) * u3
               + self.p[4].unsqueeze(0) * u4)
        den = 1.0 + (self.q[0].unsqueeze(0) * u).square() + (self.q[1].unsqueeze(0) * u2).square()
        edge = self.w0.unsqueeze(0) * u + num / den
        return edge.sum(dim=1) + self.bias


class RationalKAN(nn.Module):
    def __init__(self, in_dim, width=4):
        super().__init__()
        self.layer1 = RationalKANLayer(in_dim, width)
        self.layer2 = RationalKANLayer(width, 1)

    def forward(self, x):
        return self.layer2(self.layer1(x))


def export_wavkan_folded(model, scales):
    with torch.no_grad():
        d = len(scales["x_mean"])
        lines = [f"x{i+1}_norm = (x{i+1} - ({fmt(scales['x_mean'][i])}))/({fmt(scales['x_std'][i])})"
                 for i in range(d)]
        h = [f"x{i+1}_norm" for i in range(d)]
        for lid, layer in enumerate((model.layer1, model.layer2)):
            outs = []
            for j in range(layer.out_dim):
                terms = [fmt(float(layer.bias[j]))]
                for i in range(layer.in_dim):
                    inp = h[i]
                    wb = float(layer.w_base[i, j])
                    terms.append(f"({fmt(wb)})*({inp}/(1 + exp(-({inp}))))")
                    for m in range(layer.M):
                        ww = float(layer.w_wav[m, i, j])
                        mu = float(layer.mu[m, i, j])
                        sc = float(torch.nn.functional.softplus(layer.log_s[m, i, j])) + 0.1
                        inv_sc = 1.0 / sc
                        tv = f"wt{lid}_{j}_{i}_{m}"
                        lines.append(f"{tv} = ({fmt(inv_sc)})*({inp} - ({fmt(mu)}))")
                        terms.append(f"({fmt(ww)})*(1 - ({tv})**2)*exp(-0.5*({tv})**2)")
                hv = "y_norm" if lid == 1 else f"h{lid}_{j}"
                lines.append(f"{hv} = " + " + ".join(terms))
                outs.append(hv)
            h = outs
        lines.append(f"y = ({fmt(scales['y_std'])})*{h[0]} + ({fmt(scales['y_mean'])})")
        return lines


def export_rkan_folded(model, scales):
    with torch.no_grad():
        d = len(scales["x_mean"])
        lines = [f"x{i+1}_norm = (x{i+1} - ({fmt(scales['x_mean'][i])}))/({fmt(scales['x_std'][i])})"
                 for i in range(d)]
        h = [f"x{i+1}_norm" for i in range(d)]
        for lid, layer in enumerate((model.layer1, model.layer2)):
            outs = []
            for j in range(layer.out_dim):
                terms = [fmt(float(layer.bias[j]))]
                for i in range(layer.in_dim):
                    inp = h[i]
                    w0 = float(layer.w0[i, j])
                    p0, p1, p2, p3, p4 = [float(layer.p[k, i, j]) for k in range(5)]
                    q1sq = float(layer.q[0, i, j]) ** 2
                    q2sq = float(layer.q[1, i, j]) ** 2
                    terms.append(
                        f"({fmt(w0)})*{inp} + (({fmt(p0)}) + ({fmt(p1)})*{inp} + ({fmt(p2)})*({inp})**2 "
                        f"+ ({fmt(p3)})*({inp})**3 + ({fmt(p4)})*({inp})**4)/(1 + ({fmt(q1sq)})*({inp})**2 + ({fmt(q2sq)})*({inp})**4)"
                    )
                hv = "y_norm" if lid == 1 else f"h{lid}_{j}"
                lines.append(f"{hv} = " + " + ".join(terms))
                outs.append(hv)
            h = outs
        lines.append(f"y = ({fmt(scales['y_std'])})*{h[0]} + ({fmt(scales['y_mean'])})")
        return lines


# =============================================================================
# EML-KAN WITH CONFIGURABLE DELTA + ANALYTICAL THEOREM 3 LIPSCHITZ BOUND
# =============================================================================
class EMLKANv4Edge(EMLKANv3Edge):
    def __init__(self, in_dim, out_dim, edge_depth=2, tau=2.5, delta=1e-6):
        self.delta = float(delta)
        super().__init__(in_dim, out_dim, edge_depth=edge_depth, tau=tau,
                         exp_mode="unit_tanh", log_mode="softplus",
                         use_bypass=True, use_gate=True, gate_init=0.0, legacy_init=False)

    def log_term(self, v):
        return torch.log1p(torch.nn.functional.softplus(v) + self.delta)


class EMLKANv4(nn.Module):
    def __init__(self, in_dim, width=4, edge_depth=2, tau=2.5, delta=1e-6):
        super().__init__()
        self.layer1 = EMLKANv4Edge(in_dim, width, edge_depth, tau, delta)
        self.layer2 = EMLKANv4Edge(width, 1, edge_depth, tau, delta)

    def forward(self, x):
        return self.layer2(self.layer1(x))

    def regularization_loss(self):
        l1 = self.layer1.regularization_loss()
        l2 = self.layer2.regularization_loss()
        return tuple(a + b for a, b in zip(l1, l2))


def theorem3_lipschitz_bound(model, scales):
    """Exact closed-form Theorem 3 global input-to-output Lipschitz bound L_net in physical coordinates."""
    def layer_edge_L(layer):
        tau = layer.tau
        delta = getattr(layer, "delta", 1e-6)
        etau = math.exp(tau)
        inv_d = 1.0 / (1.0 + delta)
        w0 = layer.w0.detach().abs().numpy()  # (in, out)
        L_edge = w0.copy()
        prod = np.ones_like(w0)
        for t in range(layer.edge_depth):
            a_abs = layer.a[t].detach().abs().numpy()
            c_abs = layer.c[t].detach().abs().numpy()
            jac_t = a_abs * etau + c_abs * inv_d
            prod = prod * jac_t
            g = torch.sigmoid(layer.gate_logits[t]).detach().numpy() if layer.use_gate else 1.0
            w_abs = layer.w[t].detach().abs().numpy()
            L_edge = L_edge + g * w_abs * prod
        return L_edge  # (in, out)

    L1 = layer_edge_L(model.layer1)  # (d, m)
    L2 = layer_edge_L(model.layer2).reshape(-1)  # (m,)
    # Scale by input standardization 1/s_x and output inverse scaling s_y
    x_std = np.asarray(scales["x_std"], dtype=np.float64).reshape(-1, 1)
    y_std = float(scales["y_std"])
    L1_phys = L1 / x_std  # (d, m)
    # ||grad_x y_hat||_2 <= y_std * sum_j L2_j * ||L1_phys[:, j]||_2
    l2_norms = np.linalg.norm(L1_phys, axis=0)  # (m,)
    return float(y_std * np.sum(L2 * l2_norms))


def empirical_jacobian_stats(model, x_phys, scales):
    """Compute max and 95th-percentile empirical ||grad_x y_hat(x)||_2 over physical probe batch."""
    model.eval()
    xm = torch.tensor(scales["x_mean"], dtype=torch.float64)
    xs = torch.tensor(scales["x_std"], dtype=torch.float64)
    ys = float(scales["y_std"])
    x_t = torch.tensor(x_phys, dtype=torch.float64, requires_grad=True)
    y_hat = model((x_t - xm) / xs) * ys
    grads = torch.autograd.grad(y_hat.sum(), x_t, create_graph=False)[0].detach().numpy()
    norms = np.linalg.norm(grads, axis=1)
    norms = norms[np.isfinite(norms)]
    if len(norms) == 0:
        return float("nan"), float("nan")
    return float(np.max(norms)), float(np.percentile(norms, 95))


# =============================================================================
# JOB RUNNERS
# =============================================================================
def run_p5_clean_job(job):
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    dataset, seed, arch, width = job
    data, norm, scales = make_dataset(dataset, seed, noise_level=0.0)
    dim = data["train"][0].shape[1]
    torch.manual_seed(seed)
    m = WavKAN(dim, width=width).double() if arch == "wav_kan" else RationalKAN(dim, width=width).double()
    elapsed, val_mse, nonfin = train_model(m, norm, lr=3e-3, adam_steps=300, lbfgs_steps=150,
                                           use_lbfgs=True, reg_scale=0.0, gate_warmup_frac=0.5)
    m.eval()
    with torch.no_grad():
        p_te = m(norm["test"][0]).numpy().reshape(-1) * scales["y_std"] + scales["y_mean"]
        p_oo = m(norm["ood"][0]).numpy().reshape(-1) * scales["y_std"] + scales["y_mean"]
    y_te, y_oo = data["test"][1].reshape(-1), data["ood"][1].reshape(-1)
    te_nmse = float(np.mean((p_te - y_te) ** 2) / max(float(np.var(y_te)), 1e-15)) if np.all(np.isfinite(p_te)) else float("nan")
    oo_nmse = float(np.mean((p_oo - y_oo) ** 2) / max(float(np.var(y_oo)), 1e-15)) if np.all(np.isfinite(p_oo)) else float("nan")

    raw_lines = export_wavkan_folded(m, scales) if arch == "wav_kan" else export_rkan_folded(m, scales)
    exp_lines = expand_primitives(raw_lines)
    cse_lines = cse(exp_lines)
    raw_tok = token_count("\n".join(exp_lines))
    cse_tok = token_count("\n".join(cse_lines))
    eval_y = evaluate(cse_lines, data["test"][0])
    max_abs = float(np.max(np.abs(eval_y - p_te)))
    norm_err = max_abs / max(1.0, float(np.max(np.abs(p_te))))
    return dict(
        dataset=dataset, seed=seed, arch=arch, width=width,
        params=sum(p.numel() for p in m.parameters()), seconds=elapsed,
        val_nmse=val_mse, test_nmse=te_nmse, test_r2=1.0 - te_nmse, ood_nmse=oo_nmse,
        nonfinite=bool(nonfin or not math.isfinite(te_nmse)),
        raw_tokens=raw_tok, cse_tokens=cse_tok, norm_err=norm_err
    )


def run_p5_noise_job(job):
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    dataset, seed, noise, arch = job
    data, norm, scales = make_dataset(dataset, seed, noise_level=noise)
    dim = data["train"][0].shape[1]
    best = None
    for w in (2, 4, 8):
        torch.manual_seed(seed)
        m = WavKAN(dim, width=w).double() if arch == "wav_kan" else RationalKAN(dim, width=w).double()
        elapsed, val_mse, _ = train_model(m, norm, lr=3e-3, adam_steps=300, lbfgs_steps=150,
                                          use_lbfgs=True, reg_scale=0.0, gate_warmup_frac=0.5)
        if best is None or val_mse < best["val_mse"]:
            m.eval()
            with torch.no_grad():
                p_te = m(norm["test"][0]).numpy().reshape(-1) * scales["y_std"] + scales["y_mean"]
                p_oo = m(norm["ood"][0]).numpy().reshape(-1) * scales["y_std"] + scales["y_mean"]
            y_te, y_oo = data["test"][1].reshape(-1), data["ood"][1].reshape(-1)
            te_nmse = float(np.mean((p_te - y_te) ** 2) / max(float(np.var(y_te)), 1e-15))
            oo_nmse = float(np.mean((p_oo - y_oo) ** 2) / max(float(np.var(y_oo)), 1e-15))
            best = dict(dataset=dataset, seed=seed, noise=noise, arch=arch, width=w,
                        val_mse=val_mse, test_nmse=te_nmse, ood_nmse=oo_nmse, seconds=elapsed)
    return best


def run_p5_cv_job(job):
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    dataset, fold, arch = job
    dim, fn, _ = FUNCTIONS[dataset]
    rng = np.random.default_rng(42 + list(FUNCTIONS.keys()).index(dataset))
    X = rng.uniform(0.15, 2.0, size=(2000, dim)).astype(np.float64)
    Y = np.asarray(fn(X), dtype=np.float64).reshape(-1, 1)
    idx = np.arange(2000)
    fs = 400
    te_idx = idx[fold * fs:(fold + 1) * fs]
    rem = np.concatenate([idx[:fold * fs], idx[(fold + 1) * fs:]])
    tr_idx, va_idx = rem[:1200], rem[1200:]
    xm, xs = X[tr_idx].mean(axis=0), np.maximum(X[tr_idx].std(axis=0), 1e-12)
    ym, ys = float(Y[tr_idx].mean()), max(float(Y[tr_idx].std()), 1e-12)
    norm = dict(
        train=(torch.from_numpy((X[tr_idx] - xm) / xs), torch.from_numpy((Y[tr_idx] - ym) / ys)),
        val=(torch.from_numpy((X[va_idx] - xm) / xs), torch.from_numpy((Y[va_idx] - ym) / ys)),
        test=(torch.from_numpy((X[te_idx] - xm) / xs), torch.from_numpy((Y[te_idx] - ym) / ys)),
    )
    torch.manual_seed(fold)
    m = WavKAN(dim, width=4).double() if arch == "wav_kan" else RationalKAN(dim, width=4).double()
    elapsed, _, _ = train_model(m, norm, lr=3e-3, adam_steps=300, lbfgs_steps=150,
                                use_lbfgs=True, reg_scale=0.0, gate_warmup_frac=0.5)
    m.eval()
    with torch.no_grad():
        p_te = m(norm["test"][0]).numpy().reshape(-1) * ys + ym
    y_te = Y[te_idx].reshape(-1)
    te_nmse = float(np.mean((p_te - y_te) ** 2) / max(float(np.var(y_te)), 1e-15))
    return dict(dataset=dataset, fold=fold, arch=arch, test_nmse=te_nmse, seconds=elapsed)


def run_p6_sens_job(job):
    """Hyperparameter sensitivity sweep at w=4: (tau, delta, T)."""
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    dataset, seed, tag, tau, delta, depth = job
    data, norm, scales = make_dataset(dataset, seed, noise_level=0.0)
    dim = data["train"][0].shape[1]
    torch.manual_seed(seed)
    m = EMLKANv4(dim, width=4, edge_depth=depth, tau=tau, delta=delta).double()
    elapsed, val_mse, nonfin = train_model(m, norm, lr=3e-3, adam_steps=300, lbfgs_steps=150,
                                           use_lbfgs=True, reg_scale=1.0, gate_warmup_frac=0.5)
    m.eval()
    with torch.no_grad():
        p_te = m(norm["test"][0]).numpy().reshape(-1) * scales["y_std"] + scales["y_mean"]
        p_oo = m(norm["ood"][0]).numpy().reshape(-1) * scales["y_std"] + scales["y_mean"]
    y_te, y_oo = data["test"][1].reshape(-1), data["ood"][1].reshape(-1)
    te_nmse = float(np.mean((p_te - y_te) ** 2) / max(float(np.var(y_te)), 1e-15))
    oo_nmse = float(np.mean((p_oo - y_oo) ** 2) / max(float(np.var(y_oo)), 1e-15))
    L_bound = theorem3_lipschitz_bound(m, scales)
    emp_max, emp_p95 = empirical_jacobian_stats(m, np.vstack([data["test"][0][:256], data["ood"][0][:256]]), scales)
    return dict(
        dataset=dataset, seed=seed, tag=tag, tau=tau, delta=delta, depth=depth,
        test_nmse=te_nmse, ood_nmse=oo_nmse, L_bound=L_bound,
        emp_jac_max=emp_max, emp_jac_p95=emp_p95,
        bound_holds=bool(emp_max <= L_bound * (1.0 + 1e-9)), seconds=elapsed
    )


def run_p7_lip_job(job):
    """Empirical Jacobian & Theorem 3 Verification across ALL 7 architectures (clean & 10% noise)."""
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    dataset, seed, noise, arch = job
    data, norm, scales = make_dataset(dataset, seed, noise_level=noise)
    dim = data["train"][0].shape[1]
    torch.manual_seed(seed)
    if arch == "mlp":
        m = MLP(dim, width=8, depth=2).double(); reg_s = 0.0
    elif arch == "bspline":
        m = BSplineKAN(dim, width=4).double(); reg_s = 0.0
    elif arch == "cheby":
        m = ChebyKAN(dim, width=4).double(); reg_s = 0.0
    elif arch == "rbf":
        m = RBFKAN(dim, width=4, grid_size=16).double(); reg_s = 1.0
    elif arch == "wav_kan":
        m = WavKAN(dim, width=4).double(); reg_s = 0.0
    elif arch == "rkan":
        m = RationalKAN(dim, width=4).double(); reg_s = 0.0
    else:
        m = EMLKANv4(dim, width=4, edge_depth=2, tau=2.5, delta=1e-6).double(); reg_s = 1.0
    train_model(m, norm, lr=3e-3, adam_steps=300, lbfgs_steps=150,
                use_lbfgs=True, reg_scale=reg_s, gate_warmup_frac=0.5)
    emp_id_max, emp_id_p95 = empirical_jacobian_stats(m, data["test"][0][:400], scales)
    emp_oo_max, emp_oo_p95 = empirical_jacobian_stats(m, data["ood"][0][:400], scales)
    L_bound = theorem3_lipschitz_bound(m, scales) if arch == "eml_kan" else None
    return dict(
        dataset=dataset, seed=seed, noise=noise, arch=arch,
        emp_id_max=emp_id_max, emp_id_p95=emp_id_p95,
        emp_oo_max=emp_oo_max, emp_oo_p95=emp_oo_p95,
        L_bound=L_bound,
        bound_holds=bool(max(emp_id_max, emp_oo_max) <= L_bound * (1.0 + 1e-9)) if L_bound is not None else None
    )


def make_highdim_dataset(dim, seed, noise_level=0.0):
    """Coupled high-dimensional scientific transport law on [0.15, 2.0]^d vs OOD [0.05, 3.0]^d."""
    rng = np.random.default_rng(seed * 997 + dim * 53 + int(noise_level * 100))
    def fn(x):
        s = np.zeros(x.shape[0], dtype=np.float64)
        for k in range(dim // 2):
            a = x[:, 2 * k]
            b = x[:, 2 * k + 1]
            s += 0.8 * np.exp(-0.55 * a) * np.log(1.3 * b + 0.8) + 0.45 * ((a + 0.25) ** 0.65) * ((b + 0.30) ** -0.35)
        return s / math.sqrt(dim)

    data = {}
    for split, n in (("train", 2000), ("val", 800), ("test", 1000), ("ood", 1000)):
        low, high = (0.05, 3.0) if split == "ood" else (0.15, 2.0)
        x = rng.uniform(low, high, size=(n, dim)).astype(np.float64)
        y = fn(x).reshape(-1, 1)
        data[split] = (x, y)
    ys0 = max(float(np.std(data["train"][1])), 1e-12)
    if noise_level > 0.0:
        nrng = np.random.default_rng(seed * 7771 + dim * 131 + int(noise_level * 1000))
        for split in ("train", "val"):
            x, y = data[split]
            data[split] = (x, y + nrng.normal(0.0, noise_level * ys0, size=y.shape))
    tx, ty = data["train"]
    xm, xs = tx.mean(axis=0), np.maximum(tx.std(axis=0), 1e-12)
    ym, ys = float(ty.mean()), max(float(ty.std()), 1e-12)
    norm = {k: (torch.from_numpy((x - xm) / xs), torch.from_numpy((y - ym) / ys)) for k, (x, y) in data.items()}
    scales = dict(x_mean=xm.tolist(), x_std=xs.tolist(), y_mean=ym, y_std=ys)
    return data, norm, scales


def run_p8_highdim_job(job):
    """Higher-dimensional scaling job (d in {2, 4, 6, 8, 10}, clean & 5% noise)."""
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    dim, seed, noise, arch = job
    data, norm, scales = make_highdim_dataset(dim, seed, noise_level=noise)
    torch.manual_seed(seed)
    if arch == "mlp":
        m = MLP(dim, width=16, depth=2).double(); reg_s = 0.0
    elif arch == "bspline":
        m = BSplineKAN(dim, width=4).double(); reg_s = 0.0
    elif arch == "cheby":
        m = ChebyKAN(dim, width=4).double(); reg_s = 0.0
    elif arch == "rbf":
        m = RBFKAN(dim, width=4, grid_size=16).double(); reg_s = 1.0
    elif arch == "eml_kan":
        m = EMLKANv4(dim, width=4, edge_depth=2, tau=2.5, delta=1e-6).double(); reg_s = 1.0
    elapsed, val_mse, nonfin = train_model(m, norm, lr=3e-3, adam_steps=300, lbfgs_steps=100,
                                           use_lbfgs=True, reg_scale=reg_s, gate_warmup_frac=0.5)
    m.eval()
    with torch.no_grad():
        p_te = m(norm["test"][0]).numpy().reshape(-1) * scales["y_std"] + scales["y_mean"]
        p_oo = m(norm["ood"][0]).numpy().reshape(-1) * scales["y_std"] + scales["y_mean"]
    y_te, y_oo = data["test"][1].reshape(-1), data["ood"][1].reshape(-1)
    te_nmse = float(np.mean((p_te - y_te) ** 2) / max(float(np.var(y_te)), 1e-15))
    oo_nmse = float(np.mean((p_oo - y_oo) ** 2) / max(float(np.var(y_oo)), 1e-15))
    nparams = sum(p.numel() for p in m.parameters())
    # Exact strict CSE token count on EML-KAN & MLP & RBF at clean
    cse_tok = None
    if noise == 0.0 and arch == "eml_kan":
        cse_tok = token_count("\n".join(cse(expand_primitives(export_eml_v3_folded(m, scales)))))
    return dict(
        dim=dim, seed=seed, noise=noise, arch=arch, params=nparams,
        test_nmse=te_nmse, ood_nmse=oo_nmse, cse_tokens=cse_tok, seconds=elapsed
    )


def run_p8_rd_job(job):
    """Multi-tolerance certified pruning rate-distortion curve (eps in 1e-2..1e-6) on 42 selected EML-KAN models."""
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    dataset, seed, width = job
    data, norm, scales = make_dataset(dataset, seed, noise_level=0.0)
    dim = data["train"][0].shape[1]
    torch.manual_seed(seed)
    m = EMLKANv3(dim, width=width, edge_depth=2, tau=2.5, exp_mode="unit_tanh",
                 log_mode="softplus", use_bypass=True, use_gate=True, gate_init=0.0).double()
    train_model(m, norm, lr=3e-3, adam_steps=300, lbfgs_steps=150,
                use_lbfgs=True, reg_scale=1.0, gate_warmup_frac=0.5)
    m.eval()
    with torch.no_grad():
        p_te = m(norm["test"][0]).numpy().reshape(-1) * scales["y_std"] + scales["y_mean"]
    strict_tok = token_count("\n".join(cse(expand_primitives(export_eml_v3_folded(m, scales)))))
    y_te = data["test"][1].reshape(-1)
    base_nmse = float(np.mean((p_te - y_te) ** 2) / max(float(np.var(y_te)), 1e-15))
    curve = {}
    for tol in (1e-2, 1e-3, 1e-4, 1e-5, 1e-6):
        pr = certified_prune_with_refit(m, norm, scales, data["test"][0], p_te, tol_nmse=tol)
        curve[f"{tol:.0e}"] = dict(
            pruned_cse_tokens=pr["pruned_cse_tokens"],
            pruned_stages=pr["pruned_stages"],
            total_stages=pr["total_stages"],
            certified_nmse=pr["certified_nmse"],
        )
    return dict(dataset=dataset, seed=seed, width=width, base_test_nmse=base_nmse,
                strict_cse_tokens=strict_tok, curve=curve)


def benchmark_extra_throughput():
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    x = torch.randn(1000, 1, dtype=torch.float64)
    out = {}
    for name, m, flops in [
        ("wav_kan", WavKAN(1, width=8, num_wavelets=4).double(), 736),
        ("rkan",    RationalKAN(1, width=8).double(), 448),
    ]:
        m.eval()
        with torch.no_grad():
            for _ in range(20):
                _ = m(x)
            t0 = time.perf_counter()
            reps = 200
            for _ in range(reps):
                _ = m(x)
            dt = (time.perf_counter() - t0) / reps
        params = sum(p.numel() for p in m.parameters())
        out[name] = dict(params=params, kb=round(params * 8 / 1024, 2), flops=flops,
                         thru_k_per_s=round(1.0 / dt, 1))
    return out


if __name__ == "__main__":
    t_all = time.perf_counter()
    datasets_list = list(FUNCTIONS.keys())
    ctrl_v3 = json.loads((OFFICIAL_DIR / "controlled_all.json").read_text(encoding="utf-8"))
    noise_v3 = json.loads((OFFICIAL_DIR / "noise_all.json").read_text(encoding="utf-8"))
    cv_v3 = json.loads((OFFICIAL_DIR / "cv_all.json").read_text(encoding="utf-8"))

    # -------------------------------------------------------------------------
    # P5: Wav-KAN & rKAN (Clean 252 + Noise 252 jobs + CV 140)
    # -------------------------------------------------------------------------
    p5_clean_jobs = [(d, s, a, w) for d in datasets_list for s in (0, 1, 2)
                     for a in ("wav_kan", "rkan") for w in (2, 4, 8)]
    p5_noise_jobs = [(d, s, n, a) for d in datasets_list for s in (0, 1, 2)
                     for n in (0.01, 0.05, 0.10) for a in ("wav_kan", "rkan")]
    p5_cv_jobs = [(d, f, a) for d in datasets_list for f in range(5) for a in ("wav_kan", "rkan")]

    print(f"[P5] Running Wav-KAN & rKAN: clean={len(p5_clean_jobs)}, noise_jobs={len(p5_noise_jobs)} (x3w), cv={len(p5_cv_jobs)}...", flush=True)
    with ProcessPoolExecutor(max_workers=8) as pool:
        p5_clean = list(pool.map(run_p5_clean_job, p5_clean_jobs))
        print(f"  P5 clean done ({time.perf_counter()-t_all:.1f}s)", flush=True)
        p5_noise = list(pool.map(run_p5_noise_job, p5_noise_jobs))
        print(f"  P5 noise done ({time.perf_counter()-t_all:.1f}s)", flush=True)
        p5_cv = list(pool.map(run_p5_cv_job, p5_cv_jobs))
        print(f"  P5 CV done ({time.perf_counter()-t_all:.1f}s)", flush=True)

    (OUT / "p5_clean.json").write_text(json.dumps(p5_clean, indent=2), encoding="utf-8")
    (OUT / "p5_noise.json").write_text(json.dumps(p5_noise, indent=2), encoding="utf-8")
    (OUT / "p5_cv.json").write_text(json.dumps(p5_cv, indent=2), encoding="utf-8")

    # -------------------------------------------------------------------------
    # P6: Hyperparameter Sensitivity (tau, delta, T)
    # -------------------------------------------------------------------------
    sens_grid = [
        ("tau_1.5",  1.5, 1e-6, 2),
        ("tau_2.0",  2.0, 1e-6, 2),
        ("default",  2.5, 1e-6, 2),
        ("tau_3.0",  3.0, 1e-6, 2),
        ("tau_4.0",  4.0, 1e-6, 2),
        ("del_1e-8", 2.5, 1e-8, 2),
        ("del_1e-4", 2.5, 1e-4, 2),
        ("del_1e-2", 2.5, 1e-2, 2),
        ("T_1",      2.5, 1e-6, 1),
        ("T_3",      2.5, 1e-6, 3),
        ("T_4",      2.5, 1e-6, 4),
    ]
    p6_jobs = [(d, s, tag, tau, delta, T) for d in datasets_list for s in (0, 1, 2)
               for (tag, tau, delta, T) in sens_grid]
    print(f"[P6] Running Hyperparameter Sensitivity: {len(p6_jobs)} runs...", flush=True)
    with ProcessPoolExecutor(max_workers=8) as pool:
        p6_res = list(pool.map(run_p6_sens_job, p6_jobs))
    print(f"  P6 sensitivity done ({time.perf_counter()-t_all:.1f}s)", flush=True)
    (OUT / "p6_sensitivity.json").write_text(json.dumps(p6_res, indent=2), encoding="utf-8")

    # -------------------------------------------------------------------------
    # P7: Theorem 3 Empirical Lipschitz & Jacobian Verification (all 7 archs)
    # -------------------------------------------------------------------------
    p7_jobs = [(d, s, n, a) for d in datasets_list for s in (0, 1, 2)
               for n in (0.0, 0.10)
               for a in ("mlp", "bspline", "cheby", "rbf", "wav_kan", "rkan", "eml_kan")]
    print(f"[P7] Running Theorem 3 Lipschitz Verification across 7 archs: {len(p7_jobs)} runs...", flush=True)
    with ProcessPoolExecutor(max_workers=8) as pool:
        p7_res = list(pool.map(run_p7_lip_job, p7_jobs))
    print(f"  P7 Lipschitz verification done ({time.perf_counter()-t_all:.1f}s)", flush=True)
    (OUT / "p7_lipschitz.json").write_text(json.dumps(p7_res, indent=2), encoding="utf-8")

    # -------------------------------------------------------------------------
    # P8: High-Dimensional Scaling (d=2,4,6,8,10) + Multi-Tol Certified Pruning RD
    # -------------------------------------------------------------------------
    p8_hd_jobs = [(dim, s, n, a) for dim in (2, 4, 6, 8, 10) for s in (0, 1, 2)
                  for n in (0.0, 0.05) for a in ("mlp", "bspline", "cheby", "rbf", "eml_kan")]
    # Selected widths of EML-KAN from controlled_all.json
    p8_rd_jobs = []
    for d in datasets_list:
        for s in (0, 1, 2):
            cands = [r for r in ctrl_v3 if r["dataset"] == d and r["seed"] == s and r["arch"] == "eml_kan"]
            best = min(cands, key=lambda x: x["val_nmse"])
            p8_rd_jobs.append((d, s, best["width"]))

    print(f"[P8] Running High-D Scaling ({len(p8_hd_jobs)} runs) & Multi-Tol RD Pruning ({len(p8_rd_jobs)} models x 5 tols)...", flush=True)
    with ProcessPoolExecutor(max_workers=8) as pool:
        p8_hd = list(pool.map(run_p8_highdim_job, p8_hd_jobs))
        print(f"  P8 High-D done ({time.perf_counter()-t_all:.1f}s)", flush=True)
        p8_rd = list(pool.map(run_p8_rd_job, p8_rd_jobs))
        print(f"  P8 RD Pruning done ({time.perf_counter()-t_all:.1f}s)", flush=True)

    (OUT / "p8_highdim.json").write_text(json.dumps(p8_hd, indent=2), encoding="utf-8")
    (OUT / "p8_rate_distortion.json").write_text(json.dumps(p8_rd, indent=2), encoding="utf-8")

    # -------------------------------------------------------------------------
    # Aggregate Complete Summary
    # -------------------------------------------------------------------------
    summary = {"elapsed_seconds": round(time.perf_counter() - t_all, 1),
               "p5_clean": {}, "p5_noise": {}, "p5_cv": {}, "p5_throughput": benchmark_extra_throughput(),
               "p6_sensitivity": {}, "p7_lipschitz": {}, "p8_highdim": {}, "p8_rate_distortion": {}}

    # P5 Clean summary
    for a in ("wav_kan", "rkan"):
        sel = [min([r for r in p5_clean if r["dataset"] == d and r["seed"] == s and r["arch"] == a],
                   key=lambda x: x["val_nmse"]) for d in datasets_list for s in (0, 1, 2)]
        all_a = [r for r in p5_clean if r["arch"] == a]
        summary["p5_clean"][a] = dict(
            n=len(sel),
            med_test_nmse=float(np.median([x["test_nmse"] for x in sel])),
            med_test_r2=float(np.median([x["test_r2"] for x in sel])),
            med_ood_nmse=float(np.median([x["ood_nmse"] for x in sel])),
            med_cse_tok=float(np.median([x["cse_tokens"] for x in sel])),
            max_norm_err_all=float(max(x["norm_err"] for x in all_a)),
            med_seconds=float(np.median([x["seconds"] for x in all_a])),
            nonfinite_all=int(sum(1 for x in all_a if x["nonfinite"])),
        )

    # P5 Noise + Wilcoxon vs EML-KAN
    for n in (0.01, 0.05, 0.10):
        nk = str(n)
        summary["p5_noise"][nk] = {}
        eml_map = {(r["dataset"], r["seed"]): r["test_nmse"]
                   for r in noise_v3 if abs(r["noise"] - n) < 1e-9 and r["arch"] == "eml_kan"}
        for a in ("wav_kan", "rkan"):
            sub = [r for r in p5_noise if abs(r["noise"] - n) < 1e-9 and r["arch"] == a]
            a_vals = [r["test_nmse"] for r in sub]
            e_vals = [eml_map[(r["dataset"], r["seed"])] for r in sub]
            pval = float(wilcoxon(a_vals, e_vals).pvalue)
            summary["p5_noise"][nk][a] = dict(
                med_test_nmse=float(np.median(a_vals)),
                med_ood_nmse=float(np.median([r["ood_nmse"] for r in sub])),
                wilcoxon_p_vs_eml=pval,
            )

    # P5 CV + Wilcoxon vs EML-KAN
    eml_cv_map = {(r["dataset"], r["fold"]): r["test_nmse"] for r in cv_v3 if r["arch"] == "eml_kan"}
    for a in ("wav_kan", "rkan"):
        sub = [r for r in p5_cv if r["arch"] == a]
        a_vals = [r["test_nmse"] for r in sub]
        e_vals = [eml_cv_map[(r["dataset"], r["fold"])] for r in sub]
        summary["p5_cv"][a] = dict(
            med_test_nmse=float(np.median(a_vals)),
            q25=float(np.percentile(a_vals, 25)),
            q75=float(np.percentile(a_vals, 75)),
            wilcoxon_p_vs_eml=float(wilcoxon(a_vals, e_vals).pvalue),
        )

    # P6 Sensitivity summary
    for tag, tau, delta, T in sens_grid:
        sub = [r for r in p6_res if r["tag"] == tag]
        summary["p6_sensitivity"][tag] = dict(
            tau=tau, delta=delta, depth=T,
            med_test_nmse=float(np.median([r["test_nmse"] for r in sub])),
            med_ood_nmse=float(np.median([r["ood_nmse"] for r in sub])),
            med_L_bound=float(np.median([r["L_bound"] for r in sub])),
            med_emp_jac=float(np.median([r["emp_jac_max"] for r in sub])),
            bound_hold_rate=float(np.mean([r["bound_holds"] for r in sub])),
        )

    # P7 Lipschitz summary
    for n in (0.0, 0.10):
        nk = str(n)
        summary["p7_lipschitz"][nk] = {}
        for a in ("mlp", "bspline", "cheby", "rbf", "wav_kan", "rkan", "eml_kan"):
            sub = [r for r in p7_res if abs(r["noise"] - n) < 1e-9 and r["arch"] == a]
            rec = dict(
                med_id_max=float(np.median([r["emp_id_max"] for r in sub])),
                med_oo_max=float(np.median([r["emp_oo_max"] for r in sub])),
                med_oo_p95=float(np.median([r["emp_oo_p95"] for r in sub])),
            )
            if a == "eml_kan":
                rec["med_L_bound"] = float(np.median([r["L_bound"] for r in sub]))
                rec["bound_hold_rate"] = float(np.mean([r["bound_holds"] for r in sub]))
            summary["p7_lipschitz"][nk][a] = rec

    # P8 High-D summary
    for n in (0.0, 0.05):
        nk = str(n)
        summary["p8_highdim"][nk] = {}
        for dim in (2, 4, 6, 8, 10):
            summary["p8_highdim"][nk][str(dim)] = {}
            for a in ("mlp", "bspline", "cheby", "rbf", "eml_kan"):
                sub = [r for r in p8_hd if abs(r["noise"] - n) < 1e-9 and r["dim"] == dim and r["arch"] == a]
                rec = dict(
                    params=sub[0]["params"],
                    med_test_nmse=float(np.median([r["test_nmse"] for r in sub])),
                    med_ood_nmse=float(np.median([r["ood_nmse"] for r in sub])),
                    med_seconds=float(np.median([r["seconds"] for r in sub])),
                )
                if sub[0]["cse_tokens"] is not None:
                    rec["med_cse_tok"] = float(np.median([r["cse_tokens"] for r in sub]))
                summary["p8_highdim"][nk][str(dim)][a] = rec

    # P8 Rate-Distortion summary
    summary["p8_rate_distortion"]["strict_med_tok"] = float(np.median([r["strict_cse_tokens"] for r in p8_rd]))
    for tol in ("1e-02", "1e-03", "1e-04", "1e-05", "1e-06"):
        summary["p8_rate_distortion"][tol] = dict(
            med_pruned_tok=float(np.median([r["curve"][tol]["pruned_cse_tokens"] for r in p8_rd])),
            med_pruned_pct=float(np.median([100.0 * r["curve"][tol]["pruned_stages"] / max(r["curve"][tol]["total_stages"], 1) for r in p8_rd])),
            max_cert_nmse=float(max(r["curve"][tol]["certified_nmse"] for r in p8_rd)),
            med_cert_nmse=float(np.median([r["curve"][tol]["certified_nmse"] for r in p8_rd])),
        )

    (OUT / "ieee_trans_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n================ IEEE TRANS UPGRADE (P5-P8) COMPLETE ================")
    print(json.dumps(summary, indent=2))
