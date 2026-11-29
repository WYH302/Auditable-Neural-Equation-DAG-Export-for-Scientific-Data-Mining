"""Reviewer-Rescue Supplemental Benchmark Campaign (v7):
  Block 1: LipKAN (NeurIPS 2025, Li et al.) across Controlled Clean/Noise, 24 Physics, 4 Real-World UCI, & High-D.
  Block 2: PyOperon 0.6.1 (SRBench++ SOTA C++ GP Symbolic Regression) across Controlled Clean/Noise, 24 Physics,
           4 Real-World UCI, & High-D — reporting NMSE, OOD NMSE, expression length, & functional/exact recovery.
  Block 3: Unbiased Non-EML-Native High-Dimensional Benchmarks (Friedman-1 d=5,10 w/ irrelevant dims & Distant
           Cross-Coupled Rational-Polynomial d=6,8,10, Clean & 5% Noise) across 8 architectures.
  Block 4: Clean + 1%/5%/10% Noise Ablation of 3rd-Order tau*tanh(u/tau) vs. 5th-Order L4 Algebraic psi_tau(u).

Saves cleanly into experiments/results_v7_reviewer_rescue/ without modifying any frozen results archive.
"""
from __future__ import annotations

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
from sklearn.model_selection import KFold
import torch
from torch import nn

HERE = pathlib.Path(__file__).resolve().parent
PROJ_EXP = HERE.parents[1]
sys.path.insert(0, str(HERE))

from datasets import FUNCTIONS
from models import MLP, RBFKAN
from ablation_and_cv import BSplineKAN, BSplineKANLayer, ChebyKAN
from upgrade_v3_official_part1 import make_dataset
from upgrade_v3_official_part2 import load_physics_case, SEL_JSON
from upgrade_v4_ieee_trans import make_highdim_dataset
from eml_v5_model import ConformalBilinearEMLKAN, train_eml_v5, export_eml_v5_folded
from graph import expand_primitives, cse, token_count
from upgrade_v6_realworld_and_fair import (
    KAN2MultBSpline,
    EQLNet,
    REAL_DATASETS_META,
    load_real_dataset,
    standardize_splits,
    train_baseline_fair,
    safe_wilcoxon,
)

OUT = PROJ_EXP / "results_v7_reviewer_rescue"
OUT.mkdir(parents=True, exist_ok=True)
V5_CFG = dict(K=2, tau=2.6, beta=4.0, rho=2.8, delta=1e-5, lam_lip=0.02)
WORKERS = min(8, max(4, (os.cpu_count() or 8) - 2))


# =============================================================================
# FAITHFUL NEURIPS 2025 LIPKAN (Li et al., NeurIPS 2025):
# Lip Layer (smooth Lipschitz-bounded basis/activation normalization) + L1.5 structured loss
# =============================================================================
class LipBSplineKANLayer(nn.Module):
    """LipKAN layer: cubic B-spline edge layer with Lipschitz-controlled activation scaling (Lip Layer)."""

    def __init__(self, in_dim: int, out_dim: int, grid_size: int = 8, k: int = 3):
        super().__init__()
        self.base = BSplineKANLayer(in_dim, out_dim, grid_size=grid_size, k=k)
        # Learnable bounded Lip-layer input scaling (smoothly clamped via 1/sqrt(1 + alpha^2))
        self.lip_scale = nn.Parameter(torch.ones(in_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Smooth Lip Layer normalizing basis input slope in (0, 1]
        s = self.lip_scale / torch.sqrt(1.0 + self.lip_scale.square())
        return self.base(x * s.unsqueeze(0))

    def l15_norm(self) -> torch.Tensor:
        # Structured L_{1.5} complexity penalty on spline & linear weight tensors (Li et al., NeurIPS 2025)
        reg = torch.zeros((), dtype=self.lip_scale.dtype, device=self.lip_scale.device)
        for p in self.base.parameters():
            if p.ndim >= 2:
                # Smooth |p|^1.5 with eps=1e-6 so 2nd-order L-BFGS curvature stays well-conditioned near 0
                reg = reg + torch.mean((p.square() + 1e-6).pow(0.75))
        return reg


class LipKAN(nn.Module):
    """Two-Layer LipKAN (Li et al., NeurIPS 2025): Lip Layers + L1.5-regularized loss."""

    def __init__(self, in_dim: int, width: int = 4, grid_size: int = 8, k: int = 3):
        super().__init__()
        self.in_dim = int(in_dim)
        self.width = int(width)
        self.layer1 = LipBSplineKANLayer(in_dim, width, grid_size=grid_size, k=k)
        self.layer2 = LipBSplineKANLayer(width, 1, grid_size=grid_size, k=k)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layer2(self.layer1(x))

    def l15_reg(self) -> torch.Tensor:
        return self.layer1.l15_norm() + self.layer2.l15_norm()


def train_lipkan_fair(
    model: LipKAN,
    norm: dict,
    lr: float = 3e-3,
    adam_steps: int = 300,
    lbfgs_steps: int = 150,
    lam_15: float = 1e-4,
    minibatch: int | None = None,
    seed: int = 0,
):
    """Exact same fair 2-stage AdamW + Strong-Wolfe L-BFGS protocol with NeurIPS 2025 L1.5 loss."""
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
        return torch.mean((model(bx) - by) ** 2) + lam_15 * model.l15_reg()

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

    if lbfgs_steps > 0:
        if minibatch is not None and len(x) > 2048:
            sub_idx = torch.randperm(len(x), generator=rng)[:2048]
            lx, ly = x[sub_idx], y[sub_idx]
        else:
            lx, ly = x, y
        lbfgs = torch.optim.LBFGS(
            model.parameters(), lr=1.0, max_iter=25, max_eval=35,
            history_size=20, line_search_fn="strong_wolfe",
            tolerance_grad=1e-10, tolerance_change=1e-12,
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
            v_after = eval_v()
            if math.isfinite(v_after) and v_after < best_v:
                best_v = v_after
                best_st = {k: val.detach().clone() for k, val in model.state_dict().items()}
            elif not math.isfinite(v_after) or v_after > best_v * 5.0:
                model.load_state_dict(best_st)
                break
        model.load_state_dict(best_st)
    return time.perf_counter() - t0, best_v, nonfinite


# =============================================================================
# PYOPERON HELPER (SRBENCH++ SOTA C++ GP SYMBOLIC REGRESSION)
# =============================================================================
def run_pyoperon_fit(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_va: np.ndarray,
    y_va: np.ndarray,
    x_te: np.ndarray,
    y_te: np.ndarray,
    x_oo: np.ndarray | None = None,
    y_oo: np.ndarray | None = None,
    ood_var_denom: float | None = None,
    seed: int = 0,
    max_time: int = 5,
    max_train_rows: int = 2048,
):
    from pyoperon.sklearn import SymbolicRegressor

    x_tr = np.asarray(x_tr, dtype=np.float64)
    y_tr = np.asarray(y_tr, dtype=np.float64).reshape(-1)
    x_va = np.asarray(x_va, dtype=np.float64)
    y_va = np.asarray(y_va, dtype=np.float64).reshape(-1)
    x_te = np.asarray(x_te, dtype=np.float64)
    y_te = np.asarray(y_te, dtype=np.float64).reshape(-1)

    if len(x_tr) > max_train_rows:
        rng = np.random.default_rng(5000 + seed)
        idx = rng.choice(len(x_tr), size=max_train_rows, replace=False)
        xf, yf = x_tr[idx], y_tr[idx]
    else:
        xf, yf = x_tr, y_tr

    # Standardize y (strictly from train split) so extreme-scale SRSD targets (1e-25..1e25) never overflow PyOperon float32!
    # Keep X raw for exact symbolic recovery on controlled/physics laws (only standardize X if dynamic range > 1e5).
    x_span = np.max(np.abs(xf), axis=0)
    scale_x = bool(np.any(x_span > 1e4) or np.any(x_span < 1e-4))
    if scale_x:
        xm = xf.mean(axis=0)
        xs = np.where(xf.std(axis=0) < 1e-12, 1.0, xf.std(axis=0))
        xf_in = (xf - xm) / xs
        xva_in = (x_va - xm) / xs
        xte_in = (x_te - xm) / xs
        xoo_in = None if x_oo is None else (np.asarray(x_oo, dtype=np.float64) - xm) / xs
    else:
        xf_in, xva_in, xte_in = xf, x_va, x_te
        xoo_in = None if x_oo is None else np.asarray(x_oo, dtype=np.float64)

    ym = float(np.mean(yf))
    ys = float(np.std(yf))
    if ys < 1e-30:
        ys = 1.0
    yf_in = (yf - ym) / ys

    t0 = time.perf_counter()
    reg = None
    for attempt, syms in enumerate([
        "add,sub,mul,div,exp,log,sin,cos,sqrt,square,constant,variable",
        "add,sub,mul,div,sin,cos,sqrt,square,constant,variable",
    ]):
        try:
            r_try = SymbolicRegressor(
                allowed_symbols=syms,
                generations=160,
                population_size=400,
                max_length=35,
                max_depth=10,
                optimizer="lm",
                optimizer_iterations=5,
                objectives=["r2", "length"],
                model_selection_criterion="mean_squared_error",
                max_time=max_time,
                n_threads=1,
                random_state=int(seed) + 42 + attempt * 17,
            )
            r_try.fit(xf_in, yf_in)
            reg = r_try
            break
        except Exception:
            continue
    elapsed = time.perf_counter() - t0
    if reg is None:
        return dict(
            val_nmse=float("inf"), test_nmse=float("inf"),
            ood_nmse=None if x_oo is None else float("inf"),
            expr_len=0, expr_str="NaN", func_recovered=False,
            nonfinite_ood=(x_oo is not None), seconds=elapsed,
        )

    # Leak-free validation selection across entire Pareto front!
    best_tree = reg.model_
    best_len = int(reg.model_.Length)
    best_val_mse = float("inf")
    for item in reg.pareto_front_:
        try:
            pv = np.asarray(reg.evaluate_model(item["tree"], xva_in), dtype=np.float64).reshape(-1) * ys + ym
            if np.all(np.isfinite(pv)):
                vm = float(np.mean((pv - y_va) ** 2))
                if vm < best_val_mse:
                    best_val_mse = vm
                    best_tree = item["tree"]
                    best_len = int(item["length"])
        except Exception:
            continue

    val_var = max(float(np.var(y_va)), 1e-30)
    te_var = max(float(np.var(y_te)), 1e-30)
    val_nmse = best_val_mse / val_var if math.isfinite(best_val_mse) else float("inf")

    try:
        p_te = np.asarray(reg.evaluate_model(best_tree, xte_in), dtype=np.float64).reshape(-1) * ys + ym
        te_nmse = float(np.mean((p_te - y_te) ** 2) / te_var) if np.all(np.isfinite(p_te)) else float("inf")
    except Exception:
        te_nmse = float("inf")

    oo_nmse = None
    nonfin_oo = False
    if xoo_in is not None and y_oo is not None:
        y_oo = np.asarray(y_oo, dtype=np.float64).reshape(-1)
        oo_var = ood_var_denom if ood_var_denom is not None else max(float(np.var(y_oo)), 1e-30)
        try:
            p_oo = np.asarray(reg.evaluate_model(best_tree, xoo_in), dtype=np.float64).reshape(-1) * ys + ym
            if np.all(np.isfinite(p_oo)):
                oo_nmse = float(np.mean((p_oo - y_oo) ** 2) / max(oo_var, 1e-30))
            else:
                oo_nmse = float("inf")
                nonfin_oo = True
        except Exception:
            oo_nmse = float("inf")
            nonfin_oo = True

    try:
        expr_str = reg.get_model_string(best_tree, precision=5)
    except Exception:
        expr_str = ""

    # Strict functional recovery: test NMSE <= 1e-7 AND (if OOD present) OOD NMSE <= 1e-4
    func_rec = bool(
        math.isfinite(te_nmse)
        and te_nmse <= 1e-7
        and (oo_nmse is None or (math.isfinite(oo_nmse) and oo_nmse <= 1e-4))
    )
    return dict(
        val_nmse=val_nmse,
        test_nmse=te_nmse,
        ood_nmse=oo_nmse,
        expr_len=best_len,
        expr_str=expr_str[:220],
        func_recovered=func_rec,
        nonfinite_ood=nonfin_oo,
        seconds=elapsed,
    )


# =============================================================================
# BLOCK 1 WORKERS: LIPKAN ACROSS ALL 4 TIERS
# =============================================================================
def _eval_torch_nmse(m, x_t, y_true_np, scales, var_denom=None):
    m.eval()
    with torch.no_grad():
        p = m(x_t).numpy().reshape(-1) * scales["y_std"] + scales["y_mean"]
    yt = np.asarray(y_true_np, dtype=np.float64).reshape(-1)
    if not np.all(np.isfinite(p)):
        return float("inf")
    denom = var_denom if var_denom is not None else max(float(np.var(yt)), 1e-15)
    return float(np.mean((p - yt) ** 2) / max(denom, 1e-15))


def job_lipkan_ctrl(job):
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    eq_name, noise, seed = job
    data, norm, scales = make_dataset(eq_name, seed, noise_level=noise)
    dim = data["train"][0].shape[1]
    best = None
    for w in (2, 4, 8):
        torch.manual_seed(seed * 100 + w)
        m = LipKAN(dim, width=w, grid_size=8, k=3).double()
        elapsed, _, nonfin = train_lipkan_fair(m, norm, seed=seed)
        va_nmse = _eval_torch_nmse(m, norm["val"][0], data["val"][1], scales)
        te_nmse = _eval_torch_nmse(m, norm["test"][0], data["test"][1], scales)
        oo_nmse = _eval_torch_nmse(m, norm["ood"][0], data["ood"][1], scales)
        rec = dict(
            eq=eq_name, noise=noise, seed=seed, width=w,
            val_nmse=va_nmse, test_nmse=te_nmse, ood_nmse=oo_nmse,
            seconds=elapsed, nonfinite=bool(nonfin or not math.isfinite(te_nmse)),
        )
        if best is None or rec["val_nmse"] < best["val_nmse"]:
            best = rec
    return best


def job_lipkan_phys(job):
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    case, seed = job
    data, norm, scales = load_physics_case(case, seed)
    dim = case["dimension"]
    best = None
    for w in (2, 4, 8):
        torch.manual_seed(seed * 100 + w)
        m = LipKAN(dim, width=w, grid_size=8, k=3).double()
        elapsed, _, nonfin = train_lipkan_fair(m, norm, minibatch=256, lbfgs_steps=100, seed=seed)
        va_nmse = _eval_torch_nmse(m, norm["val"][0], data["val"][1], scales)
        te_nmse = _eval_torch_nmse(m, norm["test"][0], data["test"][1], scales)
        rec = dict(
            collection=case["collection"], dataset_id=case["id"], seed=seed, width=w,
            val_nmse=va_nmse, test_nmse=te_nmse, seconds=elapsed,
            nonfinite=bool(nonfin or not math.isfinite(te_nmse)),
        )
        if best is None or rec["val_nmse"] < best["val_nmse"]:
            best = rec
    return best


def job_lipkan_real_cv(job):
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    ds_name, fold_idx = job
    X, y = load_real_dataset(ds_name)
    dim = X.shape[1]
    splits = list(KFold(n_splits=5, shuffle=True, random_state=42).split(X))
    tr_full, te_idx = splits[fold_idx]
    perm = np.random.default_rng(100 + fold_idx).permutation(tr_full)
    n_val = max(int(round(0.15 * len(perm))), 16)
    va_idx, tr_idx = perm[:n_val], perm[n_val:]
    norm, scales = standardize_splits(X[tr_idx], y[tr_idx], X[va_idx], y[va_idx], X[te_idx], y[te_idx])
    mb = 256 if len(tr_idx) > 2000 else None
    lb = 100 if len(tr_idx) > 2000 else 150
    best = None
    for w in (4, 8):
        torch.manual_seed(fold_idx * 17 + w)
        m = LipKAN(dim, width=w, grid_size=8, k=3).double()
        elapsed, _, _ = train_lipkan_fair(m, norm, lbfgs_steps=lb, minibatch=mb, seed=fold_idx)
        va = _eval_torch_nmse(m, norm["val"][0], y[va_idx], scales)
        te = _eval_torch_nmse(m, norm["test"][0], y[te_idx], scales)
        rec = dict(dataset=ds_name, fold=fold_idx, width=w, val_nmse=va, test_nmse=te, test_r2=1.0 - te, seconds=elapsed)
        if best is None or rec["val_nmse"] < best["val_nmse"]:
            best = rec
    return best


def job_lipkan_real_ood(job):
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    ds_name, seed = job
    X, y = load_real_dataset(ds_name)
    dim = X.shape[1]
    ood_col = REAL_DATASETS_META[ds_name]["ood_col"]
    q85 = float(np.quantile(X[:, ood_col], 0.85))
    ood_mask = X[:, ood_col] >= q85
    if ood_mask.sum() < 20 or (~ood_mask).sum() < 60:
        order = np.argsort(X[:, ood_col])
        cut = int(round(0.85 * len(X)))
        id_idx, ood_idx = order[:cut], order[cut:]
    else:
        id_idx, ood_idx = np.where(~ood_mask)[0], np.where(ood_mask)[0]
    perm = np.random.default_rng(700 + seed).permutation(id_idx)
    n_val = max(int(round(0.18 * len(perm))), 20)
    va_idx, tr_idx = perm[:n_val], perm[n_val:]
    norm, scales = standardize_splits(X[tr_idx], y[tr_idx], X[va_idx], y[va_idx], X[ood_idx], y[ood_idx])
    mb = 256 if len(tr_idx) > 2000 else None
    lb = 100 if len(tr_idx) > 2000 else 150
    y_gvar = max(float(np.var(y)), 1e-15)
    best = None
    for w in (4, 8):
        torch.manual_seed(seed * 31 + w)
        m = LipKAN(dim, width=w, grid_size=8, k=3).double()
        elapsed, _, _ = train_lipkan_fair(m, norm, lbfgs_steps=lb, minibatch=mb, seed=seed)
        va = _eval_torch_nmse(m, norm["val"][0], y[va_idx], scales)
        oo = _eval_torch_nmse(m, norm["test"][0], y[ood_idx], scales, var_denom=y_gvar)
        rec = dict(dataset=ds_name, seed=seed, width=w, val_nmse=va, ood_nmse=oo, seconds=elapsed)
        if best is None or rec["val_nmse"] < best["val_nmse"]:
            best = rec
    return best


def job_lipkan_hd(job):
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    dim, noise, seed = job
    data, norm, scales = make_highdim_dataset(dim, seed, noise_level=noise)
    w = max(4, dim)
    torch.manual_seed(seed * 50 + dim)
    m = LipKAN(dim, width=w, grid_size=8, k=3).double()
    elapsed, _, _ = train_lipkan_fair(m, norm, seed=seed)
    return dict(
        dim=dim, noise=noise, seed=seed, width=w,
        test_nmse=_eval_torch_nmse(m, norm["test"][0], data["test"][1], scales),
        ood_nmse=_eval_torch_nmse(m, norm["ood"][0], data["ood"][1], scales),
        seconds=elapsed,
    )


# =============================================================================
# BLOCK 2 WORKERS: PYOPERON ACROSS ALL 4 TIERS
# =============================================================================
def job_operon_ctrl(job):
    eq_name, noise, seed = job
    data, _, _ = make_dataset(eq_name, seed, noise_level=noise)
    res = run_pyoperon_fit(
        data["train"][0], data["train"][1],
        data["val"][0], data["val"][1],
        data["test"][0], data["test"][1],
        data["ood"][0], data["ood"][1],
        seed=seed, max_time=5,
    )
    res.update(eq=eq_name, noise=noise, seed=seed)
    return res


def job_operon_phys(job):
    case, seed = job
    data, _, _ = load_physics_case(case, seed)
    res = run_pyoperon_fit(
        data["train"][0], data["train"][1],
        data["val"][0], data["val"][1],
        data["test"][0], data["test"][1],
        seed=seed, max_time=6, max_train_rows=2048,
    )
    res.update(collection=case["collection"], dataset_id=case["id"], seed=seed)
    return res


def job_operon_real_cv(job):
    ds_name, fold_idx = job
    X, y = load_real_dataset(ds_name)
    splits = list(KFold(n_splits=5, shuffle=True, random_state=42).split(X))
    tr_full, te_idx = splits[fold_idx]
    perm = np.random.default_rng(100 + fold_idx).permutation(tr_full)
    n_val = max(int(round(0.15 * len(perm))), 16)
    va_idx, tr_idx = perm[:n_val], perm[n_val:]
    res = run_pyoperon_fit(
        X[tr_idx], y[tr_idx], X[va_idx], y[va_idx], X[te_idx], y[te_idx],
        seed=fold_idx, max_time=5, max_train_rows=2048,
    )
    res.update(dataset=ds_name, fold=fold_idx, test_r2=1.0 - res["test_nmse"])
    return res


def job_operon_real_ood(job):
    ds_name, seed = job
    X, y = load_real_dataset(ds_name)
    ood_col = REAL_DATASETS_META[ds_name]["ood_col"]
    q85 = float(np.quantile(X[:, ood_col], 0.85))
    ood_mask = X[:, ood_col] >= q85
    if ood_mask.sum() < 20 or (~ood_mask).sum() < 60:
        order = np.argsort(X[:, ood_col])
        cut = int(round(0.85 * len(X)))
        id_idx, ood_idx = order[:cut], order[cut:]
    else:
        id_idx, ood_idx = np.where(~ood_mask)[0], np.where(ood_mask)[0]
    perm = np.random.default_rng(700 + seed).permutation(id_idx)
    n_val = max(int(round(0.18 * len(perm))), 20)
    va_idx, tr_idx = perm[:n_val], perm[n_val:]
    y_gvar = max(float(np.var(y)), 1e-15)
    res = run_pyoperon_fit(
        X[tr_idx], y[tr_idx], X[va_idx], y[va_idx], X[va_idx], y[va_idx],
        X[ood_idx], y[ood_idx], ood_var_denom=y_gvar,
        seed=seed, max_time=5, max_train_rows=2048,
    )
    res.update(dataset=ds_name, seed=seed)
    return res


def job_operon_hd(job):
    dim, noise, seed = job
    data, _, _ = make_highdim_dataset(dim, seed, noise_level=noise)
    res = run_pyoperon_fit(
        data["train"][0], data["train"][1],
        data["val"][0], data["val"][1],
        data["test"][0], data["test"][1],
        data["ood"][0], data["ood"][1],
        seed=seed, max_time=6,
    )
    res.update(dim=dim, noise=noise, seed=seed)
    return res


# =============================================================================
# BLOCK 3: UNBIASED NON-EML-NATIVE HIGH-DIMENSIONAL BENCHMARKS
#   (a) Friedman-1 (d=5, d=10 with 5 irrelevant distractors)
#   (b) Distant Opposite-Index Cross-Coupled Rational-Polynomial System (d=6, 8, 10)
# =============================================================================
def make_unbiased_hd_dataset(bench: str, dim: int, seed: int, noise_level: float = 0.0):
    rng = np.random.default_rng(9000 + seed * 37 + dim * 7 + (0 if bench == "friedman1" else 500))
    if bench == "friedman1":
        lo, hi, olo, ohi = 0.0, 1.0, -0.10, 1.10
        def fn(X):
            return (
                10.0 * np.sin(np.pi * X[:, 0] * X[:, 1])
                + 20.0 * (X[:, 2] - 0.5) ** 2
                + 10.0 * X[:, 3]
                + 5.0 * X[:, 4]
            )
    else:  # distant_cross_ratpoly: couples opposite indices (x_k, x_{d-1-k}) with rational/poly terms!
        lo, hi, olo, ohi = 0.15, 2.0, 0.05, 3.0
        def fn(X):
            out = np.zeros(len(X), dtype=np.float64)
            half = dim // 2
            for k in range(half):
                a = X[:, k]
                b = X[:, dim - 1 - k]
                out += 1.2 / (0.6 + a * b) + 0.5 * (a ** 2) / (b + 0.4)
            return out / math.sqrt(dim)

    x_tr = rng.uniform(lo, hi, (1200, dim))
    x_va = rng.uniform(lo, hi, (800, dim))
    x_te = rng.uniform(lo, hi, (1000, dim))
    x_oo = rng.uniform(olo, ohi, (1000, dim))
    y_tr_c = fn(x_tr)
    y_va_c = fn(x_va)
    y_te = fn(x_te)
    y_oo = fn(x_oo)
    if noise_level > 0.0:
        sig = noise_level * float(np.std(y_tr_c))
        y_tr = y_tr_c + rng.normal(0.0, sig, size=y_tr_c.shape)
        y_va = y_va_c + rng.normal(0.0, sig, size=y_va_c.shape)
    else:
        y_tr, y_va = y_tr_c.copy(), y_va_c.copy()
    norm, scales = standardize_splits(x_tr, y_tr, x_va, y_va, x_te, y_te)
    norm["ood"] = (
        torch.tensor((x_oo - scales["x_mean"]) / scales["x_std"], dtype=torch.float64),
        torch.tensor(((y_oo - scales["y_mean"]) / scales["y_std"]).reshape(-1, 1), dtype=torch.float64),
    )
    raw = dict(train=(x_tr, y_tr), val=(x_va, y_va), test=(x_te, y_te), ood=(x_oo, y_oo))
    return raw, norm, scales


def job_unbiased_hd(job):
    bench, dim, noise, seed, arch = job
    raw, norm, scales = make_unbiased_hd_dataset(bench, dim, seed, noise_level=noise)
    if arch == "pyoperon":
        res = run_pyoperon_fit(
            raw["train"][0], raw["train"][1],
            raw["val"][0], raw["val"][1],
            raw["test"][0], raw["test"][1],
            raw["ood"][0], raw["ood"][1],
            seed=seed, max_time=6,
        )
        res.update(bench=bench, dim=dim, noise=noise, seed=seed, arch=arch)
        return res

    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    w = 32 if arch == "mlp" else max(4, dim)
    torch.manual_seed(seed * 73 + dim * 11)
    if arch == "mlp":
        m = MLP(dim, width=w, depth=2).double()
        elapsed, _, _ = train_baseline_fair(m, norm, seed=seed)
    elif arch == "bspline":
        m = BSplineKAN(dim, width=w, grid_size=8, k=3).double()
        elapsed, _, _ = train_baseline_fair(m, norm, seed=seed)
    elif arch == "kan2_mult":
        m = KAN2MultBSpline(dim, width=w, grid_size=8, k=3).double()
        elapsed, _, _ = train_baseline_fair(m, norm, seed=seed)
    elif arch == "lipkan":
        m = LipKAN(dim, width=w, grid_size=8, k=3).double()
        elapsed, _, _ = train_lipkan_fair(m, norm, seed=seed)
    elif arch == "rbf":
        m = RBFKAN(dim, width=w, grid_size=16).double()
        elapsed, _, _ = train_baseline_fair(m, norm, seed=seed)
    elif arch == "eql":
        m = EQLNet(dim, width=w).double()
        elapsed, _, _ = train_baseline_fair(m, norm, seed=seed)
    elif arch == "eml_kan":
        m = ConformalBilinearEMLKAN(
            dim, width=w, K=V5_CFG["K"], tau=V5_CFG["tau"],
            beta=V5_CFG["beta"], rho=V5_CFG["rho"], delta=V5_CFG["delta"],
        ).double()
        elapsed, _, _ = train_eml_v5(m, norm, lam_lip=V5_CFG["lam_lip"], seed=seed)
    else:
        raise ValueError(arch)

    return dict(
        bench=bench, dim=dim, noise=noise, seed=seed, arch=arch, width=w,
        test_nmse=_eval_torch_nmse(m, norm["test"][0], raw["test"][1], scales),
        ood_nmse=_eval_torch_nmse(m, norm["ood"][0], raw["ood"][1], scales),
        seconds=elapsed,
    )


# =============================================================================
# BLOCK 4: COMPLETE 3RD-ORDER TANH VS 5TH-ORDER L4 SATURATION ACROSS 0/1/5/10% NOISE
# =============================================================================
def job_tanh_vs_l4(job):
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    eq_name, noise, seed, mode = job
    data, norm, scales = make_dataset(eq_name, seed, noise_level=noise)
    dim = data["train"][0].shape[1]
    torch.manual_seed(seed * 100 + 4)
    m = ConformalBilinearEMLKAN(
        dim, width=4, K=V5_CFG["K"], tau=V5_CFG["tau"],
        beta=V5_CFG["beta"], rho=V5_CFG["rho"], delta=V5_CFG["delta"],
        exp_mode=mode,
    ).double()
    elapsed, _, _ = train_eml_v5(m, norm, lam_lip=V5_CFG["lam_lip"], seed=seed)
    return dict(
        eq=eq_name, noise=noise, seed=seed, mode=mode,
        test_nmse=_eval_torch_nmse(m, norm["test"][0], data["test"][1], scales),
        ood_nmse=_eval_torch_nmse(m, norm["ood"][0], data["ood"][1], scales),
        seconds=elapsed,
    )


def run_pool(fn, jobs, label):
    t0 = time.perf_counter()
    out = []
    with ProcessPoolExecutor(max_workers=WORKERS) as ex:
        futs = [ex.submit(fn, j) for j in jobs]
        done = 0
        for f in as_completed(futs):
            out.append(f.result())
            done += 1
            if done % max(1, len(jobs) // 4) == 0 or done == len(jobs):
                print(f"  [{label}] {done}/{len(jobs)} ({time.perf_counter()-t0:.1f}s)", flush=True)
    return out


def main():
    t_all = time.perf_counter()
    eqs = list(FUNCTIONS.keys())
    raw_sel = json.loads(SEL_JSON.read_text(encoding="utf-8"))
    phys_cases = (
        [dict(collection="Feynman-PMLB", key=f"pmlb__{x['id']}", id=x["id"], dimension=x["dimension"]) for x in raw_sel["pmlb"]]
        + [dict(collection="SRSD-hard", key=f"srsd__{x['id']}", id=x["id"], dimension=x["dimension"]) for x in raw_sel["srsd"]]
    )

    # --- BLOCK 2 FIRST (PyOperon C++ — fast, ~2 min) ---
    p2 = OUT / "block2_pyoperon.json"
    if not p2.exists():
        print("=== BLOCK 2: PyOperon 0.6.1 (SRBench++ SOTA GP-SR) ===", flush=True)
        b2 = {}
        b2["ctrl_noise"] = run_pool(job_operon_ctrl, [(e, n, s) for n in (0.0, 0.01, 0.05, 0.10) for e in eqs for s in (0, 1, 2)], "PyOperon-Ctrl")
        b2["physics"] = run_pool(job_operon_phys, [(c, s) for c in phys_cases for s in (0, 1, 2)], "PyOperon-Phys")
        b2["real_cv"] = run_pool(job_operon_real_cv, [(ds, f) for ds in REAL_DATASETS_META for f in range(5)], "PyOperon-RealCV")
        b2["real_ood"] = run_pool(job_operon_real_ood, [(ds, s) for ds in REAL_DATASETS_META for s in (0, 1, 2)], "PyOperon-RealOOD")
        b2["highdim"] = run_pool(job_operon_hd, [(d, n, s) for n in (0.0, 0.05) for d in (2, 4, 6, 8, 10) for s in (0, 1, 2)], "PyOperon-HD")
        p2.write_text(json.dumps(b2, indent=2), encoding="utf-8")
    else:
        b2 = json.loads(p2.read_text(encoding="utf-8"))
        print("Loaded cached block2_pyoperon.json", flush=True)

    # --- BLOCK 4 NEXT (tanh vs L4 — fast, ~1 min) ---
    p4 = OUT / "block4_tanh_vs_l4_noise.json"
    if not p4.exists():
        print("=== BLOCK 4: 3rd-Order tanh vs 5th-Order L4 Noise Ablation ===", flush=True)
        jobs4 = [(e, n, s, m) for n in (0.0, 0.01, 0.05, 0.10) for e in eqs for s in (0, 1, 2) for m in ("tanh", "conformal")]
        b4 = run_pool(job_tanh_vs_l4, jobs4, "Tanh-vs-L4")
        p4.write_text(json.dumps(b4, indent=2), encoding="utf-8")
    else:
        b4 = json.loads(p4.read_text(encoding="utf-8"))
        print("Loaded cached block4_tanh_vs_l4_noise.json", flush=True)

    # --- BLOCK 3 NEXT (Unbiased Non-EML-Native High-D) ---
    p3 = OUT / "block3_unbiased_highdim.json"
    if not p3.exists():
        print("=== BLOCK 3: Unbiased Non-EML-Native High-D Benchmarks ===", flush=True)
        archs8 = ("mlp", "bspline", "kan2_mult", "lipkan", "rbf", "eql", "pyoperon", "eml_kan")
        jobs3 = []
        for n in (0.0, 0.05):
            for d in (5, 10):
                for s in (0, 1, 2):
                    for a in archs8:
                        jobs3.append(("friedman1", d, n, s, a))
            for d in (6, 8, 10):
                for s in (0, 1, 2):
                    for a in archs8:
                        jobs3.append(("distant_cross_ratpoly", d, n, s, a))
        b3 = run_pool(job_unbiased_hd, jobs3, "Unbiased-HD")
        p3.write_text(json.dumps(b3, indent=2), encoding="utf-8")
    else:
        b3 = json.loads(p3.read_text(encoding="utf-8"))
        print("Loaded cached block3_unbiased_highdim.json", flush=True)

    # --- BLOCK 1 LAST (LipKAN full suite at fair widths (2,4,8), sub-block checkpointed + single pool) ---
    p1 = OUT / "block1_lipkan.json"
    if not p1.exists():
        print("=== BLOCK 1: LipKAN (NeurIPS 2025, fair widths 2/4/8) ===", flush=True)
        b1 = {}
        sub_specs = [
            ("ctrl_noise", "b1_ctrl_noise.json", job_lipkan_ctrl, [(e, n, s) for n in (0.0, 0.01, 0.05, 0.10) for e in eqs for s in (0, 1, 2)], "LipKAN-Ctrl"),
            ("physics",    "b1_physics.json",    job_lipkan_phys, [(c, s) for c in phys_cases for s in (0, 1, 2)], "LipKAN-Phys"),
            ("real_cv",    "b1_real_cv.json",    job_lipkan_real_cv, [(ds, f) for ds in REAL_DATASETS_META for f in range(5)], "LipKAN-RealCV"),
            ("real_ood",   "b1_real_ood.json",   job_lipkan_real_ood, [(ds, s) for ds in REAL_DATASETS_META for s in (0, 1, 2)], "LipKAN-RealOOD"),
            ("highdim",    "b1_highdim.json",    job_lipkan_hd, [(d, n, s) for n in (0.0, 0.05) for d in (2, 4, 6, 8, 10) for s in (0, 1, 2)], "LipKAN-HD"),
        ]
        with ProcessPoolExecutor(max_workers=WORKERS) as ex:
            for key, fn_json, fn_worker, jobs, lbl in sub_specs:
                sub_p = OUT / fn_json
                if sub_p.exists():
                    b1[key] = json.loads(sub_p.read_text(encoding="utf-8"))
                    print(f"  Loaded cached {fn_json}", flush=True)
                    continue
                t0 = time.perf_counter()
                futs = [ex.submit(fn_worker, j) for j in jobs]
                res_list = []
                for done, f in enumerate(as_completed(futs), 1):
                    res_list.append(f.result())
                    if done % max(1, len(jobs) // 4) == 0 or done == len(jobs):
                        print(f"  [{lbl}] {done}/{len(jobs)} ({time.perf_counter()-t0:.1f}s)", flush=True)
                b1[key] = res_list
                sub_p.write_text(json.dumps(res_list, indent=2), encoding="utf-8")
        p1.write_text(json.dumps(b1, indent=2), encoding="utf-8")
    else:
        b1 = json.loads(p1.read_text(encoding="utf-8"))
        print("Loaded cached block1_lipkan.json", flush=True)

    # --- SUMMARY REPORT ---
    def med_fin(vals):
        arr = [v for v in vals if v is not None and math.isfinite(v)]
        return float(np.median(arr)) if arr else float("inf")

    summary = {"lipkan": {}, "pyoperon": {}, "unbiased_hd": {}, "tanh_vs_l4": {}}
    for tag, blk in (("lipkan", b1), ("pyoperon", b2)):
        summary[tag]["ctrl_noise"] = {}
        for n in (0.0, 0.01, 0.05, 0.10):
            sub = [r for r in blk["ctrl_noise"] if abs(r["noise"] - n) < 1e-9]
            entry = dict(
                med_test=med_fin([r["test_nmse"] for r in sub]),
                med_ood=med_fin([r["ood_nmse"] for r in sub]),
                n_fin_ood=sum(1 for r in sub if r["ood_nmse"] is not None and math.isfinite(r["ood_nmse"])),
                total=len(sub),
            )
            if tag == "pyoperon":
                entry["med_len"] = float(np.median([r["expr_len"] for r in sub]))
                entry["func_rec"] = sum(1 for r in sub if r.get("func_recovered"))
            summary[tag]["ctrl_noise"][str(n)] = entry

        summary[tag]["physics"] = {}
        for col in ("Feynman-PMLB", "SRSD-hard"):
            sub = [r for r in blk["physics"] if r["collection"] == col]
            entry = dict(
                med_test=med_fin([r["test_nmse"] for r in sub]),
                f1e3=sum(1 for r in sub if math.isfinite(r["val_nmse"]) and r["val_nmse"] <= 1e-3),
                f1e4=sum(1 for r in sub if math.isfinite(r["val_nmse"]) and r["val_nmse"] <= 1e-4),
                total=len(sub),
            )
            if tag == "pyoperon":
                entry["med_len"] = float(np.median([r["expr_len"] for r in sub]))
                entry["func_rec"] = sum(1 for r in sub if r.get("func_recovered"))
            summary[tag]["physics"][col] = entry

        summary[tag]["real_cv"] = {
            ds: float(np.median([r["test_r2"] for r in blk["real_cv"] if r["dataset"] == ds]))
            for ds in REAL_DATASETS_META
        }
        summary[tag]["real_ood"] = {
            ds: med_fin([r["ood_nmse"] for r in blk["real_ood"] if r["dataset"] == ds])
            for ds in REAL_DATASETS_META
        }
        summary[tag]["highdim"] = {}
        for n in (0.0, 0.05):
            summary[tag]["highdim"][str(n)] = {
                str(d): dict(
                    med_test=med_fin([r["test_nmse"] for r in blk["highdim"] if abs(r["noise"] - n) < 1e-9 and r["dim"] == d]),
                    med_ood=med_fin([r["ood_nmse"] for r in blk["highdim"] if abs(r["noise"] - n) < 1e-9 and r["dim"] == d]),
                )
                for d in (2, 4, 6, 8, 10)
            }

    for bench in ("friedman1", "distant_cross_ratpoly"):
        summary["unbiased_hd"][bench] = {}
        dims = (5, 10) if bench == "friedman1" else (6, 8, 10)
        for n in (0.0, 0.05):
            summary["unbiased_hd"][bench][str(n)] = {}
            for d in dims:
                summary["unbiased_hd"][bench][str(n)][str(d)] = {}
                for a in ("mlp", "bspline", "kan2_mult", "lipkan", "rbf", "eql", "pyoperon", "eml_kan"):
                    sub = [r for r in b3 if r["bench"] == bench and r["dim"] == d and abs(r["noise"] - n) < 1e-9 and r["arch"] == a]
                    summary["unbiased_hd"][bench][str(n)][str(d)][a] = dict(
                        med_test=med_fin([r["test_nmse"] for r in sub]),
                        med_ood=med_fin([r["ood_nmse"] for r in sub]),
                    )

    for n in (0.0, 0.01, 0.05, 0.10):
        summary["tanh_vs_l4"][str(n)] = {}
        for mode in ("tanh", "conformal"):
            sub = [r for r in b4 if abs(r["noise"] - n) < 1e-9 and r["mode"] == mode]
            summary["tanh_vs_l4"][str(n)][mode] = dict(
                med_test=med_fin([r["test_nmse"] for r in sub]),
                med_ood=med_fin([r["ood_nmse"] for r in sub]),
            )

    (OUT / "v7_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n=== ALL V7 REVIEWER-RESCUE BLOCKS FINISHED IN {time.perf_counter()-t_all:.1f}s ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
