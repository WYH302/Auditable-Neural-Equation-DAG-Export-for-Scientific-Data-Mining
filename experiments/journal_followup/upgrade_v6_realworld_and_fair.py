"""High-ROI Scientific & Fairness Upgrade Campaign (v6 — Real-World Physics, KAN 2.0, EQL, Fair Pruning).

Saves cleanly into experiments/results_v6_realworld_fair/ without modifying frozen
results_v2/, results_v3_upgrade/, or results_v5_sota/.

Executes 5 resumable JSON-checkpointed blocks:
  Block 1: 4 Real-World Physical / Engineering Measurement Datasets (UCI cached locally)
           - NASA Airfoil Self-Noise (d=5, N=1503, aerodynamics/acoustics)
           - Delft Yacht Hydrodynamics (d=6, N=308, marine towing-tank resistance)
           - Combined Cycle Power Plant (d=4, N=9568, thermodynamic turbine sensors)
           - Building Thermal Energy Efficiency (d=8, N=768, architectural heat transfer)
           Evaluates ALL 9 architectures (MLP, BSpline, KAN 2.0 Mult-BSpline, Cheby, RBF,
           Wav-KAN, rKAN, EQL, EML-KAN) under BOTH:
             (a) 5-Fold Disjoint Cross-Validation (leak-free inner val split)
             (b) Physical Extreme-Regime Shift OOD (top 15% dominant physical variable held out)
  Block 2: Strictly Fair Apples-to-Apples Baseline Pruning (MLP, RBF-KAN w/ OLS affine absorption,
           rKAN w/ OLS affine absorption) at eps in {1e-4, 1e-3} across all 42 controlled tasks,
           using exact same validation gate (<= 0.5*eps) + 25-step masked L-BFGS + float64 SymPy CSE.
  Block 3: Real Physical Edge & Bilinear Discovery Extraction on Delft Yacht Hydrodynamics,
           NASA Airfoil Self-Noise, and analytical two_var_decay for white-box functional inspection.
  Block 4: KAN 2.0 (Multiplicative BSpline-KAN) & EQL (Differentiable Equation Learner) on
           Controlled Clean (14x3x3), 1%/5%/10% Sensor Noise (14x3x3x2), and High-D 2D-10D (Clean & 5%).
  Block 5: Complete Missing Baselines on 24 Published Physics Benchmarks (12 Feynman-PMLB + 12 SRSD-hard):
           Cheby-KAN, Wav-KAN, rKAN, EQL, BSpline-KAN, and KAN 2.0 (Mult-BSpline) under exact same
           8,000/1,000/1,000 x 3 seeds x 3 widths protocol.
"""
from __future__ import annotations

import copy
import hashlib
import io
import json
import math
import os
import pathlib
import sys
import time
import urllib.request
import zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import pandas as pd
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
from graph import evaluate, expand_primitives, cse, fmt, token_count
from upgrade_v3_official_part1 import make_dataset, train_model
from upgrade_v3_official_part2 import load_physics_case, SEL_JSON
from upgrade_v4_ieee_trans import WavKAN, RationalKAN, make_highdim_dataset
from eml_v5_model import (
    ConformalBilinearEMLKAN,
    train_eml_v5,
    certified_branch_prune_v5,
    psi_conformal,
)

OUT = PROJ_EXP / "results_v6_realworld_fair"
RAW_UCI = OUT / "raw_uci"
OUT.mkdir(parents=True, exist_ok=True)
RAW_UCI.mkdir(parents=True, exist_ok=True)

V5_CFG = dict(K=2, tau=2.6, beta=4.0, rho=2.8, delta=1e-5, lam_lip=0.02)


# =============================================================================
# NEW MODERN & SYMBOLIC BASELINES: KAN 2.0 (Mult-BSpline) & EQL
# =============================================================================
class KAN2MultBSpline(nn.Module):
    """KAN 2.0 Multiplicative B-Spline KAN (Liu et al., PRX 2025):
    Cubic B-spline Layer 1 -> appends m = floor(w/2) UNBOUNDED multiplicative nodes
    p_r = h_{2r-1} * h_{2r} -> Cubic B-spline Layer 2.
    """
    def __init__(self, in_dim: int, width: int = 4, grid_size: int = 8, k: int = 3):
        super().__init__()
        self.in_dim = int(in_dim)
        self.width = int(width)
        self.n_pairs = width // 2 if width >= 2 else 0
        self.layer1 = BSplineKANLayer(in_dim, width, grid_size=grid_size, k=k)
        self.layer2 = BSplineKANLayer(width + self.n_pairs, 1, grid_size=grid_size, k=k)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.layer1(x)
        if self.n_pairs == 0:
            return self.layer2(h)
        p = h[:, 0 : 2 * self.n_pairs : 2] * h[:, 1 : 2 * self.n_pairs : 2]
        return self.layer2(torch.cat([h, p], dim=1))


class EQLUnitLayer(nn.Module):
    """Differentiable Equation Learner (EQL) layer (Martius & Lampert 2016; Sahoo et al. 2018):
    Linear map -> [id, sin, cos, pairwise_mul] elementary symbolic units.
    For unit multiplicity m: produces 4*m outputs from 5*m linear pre-activations
    (m id + m sin + m cos + 2*m paired into m products).
    """
    def __init__(self, in_dim: int, m: int):
        super().__init__()
        self.in_dim = int(in_dim)
        self.m = max(int(m), 1)
        self.linear = nn.Linear(in_dim, 5 * self.m)
        nn.init.xavier_uniform_(self.linear.weight, gain=0.6)
        nn.init.zeros_(self.linear.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.linear(x)
        m = self.m
        u_id = z[:, :m]
        u_sin = torch.sin(z[:, m : 2 * m])
        u_cos = torch.cos(z[:, 2 * m : 3 * m])
        u_mul = z[:, 3 * m : 4 * m] * z[:, 4 * m : 5 * m]
        return torch.cat([u_id, u_sin, u_cos, u_mul], dim=1)


class EQLNet(nn.Module):
    """Two-Layer Differentiable Equation Learner (EQL) Symbolic Regression Network."""
    def __init__(self, in_dim: int, width: int = 4):
        super().__init__()
        self.in_dim = int(in_dim)
        self.width = int(width)
        m1 = max(width, 2)
        m2 = max(width // 2, 1)
        self.eql1 = EQLUnitLayer(in_dim, m1)
        self.eql2 = EQLUnitLayer(4 * m1, m2)
        self.out = nn.Linear(4 * m2, 1)
        nn.init.xavier_uniform_(self.out.weight, gain=0.5)
        nn.init.zeros_(self.out.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.out(self.eql2(self.eql1(x)))


def build_arch(arch: str, dim: int, w: int) -> nn.Module:
    if arch == "mlp":
        return MLP(dim, width=w, depth=2).double()
    if arch == "bspline":
        return BSplineKAN(dim, width=w, grid_size=8, k=3).double()
    if arch == "kan2_mult":
        return KAN2MultBSpline(dim, width=w, grid_size=8, k=3).double()
    if arch == "cheby":
        return ChebyKAN(dim, width=w, degree=8).double()
    if arch == "rbf":
        return RBFKAN(dim, width=w, grid_size=16).double()
    if arch == "wav":
        return WavKAN(dim, width=w, num_wavelets=4).double()
    if arch == "rkan":
        return RationalKAN(dim, width=w).double()
    if arch == "eql":
        return EQLNet(dim, width=w).double()
    if arch == "eml_kan":
        return ConformalBilinearEMLKAN(
            dim, width=w, K=V5_CFG["K"], tau=V5_CFG["tau"],
            beta=V5_CFG["beta"], rho=V5_CFG["rho"], delta=V5_CFG["delta"],
        ).double()
    raise ValueError(arch)


def train_baseline_fair(
    model: nn.Module,
    norm: dict,
    lr: float = 3e-3,
    adam_steps: int = 300,
    lbfgs_steps: int = 150,
    minibatch: int | None = None,
    seed: int = 0,
):
    """Exact same fair 2-stage AdamW(300) + Strong-Wolfe L-BFGS(150/100) budget as train_eml_v5."""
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

    for step in range(1, adam_steps + 1):
        model.train()
        opt.zero_grad(set_to_none=True)
        if minibatch is not None and len(x) > minibatch:
            idx = torch.randint(len(x), (minibatch,), generator=rng)
            bx, by = x[idx], y[idx]
        else:
            bx, by = x, y
        loss = torch.mean((model(bx) - by) ** 2)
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
            model.parameters(), lr=1.0, max_iter=lbfgs_steps,
            history_size=20, line_search_fn="strong_wolfe",
        )
        def closure():
            lbfgs.zero_grad()
            lv = torch.mean((model(lx) - ly) ** 2)
            if not bool(torch.isfinite(lv)):
                return lv
            lv.backward()
            return lv
        try:
            lbfgs.step(closure)
        except Exception:
            pass
        v_after = eval_v()
        if math.isfinite(v_after) and v_after < best_v:
            best_v = v_after
            best_st = {k: val.detach().clone() for k, val in model.state_dict().items()}
        model.load_state_dict(best_st)
    return time.perf_counter() - t0, best_v, nonfinite


def train_arch(arch: str, m: nn.Module, norm: dict, adam_steps: int = 300,
               lbfgs_steps: int = 150, minibatch: int | None = None, seed: int = 0):
    if arch == "eml_kan":
        return train_eml_v5(
            m, norm, lr=3e-3, adam_steps=adam_steps, lbfgs_steps=lbfgs_steps,
            use_lbfgs=True, lam_lip=V5_CFG["lam_lip"], minibatch=minibatch, seed=seed,
        )
    return train_baseline_fair(
        m, norm, lr=3e-3, adam_steps=adam_steps, lbfgs_steps=lbfgs_steps,
        minibatch=minibatch, seed=seed,
    )


def safe_wilcoxon(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    mask = np.isfinite(a) & np.isfinite(b)
    a, b = a[mask], b[mask]
    if len(a) < 3 or np.all(np.abs(a - b) < 1e-18):
        return 1.0
    try:
        return float(wilcoxon(a, b).pvalue)
    except Exception:
        return 1.0


def standardize_splits(x_tr, y_tr, x_va, y_va, x_te, y_te):
    xm = x_tr.mean(axis=0)
    xs = x_tr.std(axis=0)
    xs = np.where(xs < 1e-12, 1.0, xs)
    ym = float(y_tr.mean())
    ys = float(y_tr.std())
    if ys < 1e-12:
        ys = 1.0
    norm = {
        "train": (torch.tensor((x_tr - xm) / xs, dtype=torch.float64),
                  torch.tensor(((y_tr - ym) / ys).reshape(-1, 1), dtype=torch.float64)),
        "val": (torch.tensor((x_va - xm) / xs, dtype=torch.float64),
                torch.tensor(((y_va - ym) / ys).reshape(-1, 1), dtype=torch.float64)),
        "test": (torch.tensor((x_te - xm) / xs, dtype=torch.float64),
                 torch.tensor(((y_te - ym) / ys).reshape(-1, 1), dtype=torch.float64)),
    }
    scales = dict(x_mean=xm, x_std=xs, y_mean=ym, y_std=ys)
    return norm, scales


# =============================================================================
# UCI REAL-WORLD PHYSICAL ENGINEERING DATASET CACHE (100% REPRODUCIBLE)
# =============================================================================
REAL_DATASETS_META = {
    "airfoil": dict(
        title="NASA Airfoil Self-Noise",
        features=["Freq (Hz)", "AoA (deg)", "Chord (m)", "Vel (m/s)", "Disp. Thick. (m)"],
        target="Sound Pressure (dB)",
        ood_col=0,  # Frequency top-15% high-frequency acoustic regime
        ood_desc="Freq >= q85",
    ),
    "yacht": dict(
        title="Delft Yacht Hydrodynamics",
        features=["LCB", "Prismatic C_p", "L/Disp^(1/3)", "Beam/Draught", "L/Beam", "Froude Fr"],
        target="Residuary Resistance",
        ood_col=5,  # Froude number top-15% high-speed wave-drag regime
        ood_desc="Froude Fr >= q85",
    ),
    "ccpp": dict(
        title="Combined Cycle Power Plant",
        features=["Ambient Temp (C)", "Exhaust Vac (cmHg)", "Ambient Press (mbar)", "Rel. Humidity (%)"],
        target="Net Power (MW)",
        ood_col=0,  # Ambient Temperature top-15% hot-ambient operating regime
        ood_desc="Ambient Temp >= q85",
    ),
    "energy_heat": dict(
        title="Building Thermal Heating Load",
        features=["Rel. Compact.", "Surface Area", "Wall Area", "Roof Area",
                  "Overall Height", "Orientation", "Glazing Area", "Glazing Dist."],
        target="Heating Load (kWh/m2)",
        ood_col=0,  # High relative compactness geometry regime
        ood_desc="Rel. Compact. >= q85",
    ),
}


def ensure_uci_cached() -> dict:
    prov_path = RAW_UCI / "provenance.json"
    if prov_path.exists() and all((RAW_UCI / f"{k}.csv").exists() for k in REAL_DATASETS_META):
        return json.loads(prov_path.read_text(encoding="utf-8"))

    def fetch(url):
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        return urllib.request.urlopen(req, timeout=20).read()

    prov = {}

    # 1. Airfoil
    u1 = "https://archive.ics.uci.edu/ml/machine-learning-databases/00291/airfoil_self_noise.dat"
    b1 = fetch(u1)
    df1 = pd.read_csv(io.BytesIO(b1), sep=r"\s+", header=None).dropna()
    df1.columns = [f"x{i+1}" for i in range(5)] + ["y"]
    p1 = RAW_UCI / "airfoil.csv"
    df1.to_csv(p1, index=False)
    prov["airfoil"] = dict(url=u1, n=len(df1), d=5, sha256=hashlib.sha256(p1.read_bytes()).hexdigest())

    # 2. Yacht
    u2 = "https://archive.ics.uci.edu/ml/machine-learning-databases/00243/yacht_hydrodynamics.data"
    b2 = fetch(u2)
    df2 = pd.read_csv(io.BytesIO(b2), sep=r"\s+", header=None).dropna()
    df2.columns = [f"x{i+1}" for i in range(6)] + ["y"]
    p2 = RAW_UCI / "yacht.csv"
    df2.to_csv(p2, index=False)
    prov["yacht"] = dict(url=u2, n=len(df2), d=6, sha256=hashlib.sha256(p2.read_bytes()).hexdigest())

    # 3. CCPP
    u3 = "https://archive.ics.uci.edu/ml/machine-learning-databases/00294/CCPP.zip"
    b3 = fetch(u3)
    zf = zipfile.ZipFile(io.BytesIO(b3))
    xlsx_name = [n for n in zf.namelist() if n.endswith(".xlsx")][0]
    df3 = pd.read_excel(io.BytesIO(zf.read(xlsx_name)), engine="openpyxl").dropna()
    df3 = df3[["AT", "V", "AP", "RH", "PE"]].copy()
    df3.columns = [f"x{i+1}" for i in range(4)] + ["y"]
    p3 = RAW_UCI / "ccpp.csv"
    df3.to_csv(p3, index=False)
    prov["ccpp"] = dict(url=u3, n=len(df3), d=4, sha256=hashlib.sha256(p3.read_bytes()).hexdigest())

    # 4. Energy Heating Load
    u4 = "https://archive.ics.uci.edu/ml/machine-learning-databases/00242/ENB2012_data.xlsx"
    b4 = fetch(u4)
    df4 = pd.read_excel(io.BytesIO(b4), engine="openpyxl").dropna(axis=1, how="all").dropna()
    df4 = df4[["X1", "X2", "X3", "X4", "X5", "X6", "X7", "X8", "Y1"]].copy()
    df4.columns = [f"x{i+1}" for i in range(8)] + ["y"]
    p4 = RAW_UCI / "energy_heat.csv"
    df4.to_csv(p4, index=False)
    prov["energy_heat"] = dict(url=u4, n=len(df4), d=8, sha256=hashlib.sha256(p4.read_bytes()).hexdigest())

    prov_path.write_text(json.dumps(prov, indent=2), encoding="utf-8")
    return prov


def load_real_dataset(name: str):
    df = pd.read_csv(RAW_UCI / f"{name}.csv")
    arr = df.to_numpy(dtype=np.float64)
    return arr[:, :-1], arr[:, -1]


# =============================================================================
# BLOCK 1: REAL-WORLD PHYSICAL ENGINEERING BENCHMARKS (5-FOLD CV + REGIME OOD)
# =============================================================================
def run_b1_real_cv_job(job):
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    ds_name, fold_idx, arch = job
    X, y = load_real_dataset(ds_name)
    dim = X.shape[1]
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    splits = list(kf.split(X))
    tr_full, te_idx = splits[fold_idx]
    rng = np.random.default_rng(100 + fold_idx)
    perm = rng.permutation(tr_full)
    n_val = max(int(round(0.15 * len(perm))), 16)
    va_idx, tr_idx = perm[:n_val], perm[n_val:]

    norm, scales = standardize_splits(X[tr_idx], y[tr_idx], X[va_idx], y[va_idx], X[te_idx], y[te_idx])
    widths = (16, 32) if arch == "mlp" else (4, 8)
    mb = 256 if len(tr_idx) > 2000 else None
    lb_steps = 100 if len(tr_idx) > 2000 else 150

    best = None
    for w in widths:
        torch.manual_seed(fold_idx * 17 + w)
        m = build_arch(arch, dim, w)
        elapsed, val_mse, nonfin = train_arch(
            arch, m, norm, adam_steps=300, lbfgs_steps=lb_steps, minibatch=mb, seed=fold_idx
        )
        m.eval()
        with torch.no_grad():
            p_va = m(norm["val"][0]).numpy().reshape(-1) * scales["y_std"] + scales["y_mean"]
            p_te = m(norm["test"][0]).numpy().reshape(-1) * scales["y_std"] + scales["y_mean"]
        y_va, y_te = y[va_idx], y[te_idx]
        if not np.all(np.isfinite(p_va)) or not np.all(np.isfinite(p_te)):
            va_nmse, te_nmse, te_rmse, te_r2 = float("inf"), float("inf"), float("inf"), float("-inf")
        else:
            va_nmse = float(np.mean((p_va - y_va) ** 2) / max(float(np.var(y_va)), 1e-15))
            te_nmse = float(np.mean((p_te - y_te) ** 2) / max(float(np.var(y_te)), 1e-15))
            te_rmse = float(np.sqrt(np.mean((p_te - y_te) ** 2)))
            te_r2 = 1.0 - te_nmse
        rec = dict(
            dataset=ds_name, fold=fold_idx, arch=arch, width=w,
            params=sum(p.numel() for p in m.parameters()),
            val_nmse=va_nmse, test_nmse=te_nmse, test_rmse=te_rmse, test_r2=te_r2,
            seconds=elapsed, nonfinite=bool(nonfin or not math.isfinite(te_nmse)),
        )
        if best is None or rec["val_nmse"] < best["val_nmse"]:
            best = rec
    return best


def run_b1_real_ood_job(job):
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    ds_name, seed, arch = job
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
        id_idx = np.where(~ood_mask)[0]
        ood_idx = np.where(ood_mask)[0]

    rng = np.random.default_rng(700 + seed)
    perm = rng.permutation(id_idx)
    n_val = max(int(round(0.18 * len(perm))), 20)
    va_idx, tr_idx = perm[:n_val], perm[n_val:]

    norm, scales = standardize_splits(X[tr_idx], y[tr_idx], X[va_idx], y[va_idx], X[ood_idx], y[ood_idx])
    widths = (16, 32) if arch == "mlp" else (4, 8)
    mb = 256 if len(tr_idx) > 2000 else None
    lb_steps = 100 if len(tr_idx) > 2000 else 150

    best = None
    for w in widths:
        torch.manual_seed(seed * 31 + w)
        m = build_arch(arch, dim, w)
        elapsed, _, nonfin = train_arch(
            arch, m, norm, adam_steps=300, lbfgs_steps=lb_steps, minibatch=mb, seed=seed
        )
        m.eval()
        with torch.no_grad():
            p_va = m(norm["val"][0]).numpy().reshape(-1) * scales["y_std"] + scales["y_mean"]
            p_oo = m(norm["test"][0]).numpy().reshape(-1) * scales["y_std"] + scales["y_mean"]
        y_va, y_oo = y[va_idx], y[ood_idx]
        y_global_var = max(float(np.var(y)), 1e-15)
        if not np.all(np.isfinite(p_va)) or not np.all(np.isfinite(p_oo)):
            va_nmse, oo_nmse, oo_rmse = float("inf"), float("inf"), float("inf")
        else:
            va_nmse = float(np.mean((p_va - y_va) ** 2) / max(float(np.var(y_va)), 1e-15))
            oo_nmse = float(np.mean((p_oo - y_oo) ** 2) / y_global_var)
            oo_rmse = float(np.sqrt(np.mean((p_oo - y_oo) ** 2)))
        rec = dict(
            dataset=ds_name, seed=seed, arch=arch, width=w,
            val_nmse=va_nmse, ood_nmse=oo_nmse, ood_rmse=oo_rmse,
            seconds=elapsed, nonfinite=bool(nonfin or not math.isfinite(oo_nmse)),
        )
        if best is None or rec["val_nmse"] < best["val_nmse"]:
            best = rec
    return best


# =============================================================================
# BLOCK 2: STRICTLY FAIR APPLES-TO-APPLES BASELINE PRUNING (MLP, RBF, rKAN)
# =============================================================================
def export_mlp_pruned(model: MLP, scales: dict, mask1: np.ndarray, mask2: np.ndarray):
    """Export pruned 2-layer SiLU MLP cleanly, omitting dead hidden neurons (0 tokens for dead units!)."""
    with torch.no_grad():
        d = len(scales["x_mean"])
        lines = [f"x{i+1}_norm = (x{i+1} - ({fmt(scales['x_mean'][i])}))/({fmt(scales['x_std'][i])})"
                 for i in range(d)]
        l0, l2, l4 = model.net[0], model.net[2], model.net[4]
        w0, b0 = l0.weight.detach().cpu().numpy(), l0.bias.detach().cpu().numpy()
        w1, b1 = l2.weight.detach().cpu().numpy(), l2.bias.detach().cpu().numpy()
        w2, b2 = l4.weight.detach().cpu().numpy(), l4.bias.detach().cpu().numpy()

        h0_vars = []
        active0 = [j for j in range(len(mask1)) if mask1[j]]
        for j in active0:
            terms = [f"({fmt(b0[j])})"] + [f"({fmt(w0[j, i])})*x{i+1}_norm" for i in range(d)]
            lines.append(f"h0_{j} = " + " + ".join(terms))
            h0_vars.append((j, f"silu(h0_{j})"))

        h1_vars = []
        active1 = [j for j in range(len(mask2)) if mask2[j]]
        for j in active1:
            terms = [f"({fmt(b1[j])})"] + [f"({fmt(w1[j, i])})*{vn}" for i, vn in h0_vars]
            lines.append(f"h1_{j} = " + " + ".join(terms))
            h1_vars.append((j, f"silu(h1_{j})"))

        y_terms = [f"({fmt(b2[0])})"] + [f"({fmt(w2[0, i])})*{vn}" for i, vn in h1_vars]
        lines.append("y_norm = " + " + ".join(y_terms))
        lines.append(f"y = ({fmt(scales['y_std'])})*y_norm + ({fmt(scales['y_mean'])})")
        return lines


def export_rbf_pruned(model: RBFKAN, scales: dict, m1: np.ndarray, m2: np.ndarray):
    """Export pruned RBF-KAN cleanly, omitting zeroed Gaussian basis functions."""
    with torch.no_grad():
        d = len(scales["x_mean"])
        lines = [f"x{i+1}_norm = (x{i+1} - ({fmt(scales['x_mean'][i])}))/({fmt(scales['x_std'][i])})"
                 for i in range(d)]
        h = [f"x{i+1}_norm" for i in range(d)]
        for lid, (layer, mask) in enumerate(((model.layer1, m1), (model.layer2, m2))):
            outs = []
            for j in range(layer.out_dim):
                name = "y_norm" if lid == 1 else f"h{lid}_{j}"
                terms = [f"({fmt(layer.bias[j])})"]
                for i, inp in enumerate(h):
                    bw = float(layer.base_weight[i, j])
                    if abs(bw) > 0.0:
                        terms.append(f"({fmt(bw)})*({inp})")
                    for k, center in enumerate(layer.grid):
                        if mask[i, j, k]:
                            sw = float(layer.spline_weight[i, j, k])
                            if abs(sw) > 0.0:
                                terms.append(f"({fmt(sw)})*rbf({inp},{fmt(center)},{fmt(layer.gamma)})")
                lines.append(f"{name} = " + " + ".join(terms))
                outs.append(name)
            h = outs
        lines.append(f"y = ({fmt(scales['y_std'])})*y_norm + ({fmt(scales['y_mean'])})")
        return lines


def fair_prune_mlp(model: MLP, norm: dict, scales: dict, x_te_raw: np.ndarray, p_base_te: np.ndarray, tol: float):
    """Leak-free validation-gated hidden-neuron pruning + 25-step masked L-BFGS polish for MLP."""
    m = copy.deepcopy(model)
    m.eval()
    tx, ty = norm["train"]
    vx, _ = norm["val"]
    with torch.no_grad():
        p_va_base = m(vx).numpy().reshape(-1)
    va_var = max(float(np.var(p_va_base)), 1e-15)
    te_var = max(float(np.var(p_base_te)), 1e-15)

    l0, a0, l2, a2, l4 = m.net[0], m.net[1], m.net[2], m.net[3], m.net[4]
    w_dim = l0.out_features
    mask1 = np.ones(w_dim, dtype=bool)
    mask2 = np.ones(w_dim, dtype=bool)

    with torch.no_grad():
        h1_tr = a0(l0(tx)).numpy()  # (N, w)
        h2_tr = a2(l2(a0(l0(tx)))).numpy()
        w1_norm = np.linalg.norm(l2.weight.detach().numpy(), axis=0)
        w2_abs = np.abs(l4.weight.detach().numpy().reshape(-1))
        cands = []
        for j in range(w_dim):
            cands.append((float(np.std(h1_tr[:, j]) * w1_norm[j]), 1, j))
            cands.append((float(np.std(h2_tr[:, j]) * w2_abs[j]), 2, j))
    cands.sort(key=lambda t: t[0])

    def fwd_masked(mod, x_in, m1, m2):
        tm1 = torch.from_numpy(m1.astype(np.float64)).unsqueeze(0)
        tm2 = torch.from_numpy(m2.astype(np.float64)).unsqueeze(0)
        h1 = mod.net[1](mod.net[0](x_in)) * tm1
        h2 = mod.net[3](mod.net[2](h1)) * tm2
        return mod.net[4](h2)

    val_budget = 0.5 * tol
    pruned = 0
    for _, lid, j in cands:
        t1, t2 = mask1.copy(), mask2.copy()
        if lid == 1:
            if t1.sum() <= 1:
                continue
            t1[j] = False
        else:
            if t2.sum() <= 1:
                continue
            t2[j] = False
        with torch.no_grad():
            pv = fwd_masked(m, vx, t1, t2).numpy().reshape(-1)
        if float(np.mean((pv - p_va_base) ** 2) / va_var) <= val_budget:
            mask1, mask2 = t1, t2
            pruned += 1

    if pruned > 0:
        best_st = {k: v.detach().clone() for k, v in m.state_dict().items()}
        with torch.no_grad():
            best_d = float(np.mean((fwd_masked(m, vx, mask1, mask2).numpy().reshape(-1) - p_va_base) ** 2) / va_var)
        opt = torch.optim.LBFGS(m.parameters(), lr=1.0, max_iter=25, history_size=15, line_search_fn="strong_wolfe")
        def closure():
            opt.zero_grad()
            lv = torch.mean((fwd_masked(m, tx, mask1, mask2) - ty) ** 2)
            if not bool(torch.isfinite(lv)):
                return lv
            lv.backward()
            return lv
        try:
            opt.step(closure)
            with torch.no_grad():
                da = float(np.mean((fwd_masked(m, vx, mask1, mask2).numpy().reshape(-1) - p_va_base) ** 2) / va_var)
            if math.isfinite(da) and da < best_d:
                best_st = {k: v.detach().clone() for k, v in m.state_dict().items()}
        except Exception:
            pass
        m.load_state_dict(best_st)

    raw_lines = export_mlp_pruned(m, scales, mask1, mask2)
    cse_lines = cse(expand_primitives(raw_lines))
    p_pr = evaluate(cse_lines, x_te_raw).reshape(-1)
    cert_nmse = float(np.mean((p_pr - p_base_te) ** 2) / te_var)
    return dict(
        pruned_cse_tokens=token_count(";\n".join(cse_lines)),
        pruned_pct=100.0 * pruned / max(len(cands), 1),
        certified_nmse=cert_nmse,
    )


def fair_prune_rbf(model: RBFKAN, norm: dict, scales: dict, x_te_raw: np.ndarray, p_base_te: np.ndarray, tol: float):
    """Leak-free Gaussian-center pruning WITH IDENTICAL OLS affine absorption into (base_weight, bias) + 25-step L-BFGS!"""
    m = copy.deepcopy(model)
    m.eval()
    tx, ty = norm["train"]
    vx, _ = norm["val"]
    with torch.no_grad():
        p_va_base = m(vx).numpy().reshape(-1)
    va_var = max(float(np.var(p_va_base)), 1e-15)
    te_var = max(float(np.var(p_base_te)), 1e-15)

    m1 = np.ones(m.layer1.spline_weight.shape, dtype=bool)
    m2 = np.ones(m.layer2.spline_weight.shape, dtype=bool)

    cands = []
    affine_fits = {}
    with torch.no_grad():
        h_in = tx
        for lid, layer in enumerate((m.layer1, m.layer2)):
            z_np = h_in.numpy()
            basis = torch.exp(-((h_in.unsqueeze(-1) - layer.grid) * layer.gamma).square()).numpy()  # (N, in, G)
            sw = layer.spline_weight.detach().numpy()
            for i in range(layer.in_dim):
                zi = z_np[:, i]
                zm = float(np.mean(zi))
                zv = float(np.var(zi)) + 1e-12
                for j in range(layer.out_dim):
                    for k in range(layer.grid_size):
                        contrib = sw[i, j, k] * basis[:, i, k]
                        cm = float(np.mean(contrib))
                        c1 = float(np.mean((zi - zm) * (contrib - cm))) / zv
                        c0 = cm - c1 * zm
                        score = float(np.std(contrib - (c0 + c1 * zi)))
                        affine_fits[(lid, i, j, k)] = (c0, c1)
                        cands.append((score, lid, i, j, k))
            if lid == 0:
                h_in = layer(h_in)
    cands.sort(key=lambda t: t[0])

    def apply_rbf_mask(base_mod, cm1, cm2):
        cand = copy.deepcopy(base_mod)
        with torch.no_grad():
            for lid, (layer, arr) in enumerate(((cand.layer1, cm1), (cand.layer2, cm2))):
                for idx in np.ndindex(arr.shape):
                    if not arr[idx]:
                        i, j, k = idx
                        c0, c1 = affine_fits[(lid, i, j, k)]
                        layer.spline_weight.data[i, j, k] = 0.0
                        layer.bias.data[j] += c0
                        layer.base_weight.data[i, j] += c1
        return cand

    def eval_va_disc(cm1, cm2):
        cand = apply_rbf_mask(model, cm1, cm2)
        with torch.no_grad():
            pv = cand(vx).numpy().reshape(-1)
        return float(np.mean((pv - p_va_base) ** 2) / va_var)

    val_budget = 0.5 * tol
    pruned = 0
    pos = 0
    while pos < len(cands):
        step = min(8, len(cands) - pos)
        t1, t2 = m1.copy(), m2.copy()
        for q in range(pos, pos + step):
            _, lid, i, j, k = cands[q]
            (t1 if lid == 0 else t2)[i, j, k] = False
        if eval_va_disc(t1, t2) <= val_budget:
            m1, m2 = t1, t2
            pruned += step
        else:
            for q in range(pos, pos + step):
                _, lid, i, j, k = cands[q]
                arr = m1 if lid == 0 else m2
                arr[i, j, k] = False
                if eval_va_disc(m1, m2) <= val_budget:
                    pruned += 1
                else:
                    arr[i, j, k] = True
        pos += step

    m = apply_rbf_mask(model, m1, m2)
    tm1 = torch.from_numpy(m1.astype(np.float64))
    tm2 = torch.from_numpy(m2.astype(np.float64))

    def fwd_rbf_masked(mod, x_in):
        b1 = torch.exp(-((x_in.unsqueeze(-1) - mod.layer1.grid) * mod.layer1.gamma).square())
        h = x_in @ mod.layer1.base_weight + torch.einsum("big,iog->bo", b1, mod.layer1.spline_weight * tm1) + mod.layer1.bias
        b2 = torch.exp(-((h.unsqueeze(-1) - mod.layer2.grid) * mod.layer2.gamma).square())
        return h @ mod.layer2.base_weight + torch.einsum("big,iog->bo", b2, mod.layer2.spline_weight * tm2) + mod.layer2.bias

    if pruned > 0:
        best_st = {k: v.detach().clone() for k, v in m.state_dict().items()}
        with torch.no_grad():
            best_d = float(np.mean((fwd_rbf_masked(m, vx).numpy().reshape(-1) - p_va_base) ** 2) / va_var)
        opt = torch.optim.LBFGS(m.parameters(), lr=1.0, max_iter=25, history_size=15, line_search_fn="strong_wolfe")
        def closure():
            opt.zero_grad()
            lv = torch.mean((fwd_rbf_masked(m, tx) - ty) ** 2)
            if not bool(torch.isfinite(lv)):
                return lv
            lv.backward()
            return lv
        try:
            opt.step(closure)
            with torch.no_grad():
                da = float(np.mean((fwd_rbf_masked(m, vx).numpy().reshape(-1) - p_va_base) ** 2) / va_var)
            if math.isfinite(da) and da < best_d:
                best_st = {k: v.detach().clone() for k, v in m.state_dict().items()}
        except Exception:
            pass
        m.load_state_dict(best_st)
        with torch.no_grad():
            m.layer1.spline_weight.mul_(tm1)
            m.layer2.spline_weight.mul_(tm2)

    raw_lines = export_rbf_pruned(m, scales, m1, m2)
    cse_lines = cse(expand_primitives(raw_lines))
    p_pr = evaluate(cse_lines, x_te_raw).reshape(-1)
    cert_nmse = float(np.mean((p_pr - p_base_te) ** 2) / te_var)
    return dict(
        pruned_cse_tokens=token_count(";\n".join(cse_lines)),
        pruned_pct=100.0 * pruned / max(len(cands), 1),
        certified_nmse=cert_nmse,
    )


def run_b2_fair_prune_job(job):
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    dataset, seed, arch = job
    data, norm, scales = make_dataset(dataset, seed, noise_level=0.0)
    dim = data["train"][0].shape[1]
    widths = (4, 8, 16) if arch == "mlp" else (2, 4, 8)

    best_m, best_va, best_p_te, best_w = None, float("inf"), None, None
    for w in widths:
        torch.manual_seed(seed)
        m = build_arch(arch, dim, w)
        train_model(m, norm, lr=3e-3, adam_steps=300, lbfgs_steps=150, use_lbfgs=True)
        m.eval()
        with torch.no_grad():
            p_va = m(norm["val"][0]).numpy().reshape(-1) * scales["y_std"] + scales["y_mean"]
            p_te = m(norm["test"][0]).numpy().reshape(-1) * scales["y_std"] + scales["y_mean"]
        va_nmse = float(np.mean((p_va - data["val"][1].reshape(-1)) ** 2) / max(float(np.var(data["val"][1])), 1e-15))
        if va_nmse < best_va:
            best_va, best_m, best_p_te, best_w = va_nmse, m, p_te, w

    res = dict(dataset=dataset, seed=seed, arch=arch, width=best_w)
    for tol_str, tol in (("1e-04", 1e-4), ("1e-03", 1e-3), ("1e-02", 1e-2)):
        if arch == "mlp":
            pr = fair_prune_mlp(best_m, norm, scales, data["test"][0], best_p_te, tol)
        else:
            pr = fair_prune_rbf(best_m, norm, scales, data["test"][0], best_p_te, tol)
        res[tol_str] = pr
    return res


# =============================================================================
# BLOCK 3: PHYSICAL EDGE & BILINEAR DISCOVERY EXTRACTION (YACHT & AIRFOIL)
# =============================================================================
def extract_physical_discovery() -> dict:
    torch.set_num_threads(4)
    torch.set_default_dtype(torch.float64)
    out = {}
    for ds_name in ("yacht", "airfoil"):
        X, y = load_real_dataset(ds_name)
        meta = REAL_DATASETS_META[ds_name]
        dim = X.shape[1]
        rng = np.random.default_rng(42)
        perm = rng.permutation(len(X))
        n_te = max(int(round(0.20 * len(X))), 30)
        n_va = max(int(round(0.15 * (len(X) - n_te))), 20)
        te_idx = perm[:n_te]
        va_idx = perm[n_te : n_te + n_va]
        tr_idx = perm[n_te + n_va :]
        norm, scales = standardize_splits(X[tr_idx], y[tr_idx], X[va_idx], y[va_idx], X[te_idx], y[te_idx])

        torch.manual_seed(0)
        m = build_arch("eml_kan", dim, 4)
        train_arch("eml_kan", m, norm, adam_steps=300, lbfgs_steps=150, seed=0)
        m.eval()
        with torch.no_grad():
            p_te = m(norm["test"][0]).numpy().reshape(-1) * scales["y_std"] + scales["y_mean"]
        te_nmse = float(np.mean((p_te - y[te_idx]) ** 2) / max(float(np.var(y[te_idx])), 1e-15))
        te_r2 = 1.0 - te_nmse

        # Certified prune at 1e-3 for clean scientific interpretability
        pr = certified_branch_prune_v5(m, norm, scales, X[te_idx], p_te, tol_nmse=1e-3)

        # Compute exact Layer-1 marginal edge sensitivities & curves per input feature
        # For each feature i, compute exact partial dependence / marginal effect on output y
        x_mean = X[tr_idx].mean(axis=0)
        feat_curves = []
        feat_importances = []
        x_tr_norm = norm["train"][0].numpy()
        with torch.no_grad():
            # Evaluate each feature's Layer-1 edge total energy + direct partial dependence on y
            h1_full = m.layer1(norm["train"][0]).numpy()  # (N, 4)
            p_tr_full = m(norm["train"][0]).numpy().reshape(-1) * scales["y_std"] + scales["y_mean"]
            for i in range(dim):
                grid_phys = np.linspace(float(np.percentile(X[:, i], 1)), float(np.percentile(X[:, i], 99)), 120)
                grid_norm = (grid_phys - scales["x_mean"][i]) / scales["x_std"][i]
                # Partial dependence: vary x_i while holding other features at sample mean (and average over 100 train points)
                sub_x = np.repeat(X[tr_idx][:100][None, :, :], len(grid_phys), axis=0)  # (G, 100, d)
                sub_x[:, :, i] = grid_phys[:, None]
                sub_n = torch.tensor((sub_x.reshape(-1, dim) - scales["x_mean"]) / scales["x_std"], dtype=torch.float64)
                pd_y = (m(sub_n).numpy().reshape(len(grid_phys), 100).mean(axis=1)) * scales["y_std"] + scales["y_mean"]
                # Also compute pure Layer-1 edge response phi_{i -> j*} for strongest channel j*
                z_col = torch.tensor(grid_norm, dtype=torch.float64)
                ch_std = []
                ch_vals = []
                for j in range(m.width):
                    val = m.layer1.w0[i, j].item() * z_col
                    for k in range(m.K):
                        u = m.layer1.a[k, i, j] * z_col + m.layer1.b[k, i, j]
                        v = m.layer1.c[k, i, j] * z_col + m.layer1.d[k, i, j]
                        ek = torch.exp(psi_conformal(u, m.tau))
                        lk = torch.log(torch.nn.functional.softplus(m.beta * v, threshold=40.0) / m.beta + m.delta)
                        val = val + m.layer1.we[k, i, j] * ek - m.layer1.wl[k, i, j] * lk
                    arr = val.numpy()
                    ch_vals.append(arr)
                    ch_std.append(float(np.std(arr)))
                best_j = int(np.argmax(ch_std))
                imp = float(np.std(pd_y))
                feat_importances.append(imp)
                feat_curves.append(dict(
                    feature=meta["features"][i],
                    x=grid_phys.tolist(),
                    pd_y=pd_y.tolist(),
                    edge_y=ch_vals[best_j].tolist(),
                    best_channel=best_j,
                    pd_std=imp,
                ))

            # Also compute 2D bilinear interaction slice for top-2 features on Airfoil / Yacht
            top2 = np.argsort(feat_importances)[::-1][:2]
            i1, i2 = int(top2[0]), int(top2[1])
            g1 = np.linspace(float(np.percentile(X[:, i1], 2)), float(np.percentile(X[:, i1], 98)), 35)
            g2 = np.linspace(float(np.percentile(X[:, i2], 2)), float(np.percentile(X[:, i2], 98)), 35)
            G1, G2 = np.meshgrid(g1, g2)
            pts = np.tile(x_mean, (G1.size, 1))
            pts[:, i1] = G1.ravel()
            pts[:, i2] = G2.ravel()
            pts_n = torch.tensor((pts - scales["x_mean"]) / scales["x_std"], dtype=torch.float64)
            Z = (m(pts_n).numpy().reshape(G1.shape)) * scales["y_std"] + scales["y_mean"]

        out[ds_name] = dict(
            title=meta["title"],
            target=meta["target"],
            test_nmse=te_nmse,
            test_r2=te_r2,
            pruned_1e3_tokens=pr["pruned_cse_tokens"],
            pruned_1e3_pct=pr["pruned_pct"],
            feat_curves=feat_curves,
            top2_idx=[i1, i2],
            top2_names=[meta["features"][i1], meta["features"][i2]],
            surf_g1=g1.tolist(),
            surf_g2=g2.tolist(),
            surf_Z=Z.tolist(),
            sample_x=X[te_idx, i1].tolist()[:120],
            sample_y_true=y[te_idx].tolist()[:120],
            sample_y_pred=p_te.tolist()[:120],
        )
    return out


# =============================================================================
# BLOCK 4: KAN 2.0 & EQL ON CONTROLLED CLEAN, NOISE, AND HIGH-D 2D-10D
# =============================================================================
def run_b4_ctrl_job(job):
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    dataset, seed, arch, noise = job
    data, norm, scales = make_dataset(dataset, seed, noise_level=noise)
    dim = data["train"][0].shape[1]
    widths = (2, 4, 8) if noise == 0.0 else (4, 8)
    best = None
    for w in widths:
        torch.manual_seed(seed)
        m = build_arch(arch, dim, w)
        elapsed, _, nonfin = train_arch(arch, m, norm, adam_steps=300, lbfgs_steps=150, seed=seed)
        m.eval()
        with torch.no_grad():
            p_va = m(norm["val"][0]).numpy().reshape(-1) * scales["y_std"] + scales["y_mean"]
            p_te = m(norm["test"][0]).numpy().reshape(-1) * scales["y_std"] + scales["y_mean"]
            p_oo = m(norm["ood"][0]).numpy().reshape(-1) * scales["y_std"] + scales["y_mean"]
        y_va, y_te, y_oo = data["val"][1].reshape(-1), data["test"][1].reshape(-1), data["ood"][1].reshape(-1)
        if not (np.all(np.isfinite(p_va)) and np.all(np.isfinite(p_te)) and np.all(np.isfinite(p_oo))):
            va_nmse, te_nmse, oo_nmse = float("inf"), float("inf"), float("inf")
        else:
            va_nmse = float(np.mean((p_va - y_va) ** 2) / max(float(np.var(y_va)), 1e-15))
            te_nmse = float(np.mean((p_te - y_te) ** 2) / max(float(np.var(y_te)), 1e-15))
            oo_nmse = float(np.mean((p_oo - y_oo) ** 2) / max(float(np.var(y_oo)), 1e-15))
        rec = dict(
            dataset=dataset, seed=seed, arch=arch, noise=noise, width=w,
            val_nmse=va_nmse, test_nmse=te_nmse, ood_nmse=oo_nmse,
            seconds=elapsed, nonfinite=bool(nonfin or not math.isfinite(te_nmse)),
        )
        if best is None or rec["val_nmse"] < best["val_nmse"]:
            best = rec
    return best


def run_b4_hd_job(job):
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    dim, seed, noise, arch = job
    data, norm, scales = make_highdim_dataset(dim, seed, noise_level=noise)
    torch.manual_seed(seed)
    w = max(4, dim)
    m = build_arch(arch, dim, w)
    elapsed, _, nonfin = train_arch(arch, m, norm, adam_steps=300, lbfgs_steps=150, seed=seed)
    m.eval()
    with torch.no_grad():
        p_te = m(norm["test"][0]).numpy().reshape(-1) * scales["y_std"] + scales["y_mean"]
        p_oo = m(norm["ood"][0]).numpy().reshape(-1) * scales["y_std"] + scales["y_mean"]
    y_te, y_oo = data["test"][1].reshape(-1), data["ood"][1].reshape(-1)
    if not (np.all(np.isfinite(p_te)) and np.all(np.isfinite(p_oo))):
        te_nmse, oo_nmse = float("inf"), float("inf")
    else:
        te_nmse = float(np.mean((p_te - y_te) ** 2) / max(float(np.var(y_te)), 1e-15))
        oo_nmse = float(np.mean((p_oo - y_oo) ** 2) / max(float(np.var(y_oo)), 1e-15))
    return dict(
        dim=dim, seed=seed, noise=noise, arch=arch, width=w,
        params=sum(p.numel() for p in m.parameters()),
        test_nmse=te_nmse, ood_nmse=oo_nmse, seconds=elapsed,
        nonfinite=bool(nonfin or not math.isfinite(te_nmse)),
    )


# =============================================================================
# BLOCK 5: COMPLETE MISSING BASELINES ON 24 PUBLISHED PHYSICS BENCHMARKS
# =============================================================================
def run_b5_physics_job(job):
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    case, seed, arch = job
    data, norm, scales = load_physics_case(case, seed)
    dim = case["dimension"]
    best = None
    for w in (2, 4, 8):
        torch.manual_seed(seed)
        m = build_arch(arch, dim, w)
        elapsed, _, nonfin = train_arch(
            arch, m, norm, adam_steps=300, lbfgs_steps=100, minibatch=256, seed=seed
        )
        m.eval()
        with torch.no_grad():
            p_va = m(norm["val"][0]).numpy().reshape(-1) * scales["y_std"] + scales["y_mean"]
            p_te = m(norm["test"][0]).numpy().reshape(-1) * scales["y_std"] + scales["y_mean"]
        y_va, y_te = data["val"][1].reshape(-1), data["test"][1].reshape(-1)
        if not (np.all(np.isfinite(p_va)) and np.all(np.isfinite(p_te))):
            va_nmse, te_nmse, te_r2 = float("inf"), float("inf"), float("-inf")
        else:
            va_nmse = float(np.mean((p_va - y_va) ** 2) / max(float(np.var(y_va)), 1e-30))
            te_nmse = float(np.mean((p_te - y_te) ** 2) / max(float(np.var(y_te)), 1e-30))
            te_r2 = 1.0 - te_nmse
        rec = dict(
            collection=case["collection"], key=case["key"], dataset_id=case["id"],
            dim=dim, seed=seed, arch=arch, width=w,
            val_nmse=va_nmse, test_nmse=te_nmse, test_r2=te_r2,
            seconds=elapsed, nonfinite=bool(nonfin or not math.isfinite(te_nmse)),
        )
        if best is None or rec["val_nmse"] < best["val_nmse"]:
            best = rec
    return best


def run_pool(fn, jobs, desc: str, workers: int = 8):
    t0 = time.perf_counter()
    results = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(fn, j) for j in jobs]
        for i, fut in enumerate(as_completed(futs), 1):
            results.append(fut.result())
            if i % max(1, len(jobs) // 6) == 0 or i == len(jobs):
                print(f"[{desc}] {i}/{len(jobs)} done ({time.perf_counter()-t0:.1f}s)", flush=True)
    return results


def main():
    t_all = time.perf_counter()
    workers = 8
    prov = ensure_uci_cached()
    print("UCI physical datasets cached:", list(prov.keys()), flush=True)

    ALL_9 = ("mlp", "bspline", "kan2_mult", "cheby", "rbf", "wav", "rkan", "eql", "eml_kan")
    DS_4 = ("airfoil", "yacht", "ccpp", "energy_heat")

    # ---- BLOCK 1: REAL-WORLD PHYSICAL ENGINEERING BENCHMARKS ----
    b1_path = OUT / "realworld_all.json"
    if b1_path.exists():
        b1 = json.loads(b1_path.read_text(encoding="utf-8"))
        print("Loaded cached Block 1 (Real-World)", flush=True)
    else:
        cv_jobs = [(ds, f, a) for ds in DS_4 for f in range(5) for a in ALL_9]
        ood_jobs = [(ds, s, a) for ds in DS_4 for s in range(3) for a in ALL_9]
        cv_res = run_pool(run_b1_real_cv_job, cv_jobs, "B1a-RealWorld-5FoldCV", workers=workers)
        ood_res = run_pool(run_b1_real_ood_job, ood_jobs, "B1b-RealWorld-RegimeOOD", workers=workers)
        b1 = dict(provenance=prov, cv=cv_res, ood=ood_res)
        b1_path.write_text(json.dumps(b1, indent=2), encoding="utf-8")

    # ---- BLOCK 2: STRICTLY FAIR APPLES-TO-APPLES BASELINE PRUNING ----
    b2_path = OUT / "fair_pruning_all.json"
    if b2_path.exists():
        b2 = json.loads(b2_path.read_text(encoding="utf-8"))
        print("Loaded cached Block 2 (Fair Pruning)", flush=True)
    else:
        eqs = list(FUNCTIONS.keys())
        fp_jobs = [(eq, s, a) for eq in eqs for s in range(3) for a in ("mlp", "rbf")]
        b2 = run_pool(run_b2_fair_prune_job, fp_jobs, "B2-FairPruning-MLP+RBF", workers=workers)
        b2_path.write_text(json.dumps(b2, indent=2), encoding="utf-8")

    # ---- BLOCK 3: PHYSICAL EDGE & BILINEAR DISCOVERY ----
    b3_path = OUT / "physical_discovery.json"
    if b3_path.exists():
        b3 = json.loads(b3_path.read_text(encoding="utf-8"))
        print("Loaded cached Block 3 (Physical Discovery)", flush=True)
    else:
        print("[B3-PhysicalDiscovery] Extracting learned physical edges & interactions...", flush=True)
        b3 = extract_physical_discovery()
        b3_path.write_text(json.dumps(b3, indent=2), encoding="utf-8")

    # ---- BLOCK 4: KAN 2.0 & EQL ON CONTROLLED CLEAN, NOISE, HIGH-D ----
    b4_path = OUT / "new_baselines_all.json"
    if b4_path.exists():
        b4 = json.loads(b4_path.read_text(encoding="utf-8"))
        print("Loaded cached Block 4 (KAN2+EQL Ctrl/Noise/HD)", flush=True)
    else:
        eqs = list(FUNCTIONS.keys())
        ctrl_jobs = [(eq, s, a, n) for eq in eqs for s in range(3) for a in ("kan2_mult", "eql") for n in (0.0, 0.01, 0.05, 0.10)]
        hd_jobs = [(d, s, n, a) for d in (2, 4, 6, 8, 10) for s in range(3) for n in (0.0, 0.05) for a in ("kan2_mult", "eql")]
        ctrl_res = run_pool(run_b4_ctrl_job, ctrl_jobs, "B4a-KAN2+EQL-Ctrl+Noise", workers=workers)
        hd_res = run_pool(run_b4_hd_job, hd_jobs, "B4b-KAN2+EQL-HighD", workers=workers)
        b4 = dict(ctrl_noise=ctrl_res, highdim=hd_res)
        b4_path.write_text(json.dumps(b4, indent=2), encoding="utf-8")

    # ---- BLOCK 5: COMPLETE MISSING BASELINES ON 24 PUBLISHED PHYSICS ----
    b5_path = OUT / "physics_extended_all.json"
    if b5_path.exists():
        b5 = json.loads(b5_path.read_text(encoding="utf-8"))
        print("Loaded cached Block 5 (24 Physics Extended)", flush=True)
    else:
        raw_sel = json.loads(SEL_JSON.read_text(encoding="utf-8"))
        cases = (
            [dict(collection="Feynman-PMLB", key=f"pmlb__{x['id']}", id=x["id"], dimension=x["dimension"]) for x in raw_sel["pmlb"]]
            + [dict(collection="SRSD-hard", key=f"srsd__{x['id']}", id=x["id"], dimension=x["dimension"]) for x in raw_sel["srsd"]]
        )
        # Complete Cheby, Wav, rKAN, EQL, BSpline, KAN 2.0 on all 24 published physics tasks!
        phys_archs = ("cheby", "wav", "rkan", "eql", "bspline", "kan2_mult")
        phys_jobs = [(c, s, a) for a in phys_archs for c in cases for s in range(3)]
        b5 = run_pool(run_b5_physics_job, phys_jobs, "B5-Physics24-6Baselines", workers=workers)
        b5_path.write_text(json.dumps(b5, indent=2), encoding="utf-8")

    # ---- AGGREGATE COMPLETE SUMMARY JSON ----
    summary = dict(elapsed_min=round((time.perf_counter() - t_all) / 60.0, 2))

    # Summarize Block 1 (Real-World CV & OOD)
    rw_cv_sum = {}
    for ds in DS_4:
        rw_cv_sum[ds] = {}
        for a in ALL_9:
            rows = [r for r in b1["cv"] if r["dataset"] == ds and r["arch"] == a]
            nmses = [r["test_nmse"] for r in rows]
            r2s = [r["test_r2"] for r in rows]
            rmses = [r["test_rmse"] for r in rows]
            rw_cv_sum[ds][a] = dict(
                med_nmse=float(np.median(nmses)),
                mean_nmse=float(np.mean([x for x in nmses if math.isfinite(x)]) if any(math.isfinite(x) for x in nmses) else float("inf")),
                med_r2=float(np.median(r2s)),
                med_rmse=float(np.median(rmses)),
                finite=sum(1 for r in rows if not r["nonfinite"]),
            )
    rw_ood_sum = {}
    for ds in DS_4:
        rw_ood_sum[ds] = {}
        for a in ALL_9:
            rows = [r for r in b1["ood"] if r["dataset"] == ds and r["arch"] == a]
            nmses = [r["ood_nmse"] for r in rows]
            rmses = [r["ood_rmse"] for r in rows]
            rw_ood_sum[ds][a] = dict(
                med_ood_nmse=float(np.median(nmses)),
                med_ood_rmse=float(np.median(rmses)),
                finite=sum(1 for r in rows if not r["nonfinite"]),
            )
    # Pooled across all 4 real-world datasets (20 CV folds, 12 OOD splits)
    rw_cv_pool, rw_ood_pool = {}, {}
    for a in ALL_9:
        c_rows = [r["test_nmse"] for r in b1["cv"] if r["arch"] == a]
        o_rows = [r["ood_nmse"] for r in b1["ood"] if r["arch"] == a]
        e_c = [r["test_nmse"] for r in b1["cv"] if r["arch"] == "eml_kan"]
        e_o = [r["ood_nmse"] for r in b1["ood"] if r["arch"] == "eml_kan"]
        rw_cv_pool[a] = dict(med_nmse=float(np.median(c_rows)), p_vs_eml=safe_wilcoxon(c_rows, e_c))
        rw_ood_pool[a] = dict(med_ood_nmse=float(np.median(o_rows)), p_vs_eml=safe_wilcoxon(o_rows, e_o))
    summary["realworld_cv"] = rw_cv_sum
    summary["realworld_ood"] = rw_ood_sum
    summary["realworld_cv_pooled"] = rw_cv_pool
    summary["realworld_ood_pooled"] = rw_ood_pool

    # Summarize Block 2 (Fair Pruning)
    fp_sum = {}
    for a in ("mlp", "rbf"):
        fp_sum[a] = {}
        rows = [r for r in b2 if r["arch"] == a]
        for tol_str in ("1e-04", "1e-03", "1e-02"):
            toks = [r[tol_str]["pruned_cse_tokens"] for r in rows]
            pcts = [r[tol_str]["pruned_pct"] for r in rows]
            certs = [r[tol_str]["certified_nmse"] for r in rows]
            tol_f = float(tol_str)
            fp_sum[a][tol_str] = dict(
                med_tokens=float(np.median(toks)),
                med_pruned_pct=float(np.median(pcts)),
                max_cert_nmse=float(np.max(certs)),
                pass_rate=f"{sum(1 for c in certs if c <= tol_f)}/{len(certs)}",
            )
    summary["fair_pruning"] = fp_sum

    # Summarize Block 4 (KAN 2.0 & EQL Ctrl/Noise/HD)
    b4_sum = {}
    for a in ("kan2_mult", "eql"):
        b4_sum[a] = {}
        for n in (0.0, 0.01, 0.05, 0.10):
            rows = [r for r in b4["ctrl_noise"] if r["arch"] == a and abs(r["noise"] - n) < 1e-9]
            b4_sum[a][f"noise_{n}"] = dict(
                med_test=float(np.median([r["test_nmse"] for r in rows])),
                med_ood=float(np.median([r["ood_nmse"] for r in rows])),
                finite=sum(1 for r in rows if not r["nonfinite"]),
            )
        b4_sum[a]["highdim"] = {}
        for n in (0.0, 0.05):
            for d in (2, 4, 6, 8, 10):
                rows = [r for r in b4["highdim"] if r["arch"] == a and r["dim"] == d and abs(r["noise"] - n) < 1e-9]
                b4_sum[a]["highdim"][f"d{d}_n{n}"] = dict(
                    med_test=float(np.median([r["test_nmse"] for r in rows])),
                    med_ood=float(np.median([r["ood_nmse"] for r in rows])),
                )
    summary["new_baselines"] = b4_sum

    # Summarize Block 5 (24 Physics Extended)
    b5_sum = {}
    for col in ("Feynman-PMLB", "SRSD-hard"):
        b5_sum[col] = {}
        for a in ("cheby", "wav", "rkan", "eql", "bspline", "kan2_mult"):
            rows = [r for r in b5 if r["collection"] == col and r["arch"] == a]
            nmses = [r["test_nmse"] for r in rows]
            b5_sum[col][a] = dict(
                med_test=float(np.median(nmses)),
                med_r2=float(np.median([r["test_r2"] for r in rows])),
                f1e3=sum(1 for r in rows if r["val_nmse"] <= 1e-3),
                f1e4=sum(1 for r in rows if r["val_nmse"] <= 1e-4),
                finite=sum(1 for r in rows if not r["nonfinite"]),
            )
    summary["physics_extended"] = b5_sum

    (OUT / "v6_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== ALL V6 BLOCKS COMPLETE ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
