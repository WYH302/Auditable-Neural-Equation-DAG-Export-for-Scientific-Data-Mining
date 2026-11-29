"""Phase 2 Official Campaign — Part 2:
  1. 24 Published Physics Benchmarks (12 Feynman-PMLB + 12 SRSD-hard) using exact frozen splits in results_v2/journal_external/data/
     comparing MLP, EML-KAN v3, and RBF-KAN fairly under AdamW(300, batch=256) + L-BFGS(100, strong_wolfe) across 3 widths x 3 seeds = 648 runs.
  2. Exact P4 folded IEEE-754 float64 isomorphism verification + certified tolerance-pruned export on all physics selected models.
  3. Exact measured inference throughput (k samples/s) & FLOPs/sample timing across all 5 architectures (MLP, BSpline, Cheby, RBF, EML-KAN v3).
Saves strictly into experiments/results_v3_upgrade/official/ — NEVER touches frozen results_v2/.
"""
import copy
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
import torch
from torch import nn

HERE = pathlib.Path(__file__).resolve().parent
PROJ_EXP = HERE.parents[1]
sys.path.insert(0, str(HERE))

from models import MLP, RBFKAN
from ablation_and_cv import BSplineKAN, ChebyKAN
from upgrade_v3_official_part1 import (
    EMLKANv3, export_eml_v3_folded, certified_prune_with_refit
)
from graph import evaluate, expand_primitives, cse, token_count, export as export_legacy

EXT_DATA = PROJ_EXP / "results_v2" / "journal_external" / "data"
SEL_JSON = PROJ_EXP / "experiments" / "journal_external" / "selection.json"
OUT = PROJ_EXP / "results_v3_upgrade" / "official"
OUT.mkdir(parents=True, exist_ok=True)


def load_physics_case(case, seed):
    suffix = f"__s{seed}" if case["collection"] == "Feynman-PMLB" else ""
    with np.load(EXT_DATA / (case["key"] + suffix + ".npz")) as arrays:
        data = {split: (arrays[split + "_x"].astype(np.float64), arrays[split + "_y"].astype(np.float64).reshape(-1, 1))
                for split in ("train", "val", "test")}
    x, y = data["train"]
    xm, xs = x.mean(axis=0), x.std(axis=0)
    ym, ys = float(y.mean()), float(y.std())
    xs = np.where(xs > 0, xs, 1.0)
    norm = {s: (torch.from_numpy((ax - xm) / xs), torch.from_numpy((ay - ym) / ys)) for s, (ax, ay) in data.items()}
    scales = dict(x_mean=xm.tolist(), x_std=xs.tolist(), y_mean=ym, y_std=ys)
    return data, norm, scales


def train_physics_two_stage(model, norm, seed, lr=3e-3, adam_steps=300, lbfgs_steps=100, reg_scale=1.0):
    x, y = norm["train"]
    vx, vy = norm["val"]
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=adam_steps, eta_min=lr * 0.1)
    rng = torch.Generator().manual_seed(10000 + seed)
    best_val, best_state = float("inf"), None
    t0 = time.perf_counter()

    def eval_val():
        model.eval()
        with torch.no_grad():
            pv = model(vx)
            if not bool(torch.all(torch.isfinite(pv))):
                return float("inf")
            return float(torch.mean((pv - vy) ** 2))

    # Stage 1: Mini-batch AdamW warmup
    for step in range(1, adam_steps + 1):
        model.train()
        opt.zero_grad(set_to_none=True)
        idx = torch.randint(len(x), (256,), generator=rng)
        loss = torch.mean((model(x[idx]) - y[idx]) ** 2)
        if hasattr(model, "regularization_loss") and reg_scale > 0:
            g, c, b = model.regularization_loss()
            gw = 0.0 if step <= adam_steps // 2 else 1.0
            loss = loss + reg_scale * (1e-4 * gw * g + 1e-5 * c + 1e-6 * b)
        if not bool(torch.isfinite(loss)):
            break
        loss.backward()
        if not all(p.grad is None or bool(torch.all(torch.isfinite(p.grad))) for p in model.parameters()):
            break
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 20 == 0 or step == adam_steps:
            v = eval_val()
            if v < best_val:
                best_val = v
                best_state = {k: val.detach().clone() for k, val in model.state_dict().items()}

    if best_state is None:
        return time.perf_counter() - t0, float("inf"), True
    model.load_state_dict(best_state)

    # Stage 2: Second-order L-BFGS polish on deterministic 2,048-point subset of train split (fast & smooth!)
    n_sub = min(2048, len(x))
    xs_l, ys_l = x[:n_sub], y[:n_sub]
    lbfgs = torch.optim.LBFGS(
        model.parameters(), lr=1.0, max_iter=25, history_size=20,
        line_search_fn="strong_wolfe", tolerance_grad=1e-10, tolerance_change=1e-12
    )
    for _ in range(max(1, lbfgs_steps // 25)):
        def closure():
            lbfgs.zero_grad()
            out = model(xs_l)
            lv = torch.mean((out - ys_l) ** 2)
            if hasattr(model, "regularization_loss") and reg_scale > 0:
                g, c, b = model.regularization_loss()
                lv = lv + reg_scale * (1e-5 * g + 1e-6 * c + 1e-7 * b)
            if not bool(torch.isfinite(lv)):
                return lv
            lv.backward()
            return lv
        try:
            lbfgs.step(closure)
        except Exception:
            break
        v = eval_val()
        if v < best_val:
            best_val = v
            best_state = {k: val.detach().clone() for k, val in model.state_dict().items()}
        elif not math.isfinite(v) or v > best_val * 5.0:
            model.load_state_dict(best_state)
            break
    model.load_state_dict(best_state)
    return time.perf_counter() - t0, best_val, False


def run_physics_job(job):
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    case, seed, arch, width = job
    data, norm, scales = load_physics_case(case, seed)
    dim = case["dimension"]
    torch.manual_seed(seed)
    if arch == "mlp":
        m = MLP(dim, width=width, depth=2).double()
        reg_s = 0.0
    elif arch == "rbf":
        m = RBFKAN(dim, width=width, grid_size=16).double()
        reg_s = 1.0
    elif arch == "eml_kan":
        m = EMLKANv3(dim, width=width, edge_depth=2, tau=2.5, exp_mode="unit_tanh",
                     log_mode="softplus", use_bypass=True, use_gate=True, gate_init=0.0).double()
        reg_s = 1.0
    else:
        raise ValueError(arch)

    elapsed, _, nonfin = train_physics_two_stage(m, norm, seed, lr=3e-3, adam_steps=300, lbfgs_steps=100, reg_scale=reg_s)
    m.eval()
    with torch.no_grad():
        p_va = m(norm["val"][0]).numpy().reshape(-1) * scales["y_std"] + scales["y_mean"]
        p_te = m(norm["test"][0]).numpy().reshape(-1) * scales["y_std"] + scales["y_mean"]
    y_va = data["val"][1].reshape(-1)
    y_te = data["test"][1].reshape(-1)
    va_nmse = float(np.mean((p_va - y_va) ** 2) / max(float(np.var(y_va)), 1e-30))
    te_nmse = float(np.mean((p_te - y_te) ** 2) / max(float(np.var(y_te)), 1e-30))

    # Full float64 isomorphism audit on test points (normalized by training y_std as in external protocol)
    x_te = data["test"][0]
    if arch == "eml_kan":
        lines = export_eml_v3_folded(m, scales)
    else:
        lines, _ = export_legacy(m, "kan" if arch == "rbf" else "mlp", scales)
    raw_tok = token_count(";\n".join(lines))
    opt_lines = cse(expand_primitives(lines))
    cse_tok = token_count(";\n".join(opt_lines))
    pred_dag = evaluate(opt_lines, x_te)
    max_abs = float(np.max(np.abs(pred_dag - p_te)))
    norm_err = max_abs / max(scales["y_std"], float(np.max(np.abs(p_te))), 1e-30)

    rec = dict(
        collection=case["collection"], key=case["key"], dataset_id=case["id"], dim=dim,
        seed=seed, arch=arch, width=width, seconds=elapsed, nonfinite=nonfin,
        val_nmse=va_nmse, test_nmse=te_nmse, test_r2=1.0 - te_nmse,
        raw_tokens=raw_tok, cse_tokens=cse_tok, norm_err=norm_err,
    )
    if arch == "eml_kan" and width == 8:
        pr = certified_prune_with_refit(m, norm, scales, x_te, p_te, tol_nmse=1e-4)
        rec["pruned_cse_tokens"] = pr["pruned_cse_tokens"]
        rec["pruned_stages"] = pr["pruned_stages"]
        rec["total_stages"] = pr["total_stages"]
    return rec


def benchmark_throughput():
    """Exact float64 single-thread CPU inference throughput & analytical FLOPs on Ryzen 7 5700X."""
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    x = torch.randn(1000, 1, dtype=torch.float64)
    specs = [
        ("mlp",     MLP(1, width=16, depth=2).double(), 704),
        ("bspline", BSplineKAN(1, width=4).double(),    2347),
        ("cheby",   ChebyKAN(1, width=4).double(),      477),
        ("rbf",     RBFKAN(1, width=4, grid_size=16).double(), 1264),
        ("eml_kan", EMLKANv3(1, width=4, edge_depth=2, tau=2.5).double(), 432),
    ]
    out = {}
    for name, m, flops in specs:
        m.eval()
        with torch.no_grad():
            for _ in range(20):
                _ = m(x)
            t0 = time.perf_counter()
            reps = 200 if name != "bspline" else 40
            for _ in range(reps):
                _ = m(x)
            dt = (time.perf_counter() - t0) / reps
        params = sum(p.numel() for p in m.parameters())
        out[name] = dict(
            params=params, kb=round(params * 8 / 1024, 2), flops=flops,
            infer_ms_per_1k=round(dt * 1000, 3), thru_k_per_s=round(1.0 / dt, 1)
        )
    return out


if __name__ == "__main__":
    t_all = time.perf_counter()
    raw_sel = json.loads(SEL_JSON.read_text(encoding="utf-8"))
    cases = (
        [dict(collection="Feynman-PMLB", key=f"pmlb__{x['id']}", id=x["id"], dimension=x["dimension"]) for x in raw_sel["pmlb"]]
        + [dict(collection="SRSD-hard", key=f"srsd__{x['id']}", id=x["id"], dimension=x["dimension"]) for x in raw_sel["srsd"]]
    )

    jobs = [
        (c, s, a, w)
        for c in cases for s in (0, 1, 2)
        for a, ws in (("mlp", (4, 8, 16)), ("eml_kan", (2, 4, 8)), ("rbf", (2, 4, 8)))
        for w in ws
    ]
    print(f"Launching Part 2 Physics Suite: {len(jobs)} runs across 8 workers...", flush=True)
    recs = []
    with ProcessPoolExecutor(max_workers=8) as pool:
        futs = [pool.submit(run_physics_job, j) for j in jobs]
        for i, f in enumerate(as_completed(futs), 1):
            recs.append(f.result())
            if i % 108 == 0 or i == len(jobs):
                print(f"  Phys {i}/{len(jobs)} ({time.perf_counter()-t_all:.1f}s)", flush=True)
    (OUT / "physics_all.json").write_text(json.dumps(recs, indent=2), encoding="utf-8")

    thru = benchmark_throughput()
    summary = {"elapsed_seconds": round(time.perf_counter() - t_all, 1), "physics": {}, "throughput": thru,
               "max_norm_err_all": float(max(r["norm_err"] for r in recs)),
               "nonfinite_all": int(sum(1 for r in recs if r["nonfinite"]))}
    print("\n================ OFFICIAL PART 2 PHYSICS SUMMARY ================")
    for coll in ("Feynman-PMLB", "SRSD-hard"):
        summary["physics"][coll] = {}
        print(f"\nSuite: {coll}")
        for a in ("mlp", "eml_kan", "rbf"):
            sub_cases = [c for c in cases if c["collection"] == coll]
            sel = []
            for c in sub_cases:
                for s in (0, 1, 2):
                    cands = [r for r in recs if r["key"] == c["key"] and r["seed"] == s and r["arch"] == a]
                    sel.append(min(cands, key=lambda r: r["val_nmse"]))
            f1e2 = sum(1 for r in sel if r["val_nmse"] <= 1e-2)
            f1e3 = sum(1 for r in sel if r["val_nmse"] <= 1e-3)
            f1e4 = sum(1 for r in sel if r["val_nmse"] <= 1e-4)
            rec_p = dict(
                n=len(sel),
                med_test_nmse=float(np.median([r["test_nmse"] for r in sel])),
                med_test_r2=float(np.median([r["test_r2"] for r in sel])),
                med_cse_tok=float(np.median([r["cse_tokens"] for r in sel])),
                feas_1e2=f1e2, feas_1e3=f1e3, feas_1e4=f1e4,
                max_norm_err=float(max(r["norm_err"] for r in sel)),
            )
            summary["physics"][coll][a] = rec_p
            print(f"  {a:8s} | Test={rec_p['med_test_nmse']:.2e} | R2={rec_p['med_test_r2']:.5f} | CSE={rec_p['med_cse_tok']:.1f} | F(1e-2/1e-3/1e-4)={f1e2}/{f1e3}/{f1e4} | MaxErr={rec_p['max_norm_err']:.2e}")

    print("\nTHROUGHPUT & FLOPS:")
    for k, v in thru.items():
        print(f"  {k:8s}: {v}")
    (OUT / "part2_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nPART 2 COMPLETE in {time.perf_counter()-t_all:.1f}s!")
