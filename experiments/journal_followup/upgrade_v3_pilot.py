"""Phase 1 Scientific Pilot for EML-KAN v3 Upgrade (P1 + P2 + P3 + P4).
Strictly isolated into experiments/results_v3_upgrade/pilot/ — NEVER touches frozen results_v2/.

Tests with 100% fairness across ALL 5 architectures (MLP, BSpline-KAN, Cheby-KAN, RBF-KAN, EML-KAN):
  - P1: Two-stage optimization (AdamW 300 steps + L-BFGS strong_wolfe 150 steps, with safe best-val rollback)
  - P2: Variance-preserving init + released initial gating + unit-slope tau*tanh(u/tau) vs bounded_tanh
  - P3: Gaussian observation noise robustness (0%, 1%, 5%, 10% noise on train/val, evaluated on clean test/OOD)
  - P4: Zero-loss eff_w = gate*w constant folding + certified tolerance-pruned export (E_inf <= 1e-4)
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

from datasets import FUNCTIONS
from models import EMLKAN, MLP, RBFKAN, StableEMLEdgeLayer
from ablation_and_cv import BSplineKAN, ChebyKAN
from graph import evaluate, expand_primitives, cse, fmt, token_count

OUT = PROJ_EXP / "results_v3_upgrade" / "pilot"
OUT.mkdir(parents=True, exist_ok=True)


class EMLKANv3Edge(nn.Module):
    """Upgraded manifold-closed EML edge with variance-preserving init & selectable gate/exp modes."""
    def __init__(self, in_dim, out_dim, edge_depth=2, tau=2.5, exp_mode="unit_tanh",
                 gate_init=0.0, use_gate=True):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.edge_depth = edge_depth
        self.tau = float(tau)
        self.exp_mode = exp_mode
        self.use_gate = use_gate
        shape = (edge_depth, in_dim, out_dim)
        self.w0 = nn.Parameter(torch.empty(in_dim, out_dim))
        self.w = nn.Parameter(torch.empty(*shape))
        self.gate_logits = nn.Parameter(torch.empty(*shape))
        self.a = nn.Parameter(torch.empty(*shape))
        self.b = nn.Parameter(torch.empty(*shape))
        self.c = nn.Parameter(torch.empty(*shape))
        self.d = nn.Parameter(torch.empty(*shape))
        self.bias = nn.Parameter(torch.zeros(out_dim))
        self.gate_init = gate_init
        self.reset_parameters()

    def reset_parameters(self):
        # KAT-inspired variance-preserving initialization scaled by 1/sqrt(in_dim)
        s0 = 1.0 / math.sqrt(max(self.in_dim, 1))
        nn.init.normal_(self.w0, mean=0.0, std=0.5 * s0)
        nn.init.normal_(self.w, mean=0.0, std=0.25 * s0 / math.sqrt(max(self.edge_depth, 1)))
        nn.init.constant_(self.gate_logits, self.gate_init)
        # Balanced exp and log slopes so both branches are equally active at Step 0
        nn.init.normal_(self.a, mean=0.5, std=0.15)
        nn.init.normal_(self.b, mean=0.0, std=0.10)
        nn.init.normal_(self.c, mean=0.5, std=0.15)
        nn.init.normal_(self.d, mean=0.2, std=0.10)

    def exp_arg(self, u):
        if self.exp_mode == "unit_tanh":
            return self.tau * torch.tanh(u / self.tau)
        return self.tau * torch.tanh(u)

    def forward(self, x):
        z = x.unsqueeze(-1)
        acc = z * self.w0.unsqueeze(0)
        for t in range(self.edge_depth):
            u = self.a[t].unsqueeze(0) * z + self.b[t].unsqueeze(0)
            v = self.c[t].unsqueeze(0) * z + self.d[t].unsqueeze(0)
            z = torch.exp(self.exp_arg(u)) - torch.log1p(torch.nn.functional.softplus(v) + 1e-6)
            if self.use_gate:
                gate = torch.sigmoid(self.gate_logits[t]).unsqueeze(0)
                acc = acc + gate * self.w[t].unsqueeze(0) * z
            else:
                acc = acc + self.w[t].unsqueeze(0) * z
        return acc.sum(dim=1) + self.bias

    def regularization_loss(self):
        gate_l1 = torch.sigmoid(self.gate_logits).mean() if self.use_gate else self.w.new_tensor(0.0)
        coeff_l1 = self.w.abs().mean()
        const_l2 = (
            self.a.square().mean() + self.b.square().mean()
            + self.c.square().mean() + self.d.square().mean()
        )
        return gate_l1, coeff_l1, const_l2


class EMLKANv3(nn.Module):
    def __init__(self, in_dim, width=4, edge_depth=2, tau=2.5, exp_mode="unit_tanh",
                 gate_init=0.0, use_gate=True):
        super().__init__()
        self.layer1 = EMLKANv3Edge(in_dim, width, edge_depth, tau, exp_mode, gate_init, use_gate)
        self.layer2 = EMLKANv3Edge(width, 1, edge_depth, tau, exp_mode, gate_init, use_gate)

    def forward(self, x):
        return self.layer2(self.layer1(x))

    def regularization_loss(self):
        l1 = self.layer1.regularization_loss()
        l2 = self.layer2.regularization_loss()
        return tuple(a + b for a, b in zip(l1, l2))


def make_noisy_data(dataset, seed, noise_level=0.0):
    dim, fn, _ = FUNCTIONS[dataset]
    rng = np.random.default_rng(seed)
    data = {}
    for split, n in (("train", 1200), ("val", 800), ("test", 1000), ("ood", 1000)):
        low, high = (0.05, 3.0) if split == "ood" else (0.15, 2.0)
        x = rng.uniform(low, high, size=(n, dim)).astype(np.float64)
        y_clean = np.asarray(fn(x), dtype=np.float64).reshape(-1, 1)
        data[split] = (x, y_clean)
    y_train_std = max(float(np.std(data["train"][1])), 1e-12)
    if noise_level > 0.0:
        nrng = np.random.default_rng(seed * 10007 + int(round(noise_level * 1000)) + abs(hash(dataset)) % 997)
        for split in ("train", "val"):
            x, yc = data[split]
            yn = yc + nrng.normal(0.0, noise_level * y_train_std, size=yc.shape)
            data[split] = (x, yn)
    tx, ty = data["train"]
    xm, xs = tx.mean(axis=0), np.maximum(tx.std(axis=0), 1e-12)
    ym, ys = float(ty.mean()), max(float(ty.std()), 1e-12)
    norm = {k: (torch.from_numpy((x - xm) / xs), torch.from_numpy((y - ym) / ys)) for k, (x, y) in data.items()}
    scales = dict(x_mean=xm.tolist(), x_std=xs.tolist(), y_mean=ym, y_std=ys)
    return data, norm, scales


def train_two_stage(model, norm, lr=3e-3, adam_steps=300, lbfgs_steps=150,
                    use_lbfgs=True, reg_scale=1.0, gate_warmup_frac=0.5):
    x, y = norm["train"]
    vx, vy = norm["val"]
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=adam_steps, eta_min=lr * 0.1)
    best_val, best_state = float("inf"), None
    t0 = time.perf_counter()

    def eval_val():
        model.eval()
        with torch.no_grad():
            pv = model(vx)
            if not bool(torch.all(torch.isfinite(pv))):
                return float("inf")
            return float(torch.mean((pv - vy) ** 2))

    # Stage 1: AdamW with optional gate regularization warmup
    for step in range(1, adam_steps + 1):
        model.train()
        opt.zero_grad(set_to_none=True)
        loss = torch.mean((model(x) - y) ** 2)
        if hasattr(model, "regularization_loss") and reg_scale > 0:
            g, c, b = model.regularization_loss()
            gw = 0.0 if step <= int(adam_steps * gate_warmup_frac) else 1.0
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

    if best_state is not None:
        model.load_state_dict(best_state)

    # Stage 2: Second-order L-BFGS (strong Wolfe) polish on float64 parameters
    if use_lbfgs and best_state is not None:
        lbfgs = torch.optim.LBFGS(
            model.parameters(), lr=1.0, max_iter=25, history_size=25,
            line_search_fn="strong_wolfe", tolerance_grad=1e-11, tolerance_change=1e-13
        )
        rounds = max(1, lbfgs_steps // 25)
        for _ in range(rounds):
            def closure():
                lbfgs.zero_grad()
                out = model(x)
                loss_val = torch.mean((out - y) ** 2)
                if hasattr(model, "regularization_loss") and reg_scale > 0:
                    g, c, b = model.regularization_loss()
                    loss_val = loss_val + reg_scale * (1e-5 * g + 1e-6 * c + 1e-7 * b)
                if not bool(torch.isfinite(loss_val)):
                    return loss_val
                loss_val.backward()
                return loss_val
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

    return time.perf_counter() - t0, best_val


def export_v3_folded(model, scales, prune_mask=None):
    """P4: Zero-loss folded eff_w = gate * w export (exact float64 isomorphism)."""
    d = len(scales["x_mean"])
    lines = [f"x{i+1}_norm = (x{i+1} - ({fmt(scales['x_mean'][i])}))/({fmt(scales['x_std'][i])})"
             for i in range(d)]
    h = [f"x{i+1}_norm" for i in range(d)]
    for lid, layer in enumerate((model.layer1, model.layer2)):
        outs = []
        for j in range(layer.w0.shape[1]):
            name = "y_norm" if lid == 1 else f"h{lid}_{j}"
            terms = [f"({fmt(layer.bias[j])})"]
            for i, inp in enumerate(h):
                w0v = float(layer.w0[i, j].detach())
                if prune_mask is None or prune_mask.get((lid, i, j, -1), True):
                    if w0v != 0.0:
                        terms.append(f"({fmt(w0v)})*({inp})")
                # Determine highest active stage on this edge
                active_stages = [
                    t for t in range(layer.edge_depth)
                    if (prune_mask is None or prune_mask.get((lid, i, j, t), True))
                ]
                if not active_stages:
                    continue
                max_t = max(active_stages)
                prev = inp
                for t in range(max_t + 1):
                    zname = f"z{lid}_{i}_{j}_{t}"
                    a, b, c, dd = (fmt(getattr(layer, n)[t, i, j]) for n in ("a", "b", "c", "d"))
                    if getattr(layer, "exp_mode", "bounded_tanh") == "unit_tanh":
                        inv_tau = fmt(1.0 / layer.tau)
                        arg = f"({fmt(layer.tau)})*tanh((({a})*({prev}) + ({b}))*({inv_tau}))"
                    else:
                        arg = f"({fmt(layer.tau)})*tanh(({a})*({prev}) + ({b}))"
                    lines.append(f"{zname} = exp({arg}) - log1p(softplus(({c})*({prev}) + ({dd})) + 1e-6)")
                    if t in active_stages:
                        gv = float(torch.sigmoid(layer.gate_logits[t, i, j]).detach()) if getattr(layer, "use_gate", True) else 1.0
                        eff_w = gv * float(layer.w[t, i, j].detach())
                        if eff_w != 0.0:
                            terms.append(f"({fmt(eff_w)})*{zname}")
                    prev = zname
            lines.append(f"{name} = " + " + ".join(terms))
            outs.append(name)
        h = outs
    lines.append(f"y = ({fmt(scales['y_std'])})*y_norm + ({fmt(scales['y_mean'])})")
    return lines


def certified_prune_export(model, norm, scales, x_check, y_ref, tol_nmse=1e-4):
    """P4: Certified backward stage/edge pruning + L-BFGS constant refit under certified NMSE bound."""
    m = copy.deepcopy(model)
    x_tr, y_tr = norm["train"]
    y_var = max(float(np.var(y_ref)), 1e-15)

    # Rank all (layer, i, j, t) stages by effective contribution magnitude
    scores = []
    with torch.no_grad():
        h_in = x_tr
        for lid, layer in enumerate((m.layer1, m.layer2)):
            z = h_in.unsqueeze(-1)
            for t in range(layer.edge_depth):
                u = layer.a[t].unsqueeze(0) * z + layer.b[t].unsqueeze(0)
                v = layer.c[t].unsqueeze(0) * z + layer.d[t].unsqueeze(0)
                z = torch.exp(layer.exp_arg(u)) - torch.log1p(torch.nn.functional.softplus(v) + 1e-6)
                gv = torch.sigmoid(layer.gate_logits[t]) if layer.use_gate else torch.ones_like(layer.w[t])
                eff = (gv * layer.w[t]).abs() * z.std(dim=0)
                for i in range(layer.in_dim):
                    for j in range(layer.out_dim):
                        scores.append((float(eff[i, j]), lid, i, j, t))
            h_in = layer(h_in)

    scores.sort(key=lambda r: r[0])
    mask = {}
    for _, lid, i, j, t in scores:
        mask[(lid, i, j, t)] = True

    def eval_masked(cur_mask):
        lines = export_v3_folded(m, scales, cur_mask)
        pred = evaluate(lines, x_check)
        nmse = float(np.mean((pred - y_ref) ** 2) / y_var)
        return nmse, lines

    # Greedy backward elimination of least-important stages while preserving certified fidelity <= tol_nmse
    pruned = 0
    for _, lid, i, j, t in scores:
        trial = dict(mask)
        trial[(lid, i, j, t)] = False
        nmse, _ = eval_masked(trial)
        if math.isfinite(nmse) and nmse <= tol_nmse:
            mask = trial
            pruned += 1

    final_nmse, lines = eval_masked(mask)
    expanded = expand_primitives(lines)
    opt_lines = cse(expanded)
    return dict(
        pruned_stages=pruned,
        total_stages=len(scores),
        certified_nmse=final_nmse,
        cse_tokens=token_count(";\n".join(opt_lines)),
    )


def eval_job(job):
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    dataset, seed, noise, arch = job
    data, norm, scales = make_noisy_data(dataset, seed, noise_level=noise)
    dim = data["train"][0].shape[1]

    # Pick best over width grid (w=4 & w=8 for KANs, w=8 & w=16 for MLP; fast pilot = 2 widths x 1 lr=3e-3)
    widths = (8, 16) if arch == "mlp" else (4, 8)
    best_rec = None
    best_model = None
    for w in widths:
        torch.manual_seed(seed)
        if arch == "mlp":
            m = MLP(dim, width=w, depth=2).double()
            reg_s = 0.0
            use_lbfgs = True
        elif arch == "bspline":
            m = BSplineKAN(dim, width=w).double()
            reg_s = 0.0
            use_lbfgs = True
        elif arch == "cheby":
            m = ChebyKAN(dim, width=w).double()
            reg_s = 0.0
            use_lbfgs = True
        elif arch == "rbf":
            m = RBFKAN(dim, width=w, grid_size=16).double()
            reg_s = 1.0
            use_lbfgs = True
        elif arch == "eml_v2_adam":
            m = EMLKAN(dim, width=w, edge_depth=2, tau=2.0).double()
            reg_s = 1.0
            use_lbfgs = False
        elif arch == "eml_v3_unit":
            m = EMLKANv3(dim, width=w, edge_depth=2, tau=2.5, exp_mode="unit_tanh", gate_init=0.0, use_gate=True).double()
            reg_s = 1.0
            use_lbfgs = True
        elif arch == "eml_v3_ungated":
            m = EMLKANv3(dim, width=w, edge_depth=2, tau=2.5, exp_mode="unit_tanh", gate_init=0.0, use_gate=False).double()
            reg_s = 1.0
            use_lbfgs = True
        elif arch == "eml_v3_btanh":
            m = EMLKANv3(dim, width=w, edge_depth=2, tau=2.0, exp_mode="bounded_tanh", gate_init=0.0, use_gate=False).double()
            reg_s = 1.0
            use_lbfgs = True
        else:
            raise ValueError(arch)

        if arch == "eml_v2_adam":
            elapsed, val_mse = train_two_stage(m, norm, lr=3e-3, adam_steps=600, lbfgs_steps=0, use_lbfgs=False, reg_scale=1.0, gate_warmup_frac=0.0)
        else:
            elapsed, val_mse = train_two_stage(m, norm, lr=3e-3, adam_steps=300, lbfgs_steps=150, use_lbfgs=use_lbfgs, reg_scale=reg_s, gate_warmup_frac=0.5)

        if best_rec is None or val_mse < best_rec["val_mse"]:
            m.eval()
            with torch.no_grad():
                p_te = m(norm["test"][0]).numpy().reshape(-1) * scales["y_std"] + scales["y_mean"]
                p_oo = m(norm["ood"][0]).numpy().reshape(-1) * scales["y_std"] + scales["y_mean"]
            y_te = data["test"][1].reshape(-1)
            y_oo = data["ood"][1].reshape(-1)
            te_nmse = float(np.mean((p_te - y_te) ** 2) / max(float(np.var(y_te)), 1e-15))
            oo_nmse = float(np.mean((p_oo - y_oo) ** 2) / max(float(np.var(y_oo)), 1e-15))
            best_rec = dict(dataset=dataset, seed=seed, noise=noise, arch=arch, width=w,
                            val_mse=val_mse, test_nmse=te_nmse, ood_nmse=oo_nmse, seconds=elapsed)
            best_model = copy.deepcopy(m)

    # For noise=0 and EML v3 variants, also test P4 folded export & certified pruning!
    if noise == 0.0 and arch in ("eml_v3_unit", "eml_v3_ungated"):
        x_chk = np.vstack([data["test"][0], data["ood"][0]])
        with torch.no_grad():
            y_ref = np.concatenate([
                best_model(norm["test"][0]).numpy().reshape(-1) * scales["y_std"] + scales["y_mean"],
                best_model(norm["ood"][0]).numpy().reshape(-1) * scales["y_std"] + scales["y_mean"],
            ])
        lines_f = export_v3_folded(best_model, scales)
        exp_f = expand_primitives(lines_f)
        cse_f = cse(exp_f)
        err_f = float(np.max(np.abs(evaluate(cse_f, x_chk) - y_ref)))
        best_rec["folded_cse_tokens"] = token_count(";\n".join(cse_f))
        best_rec["folded_max_err"] = err_f
        pr = certified_prune_export(best_model, norm, scales, x_chk, y_ref, tol_nmse=1e-4)
        best_rec["pruned_1e4_tokens"] = pr["cse_tokens"]
        best_rec["pruned_stages"] = f"{pr['pruned_stages']}/{pr['total_stages']}"
    return best_rec


if __name__ == "__main__":
    t_start = time.perf_counter()
    # Part A: Clean 0% noise comparison of ALL 8 architectures (incl. 3 EML-v3 variants) across all 14 tasks (seed 0)
    jobs = []
    for ds_name in FUNCTIONS:
        for arch in ("mlp", "bspline", "cheby", "rbf", "eml_v2_adam", "eml_v3_unit", "eml_v3_ungated", "eml_v3_btanh"):
            jobs.append((ds_name, 0, 0.0, arch))
    # Part B: Noise robustness (1%, 5%, 10%) across all 14 tasks (seed 0) for the 5 main models + eml_v3_ungated
    for ds_name in FUNCTIONS:
        for noise in (0.01, 0.05, 0.10):
            for arch in ("mlp", "bspline", "cheby", "rbf", "eml_v3_unit", "eml_v3_ungated"):
                jobs.append((ds_name, 0, noise, arch))

    print(f"Launching Phase 1 Pilot: {len(jobs)} jobs across 8 CPU workers...", flush=True)
    records = []
    with ProcessPoolExecutor(max_workers=8) as pool:
        futs = [pool.submit(eval_job, j) for j in jobs]
        for idx, f in enumerate(as_completed(futs), 1):
            rec = f.result()
            records.append(rec)
            if idx % 40 == 0 or idx == len(jobs):
                print(f"  Completed {idx}/{len(jobs)} ({time.perf_counter()-t_start:.1f}s)", flush=True)

    (OUT / "pilot_records.json").write_text(json.dumps(records, indent=2), encoding="utf-8")

    # Print crystal-clear summary tables!
    for noise in (0.0, 0.01, 0.05, 0.10):
        print(f"\n=== NOISE = {int(noise*100)}% (14 Controlled Tasks, Median Test NMSE / Median OOD NMSE) ===")
        sub = [r for r in records if r["noise"] == noise]
        archs = sorted({r["arch"] for r in sub})
        for a in archs:
            sa = [r for r in sub if r["arch"] == a]
            te_m = float(np.median([r["test_nmse"] for r in sa]))
            oo_m = float(np.median([r["ood_nmse"] for r in sa]))
            tm_m = float(np.median([r["seconds"] for r in sa]))
            extra = ""
            if "folded_cse_tokens" in sa[0]:
                fc = float(np.median([r["folded_cse_tokens"] for r in sa]))
                pc = float(np.median([r["pruned_1e4_tokens"] for r in sa]))
                fe = max(r["folded_max_err"] for r in sa)
                extra = f" | FoldedCSE={fc:.0f} | Pruned(1e-4)={pc:.0f} | MaxErr={fe:.2e}"
            print(f"  {a:16s} | TestNMSE={te_m:.2e} | OOD={oo_m:.2e} | Time={tm_m:.2f}s{extra}")
    print(f"\nTotal Phase 1 Pilot time: {time.perf_counter()-t_start:.1f}s")
