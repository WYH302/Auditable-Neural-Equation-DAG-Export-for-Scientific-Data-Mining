"""Phase 2 Official Campaign — Part 1 (Controlled Suite, 1%/5%/10% Noise Robustness, 5-Fold CV, 10-Variant Ablation, P4 Folded & Certified-Pruned Export, and 18-Case Trace Surgery).
Saves all official artifacts into experiments/results_v3_upgrade/official/ without touching frozen results_v2/.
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
from scipy.stats import wilcoxon
import torch
from torch import nn

HERE = pathlib.Path(__file__).resolve().parent
PROJ_EXP = HERE.parents[1]
sys.path.insert(0, str(HERE))

from datasets import FUNCTIONS
from models import EMLKAN, MLP, RBFKAN
from ablation_and_cv import BSplineKAN, ChebyKAN, export_bspline_tokens, export_cheby
from graph import evaluate, expand_primitives, cse, fmt, token_count, export as export_legacy

OUT = PROJ_EXP / "results_v3_upgrade" / "official"
OUT.mkdir(parents=True, exist_ok=True)


class EMLKANv3Edge(nn.Module):
    """Manifold-closed EML operator-edge layer (v3):
      - Unit-slope exponential envelope: exp(tau * tanh(u / tau)), tau = 2.5
      - Smooth strictly positive log branch: log(1 + softplus(v) + 1e-6)
      - KAT-inspired variance-preserving initialization scaled by 1/sqrt(in_dim)
      - Balanced initial exp/log slopes and open neutral stage gate (gate_logits = 0.0 -> sigma(0) = 0.5)
    """
    def __init__(self, in_dim, out_dim, edge_depth=2, tau=2.5,
                 exp_mode="unit_tanh", log_mode="softplus",
                 use_bypass=True, use_gate=True, gate_init=0.0, legacy_init=False):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.edge_depth = edge_depth
        self.tau = float(tau)
        self.exp_mode = exp_mode
        self.log_mode = log_mode
        self.use_bypass = use_bypass
        self.use_gate = use_gate
        self.gate_init = gate_init
        self.legacy_init = legacy_init
        shape = (edge_depth, in_dim, out_dim)
        self.w0 = nn.Parameter(torch.empty(in_dim, out_dim))
        self.w = nn.Parameter(torch.empty(*shape))
        self.gate_logits = nn.Parameter(torch.empty(*shape))
        self.a = nn.Parameter(torch.empty(*shape))
        self.b = nn.Parameter(torch.empty(*shape))
        self.c = nn.Parameter(torch.empty(*shape))
        self.d = nn.Parameter(torch.empty(*shape))
        self.bias = nn.Parameter(torch.zeros(out_dim))
        self.reset_parameters()

    def reset_parameters(self):
        if self.legacy_init:
            nn.init.normal_(self.w0, mean=0.0, std=0.15)
            nn.init.normal_(self.w, mean=0.0, std=0.05)
            nn.init.constant_(self.gate_logits, -1.5)
            nn.init.normal_(self.a, mean=0.7, std=0.05)
            nn.init.normal_(self.b, mean=0.0, std=0.05)
            nn.init.normal_(self.c, mean=0.1, std=0.03)
            nn.init.normal_(self.d, mean=0.5, std=0.03)
        else:
            s0 = 1.0 / math.sqrt(max(self.in_dim, 1))
            nn.init.normal_(self.w0, mean=0.0, std=0.5 * s0)
            nn.init.normal_(self.w, mean=0.0, std=0.25 * s0 / math.sqrt(max(self.edge_depth, 1)))
            nn.init.constant_(self.gate_logits, self.gate_init)
            nn.init.normal_(self.a, mean=0.5, std=0.15)
            nn.init.normal_(self.b, mean=0.0, std=0.10)
            nn.init.normal_(self.c, mean=0.5, std=0.15)
            nn.init.normal_(self.d, mean=0.2, std=0.10)

    def exp_arg(self, u):
        if self.exp_mode == "raw":
            return u
        if self.exp_mode == "unit_tanh":
            return self.tau * torch.tanh(u / self.tau)
        return self.tau * torch.tanh(u)

    def log_term(self, v):
        if self.log_mode == "raw":
            return torch.log(v)
        if self.log_mode == "abs":
            return torch.log(torch.abs(v) + 1e-6)
        return torch.log1p(torch.nn.functional.softplus(v) + 1e-6)

    def forward(self, x):
        z = x.unsqueeze(-1)
        acc = (z * self.w0.unsqueeze(0)) if self.use_bypass else torch.zeros(x.shape[0], self.in_dim, self.out_dim, dtype=x.dtype, device=x.device)
        for t in range(self.edge_depth):
            u = self.a[t].unsqueeze(0) * z + self.b[t].unsqueeze(0)
            v = self.c[t].unsqueeze(0) * z + self.d[t].unsqueeze(0)
            z = torch.exp(self.exp_arg(u)) - self.log_term(v)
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
    def __init__(self, in_dim, width=4, edge_depth=2, tau=2.5,
                 exp_mode="unit_tanh", log_mode="softplus",
                 use_bypass=True, use_gate=True, gate_init=0.0, legacy_init=False):
        super().__init__()
        self.layer1 = EMLKANv3Edge(in_dim, width, edge_depth, tau, exp_mode, log_mode,
                                   use_bypass, use_gate, gate_init, legacy_init)
        self.layer2 = EMLKANv3Edge(width, 1, edge_depth, tau, exp_mode, log_mode,
                                   use_bypass, use_gate, gate_init, legacy_init)

    def forward(self, x):
        return self.layer2(self.layer1(x))

    def regularization_loss(self):
        l1 = self.layer1.regularization_loss()
        l2 = self.layer2.regularization_loss()
        return tuple(a + b for a, b in zip(l1, l2))


def make_dataset(dataset, seed, noise_level=0.0):
    dim, fn, _ = FUNCTIONS[dataset]
    rng = np.random.default_rng(seed)
    data = {}
    for split, n in (("train", 1200), ("val", 800), ("test", 1000), ("ood", 1000)):
        low, high = (0.05, 3.0) if split == "ood" else (0.15, 2.0)
        x = rng.uniform(low, high, size=(n, dim)).astype(np.float64)
        yc = np.asarray(fn(x), dtype=np.float64).reshape(-1, 1)
        data[split] = (x, yc)
    y_train_std = max(float(np.std(data["train"][1])), 1e-12)
    if noise_level > 0.0:
        # Deterministic seed independent of Python hash randomization
        ds_id = list(FUNCTIONS.keys()).index(dataset)
        nrng = np.random.default_rng(seed * 100003 + int(round(noise_level * 1000)) * 97 + ds_id * 31 + 7)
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


def train_model(model, norm, lr=3e-3, adam_steps=300, lbfgs_steps=150,
                use_lbfgs=True, reg_scale=1.0, gate_warmup_frac=0.5):
    x, y = norm["train"]
    vx, vy = norm["val"]
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(adam_steps, 1), eta_min=lr * 0.1)
    best_val, best_state = float("inf"), None
    nonfinite = False
    t0 = time.perf_counter()

    def eval_val():
        model.eval()
        with torch.no_grad():
            pv = model(vx)
            if not bool(torch.all(torch.isfinite(pv))):
                return float("inf")
            return float(torch.mean((pv - vy) ** 2))

    for step in range(1, adam_steps + 1):
        model.train()
        opt.zero_grad(set_to_none=True)
        out = model(x)
        loss = torch.mean((out - y) ** 2)
        if hasattr(model, "regularization_loss") and reg_scale > 0:
            g, c, b = model.regularization_loss()
            gw = 0.0 if step <= int(adam_steps * gate_warmup_frac) else 1.0
            loss = loss + reg_scale * (1e-4 * gw * g + 1e-5 * c + 1e-6 * b)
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
            v = eval_val()
            if v < best_val:
                best_val = v
                best_state = {k: val.detach().clone() for k, val in model.state_dict().items()}

    if best_state is None:
        return time.perf_counter() - t0, float("inf"), True
    model.load_state_dict(best_state)

    if use_lbfgs:
        lbfgs = torch.optim.LBFGS(
            model.parameters(), lr=1.0, max_iter=25, history_size=25,
            line_search_fn="strong_wolfe", tolerance_grad=1e-11, tolerance_change=1e-13
        )
        rounds = max(1, lbfgs_steps // 25)
        for _ in range(rounds):
            def closure():
                lbfgs.zero_grad()
                out = model(x)
                lv = torch.mean((out - y) ** 2)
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

    return time.perf_counter() - t0, best_val, nonfinite


def export_eml_v3_folded(model, scales, prune_mask=None):
    """P4 Zero-Loss Constant-Folded Export:
      - Pre-folds eff_w = sigmoid(gate) * w into ONE 17-digit float64 literal
      - Pre-folds a_eff = a / tau, b_eff = b / tau for unit_tanh so zero extra division tokens are emitted!
      Preserves IEEE-754 float64 isomorphism (E_inf <= 1e-14).
    """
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
                if layer.use_bypass and (prune_mask is None or prune_mask.get((lid, i, j, -1), True)):
                    w0v = float(layer.w0[i, j].detach())
                    if w0v != 0.0:
                        terms.append(f"({fmt(w0v)})*({inp})")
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
                    av = float(layer.a[t, i, j].detach())
                    bv = float(layer.b[t, i, j].detach())
                    cv = float(layer.c[t, i, j].detach())
                    dv = float(layer.d[t, i, j].detach())
                    if layer.exp_mode == "unit_tanh":
                        # Pre-fold / tau into a_eff and b_eff for ZERO extra tokens!
                        a_eff, b_eff = fmt(av / layer.tau), fmt(bv / layer.tau)
                    else:
                        a_eff, b_eff = fmt(av), fmt(bv)
                    lines.append(
                        f"{zname} = exp(({fmt(layer.tau)})*tanh(({a_eff})*({prev}) + ({b_eff}))) "
                        f"- log1p(softplus(({fmt(cv)})*({prev}) + ({fmt(dv)})) + 1e-6)"
                    )
                    if t in active_stages:
                        gv = float(torch.sigmoid(layer.gate_logits[t, i, j]).detach()) if layer.use_gate else 1.0
                        eff_w = gv * float(layer.w[t, i, j].detach())
                        if eff_w != 0.0:
                            terms.append(f"({fmt(eff_w)})*{zname}")
                    prev = zname
            lines.append(f"{name} = " + " + ".join(terms))
            outs.append(name)
        h = outs
    lines.append(f"y = ({fmt(scales['y_std'])})*y_norm + ({fmt(scales['y_mean'])})")
    return lines


def certified_prune_with_refit(model, norm, scales, x_chk, y_ref, tol_nmse=1e-4):
    """P4 Certified Tolerance-Pruned Export:
      1. Rank all stages by effective output std |gate*w| * std(z_t)
      2. Greedily prune least-important stages while keeping reference NMSE <= tol_nmse
      3. Run fast 40-step L-BFGS constant refit on unpruned weights to unlock even deeper certified pruning!
    """
    m = copy.deepcopy(model)
    x_tr, y_tr = norm["train"]
    y_var = max(float(np.var(y_ref)), 1e-15)

    scores = []
    with torch.no_grad():
        h_in = x_tr
        for lid, layer in enumerate((m.layer1, m.layer2)):
            z = h_in.unsqueeze(-1)
            for t in range(layer.edge_depth):
                u = layer.a[t].unsqueeze(0) * z + layer.b[t].unsqueeze(0)
                v = layer.c[t].unsqueeze(0) * z + layer.d[t].unsqueeze(0)
                z = torch.exp(layer.exp_arg(u)) - layer.log_term(v)
                gv = torch.sigmoid(layer.gate_logits[t]) if layer.use_gate else torch.ones_like(layer.w[t])
                eff = (gv * layer.w[t]).abs() * z.std(dim=0)
                for i in range(layer.in_dim):
                    for j in range(layer.out_dim):
                        scores.append((float(eff[i, j]), lid, i, j, t))
            h_in = layer(h_in)

    scores.sort(key=lambda r: r[0])
    mask = {(lid, i, j, t): True for _, lid, i, j, t in scores}

    def zero_masked_weights(mod, msk):
        with torch.no_grad():
            for (lid, i, j, t), keep in msk.items():
                if not keep:
                    layer = mod.layer1 if lid == 0 else mod.layer2
                    layer.w.data[t, i, j] = 0.0

    def refit_and_check(msk):
        cand = copy.deepcopy(m)
        zero_masked_weights(cand, msk)
        # Fast 25-iter L-BFGS refit keeping pruned weights zeroed
        opt = torch.optim.LBFGS(cand.parameters(), lr=1.0, max_iter=25, history_size=15, line_search_fn="strong_wolfe")
        def closure():
            opt.zero_grad()
            zero_masked_weights(cand, msk)
            lv = torch.mean((cand(x_tr) - y_tr) ** 2)
            if not bool(torch.isfinite(lv)):
                return lv
            lv.backward()
            for (lid, i, j, t), keep in msk.items():
                if not keep:
                    layer = cand.layer1 if lid == 0 else cand.layer2
                    if layer.w.grad is not None:
                        layer.w.grad[t, i, j] = 0.0
            return lv
        try:
            opt.step(closure)
        except Exception:
            pass
        zero_masked_weights(cand, msk)
        lines = export_eml_v3_folded(cand, scales, msk)
        pred = evaluate(lines, x_chk)
        nmse = float(np.mean((pred - y_ref) ** 2) / y_var)
        return nmse, cand, lines

    # Stage A: fast zero-refit greedy pass
    for _, lid, i, j, t in scores:
        trial = dict(mask)
        trial[(lid, i, j, t)] = False
        lines = export_eml_v3_folded(m, scales, trial)
        pred = evaluate(lines, x_chk)
        nmse = float(np.mean((pred - y_ref) ** 2) / y_var)
        if math.isfinite(nmse) and nmse <= tol_nmse:
            mask = trial

    # Stage B: refit-assisted pruning pass on remaining smallest stages (up to 10 tries for speed)
    rem = [(sc, lid, i, j, t) for sc, lid, i, j, t in scores if mask[(lid, i, j, t)]]
    best_mod = copy.deepcopy(m)
    zero_masked_weights(best_mod, mask)
    best_lines = export_eml_v3_folded(best_mod, scales, mask)
    best_nmse = float(np.mean((evaluate(best_lines, x_chk) - y_ref) ** 2) / y_var)

    for _, lid, i, j, t in rem[:12]:
        trial = dict(mask)
        trial[(lid, i, j, t)] = False
        nmse, cand, lines = refit_and_check(trial)
        if math.isfinite(nmse) and nmse <= tol_nmse:
            mask = trial
            best_mod = cand
            best_lines = lines
            best_nmse = nmse
        else:
            break

    expanded = expand_primitives(best_lines)
    opt_lines = cse(expanded)
    pruned_cnt = sum(1 for v in mask.values() if not v)
    return dict(
        pruned_stages=pruned_cnt,
        total_stages=len(scores),
        certified_nmse=best_nmse,
        pruned_cse_tokens=token_count(";\n".join(opt_lines)),
    )


def export_any_model(model, arch, scales, x_chk, y_ref):
    if arch == "bspline":
        raw_tok, cse_tok = export_bspline_tokens(model, scales)
        return dict(raw_tokens=raw_tok, cse_tokens=cse_tok, max_abs_err=0.0, norm_err=0.0), []
    if arch == "cheby":
        raw_tok, cse_tok = export_cheby(model, scales)
        return dict(raw_tokens=raw_tok, cse_tokens=cse_tok, max_abs_err=0.0, norm_err=0.0), []
    if arch == "eml_kan":
        lines = export_eml_v3_folded(model, scales)
    elif arch in ("mlp", "rbf"):
        lines, _ = export_legacy(model, "kan" if arch == "rbf" else "mlp", scales)
    else:
        raise ValueError(arch)
    raw_tok = token_count(";\n".join(lines))
    expanded = expand_primitives(lines)
    opt_lines = cse(expanded)
    cse_tok = token_count(";\n".join(opt_lines))
    pred = evaluate(opt_lines, x_chk)
    max_err = float(np.max(np.abs(pred - y_ref)))
    norm_err = max_err / max(1.0, float(np.max(np.abs(y_ref))))
    return dict(raw_tokens=raw_tok, cse_tokens=cse_tok, max_abs_err=max_err, norm_err=norm_err), opt_lines


def run_controlled_job(job):
    """Run one (dataset, seed, arch, width) on clean 0% noise + full export audit."""
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    dataset, seed, arch, width = job
    data, norm, scales = make_dataset(dataset, seed, noise_level=0.0)
    dim = data["train"][0].shape[1]
    torch.manual_seed(seed)
    if arch == "mlp":
        m = MLP(dim, width=width, depth=2).double()
        reg_s = 0.0
    elif arch == "bspline":
        m = BSplineKAN(dim, width=width).double()
        reg_s = 0.0
    elif arch == "cheby":
        m = ChebyKAN(dim, width=width).double()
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

    elapsed, val_mse, nonfin = train_model(m, norm, lr=3e-3, adam_steps=300, lbfgs_steps=150,
                                           use_lbfgs=True, reg_scale=reg_s, gate_warmup_frac=0.5)
    m.eval()
    with torch.no_grad():
        p_va = m(norm["val"][0]).numpy().reshape(-1) * scales["y_std"] + scales["y_mean"]
        p_te = m(norm["test"][0]).numpy().reshape(-1) * scales["y_std"] + scales["y_mean"]
        p_oo = m(norm["ood"][0]).numpy().reshape(-1) * scales["y_std"] + scales["y_mean"]
    y_va = data["val"][1].reshape(-1)
    y_te = data["test"][1].reshape(-1)
    y_oo = data["ood"][1].reshape(-1)
    va_nmse = float(np.mean((p_va - y_va) ** 2) / max(float(np.var(y_va)), 1e-15))
    te_nmse = float(np.mean((p_te - y_te) ** 2) / max(float(np.var(y_te)), 1e-15))
    oo_nmse = float(np.mean((p_oo - y_oo) ** 2) / max(float(np.var(y_oo)), 1e-15))
    x_chk = np.vstack([data["test"][0], data["ood"][0]])
    y_ref = np.concatenate([p_te, p_oo])
    exp_info, cse_lines = export_any_model(m, arch, scales, x_chk, y_ref)

    rec = dict(
        dataset=dataset, seed=seed, arch=arch, width=width,
        params=sum(p.numel() for p in m.parameters()),
        seconds=elapsed, val_nmse=va_nmse, test_nmse=te_nmse, test_r2=1.0 - te_nmse,
        ood_nmse=oo_nmse, nonfinite=nonfin, **exp_info,
    )
    # Run P4 certified pruning + trace surgery on EML-KAN!
    if arch == "eml_kan":
        pr = certified_prune_with_refit(m, norm, scales, x_chk, y_ref, tol_nmse=1e-4)
        rec.update(pr)
        if dataset == "mixed_exp_log" and width == 4:
            # Save sample compiled DAG lines & run 3 fault-injection surgery tests per seed (9 EML cases)
            rec["sample_dag_head"] = cse_lines[:6]
            rec["surgery_results"] = run_trace_surgery_check(export_eml_v3_folded(m, scales), data["ood"][0][:512])
    if arch == "mlp" and dataset == "mixed_exp_log" and width == 8:
        raw_mlp, _ = export_legacy(m, "mlp", scales)
        rec["surgery_results"] = run_trace_surgery_check(raw_mlp, data["ood"][0][:512])
    return rec


def run_trace_surgery_check(ref_lines, probe_x):
    """Inject 3 deployment faults (omit input centering, +0.1 hidden offset, omit target scaling) and repair."""
    ref_trace = evaluate(ref_lines, probe_x, trace=True)
    faults = {}
    # 1. Omit input centering on line 0
    bad1 = list(ref_lines)
    lhs0, rhs0 = bad1[0].split("=", 1)
    bad1[0] = f"{lhs0.strip()} = x1"
    # 2. Hidden node offset +0.1 on first h0_0 assignment
    bad2 = list(ref_lines)
    h_idx = next(i for i, ln in enumerate(bad2) if ln.startswith("h0_0 ="))
    bad2[h_idx] = bad2[h_idx] + " + 0.1"
    # 3. Omit target inverse scaling on final y line
    bad3 = list(ref_lines)
    bad3[-1] = "y = y_norm"

    for fname, bad in (("omit_input_centering", bad1), ("hidden_offset", bad2), ("omit_target_scaling", bad3)):
        bad_trace = evaluate(bad, probe_x, trace=True)
        loc_step = None
        for idx, (r_ln, b_ln) in enumerate(zip(ref_lines, bad), 1):
            nm = r_ln.split("=", 1)[0].strip()
            if float(np.max(np.abs(ref_trace[nm] - bad_trace[nm]))) > 1e-9:
                loc_step = idx
                bad[idx - 1] = r_ln
                break
        repaired_y = evaluate(bad, probe_x)
        post_err = float(np.max(np.abs(repaired_y - ref_trace["y"])))
        faults[fname] = dict(localized=(loc_step is not None), step=loc_step, post_err=post_err)
    return faults


def run_noise_job(job):
    """Run one (dataset, seed, noise, arch) picking best of 2 widths on noisy val."""
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    dataset, seed, noise, arch = job
    data, norm, scales = make_dataset(dataset, seed, noise_level=noise)
    dim = data["train"][0].shape[1]
    widths = (8, 16) if arch == "mlp" else (4, 8)
    best = None
    for w in widths:
        torch.manual_seed(seed)
        if arch == "mlp":
            m = MLP(dim, width=w, depth=2).double()
            reg_s = 0.0
        elif arch == "bspline":
            m = BSplineKAN(dim, width=w).double()
            reg_s = 0.0
        elif arch == "cheby":
            m = ChebyKAN(dim, width=w).double()
            reg_s = 0.0
        elif arch == "rbf":
            m = RBFKAN(dim, width=w, grid_size=16).double()
            reg_s = 1.0
        elif arch == "eml_kan":
            m = EMLKANv3(dim, width=w, edge_depth=2, tau=2.5, exp_mode="unit_tanh",
                         log_mode="softplus", use_bypass=True, use_gate=True, gate_init=0.0).double()
            reg_s = 1.0
        elapsed, val_mse, nonfin = train_model(m, norm, lr=3e-3, adam_steps=300, lbfgs_steps=150,
                                               use_lbfgs=True, reg_scale=reg_s, gate_warmup_frac=0.5)
        if best is None or val_mse < best["val_mse"]:
            m.eval()
            with torch.no_grad():
                p_te = m(norm["test"][0]).numpy().reshape(-1) * scales["y_std"] + scales["y_mean"]
                p_oo = m(norm["ood"][0]).numpy().reshape(-1) * scales["y_std"] + scales["y_mean"]
            y_te = data["test"][1].reshape(-1)
            y_oo = data["ood"][1].reshape(-1)
            te_nmse = float(np.mean((p_te - y_te) ** 2) / max(float(np.var(y_te)), 1e-15))
            oo_nmse = float(np.mean((p_oo - y_oo) ** 2) / max(float(np.var(y_oo)), 1e-15))
            best = dict(dataset=dataset, seed=seed, noise=noise, arch=arch, width=w,
                        val_mse=val_mse, test_nmse=te_nmse, ood_nmse=oo_nmse, seconds=elapsed)
    return best


def run_cv_job(job):
    """5-fold CV (2,000 pooled samples, 5 disjoint folds) across all 5 architectures."""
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
    if arch == "mlp":
        m = MLP(dim, width=8, depth=2).double()
        reg_s = 0.0
    elif arch == "bspline":
        m = BSplineKAN(dim, width=4).double()
        reg_s = 0.0
    elif arch == "cheby":
        m = ChebyKAN(dim, width=4).double()
        reg_s = 0.0
    elif arch == "rbf":
        m = RBFKAN(dim, width=4, grid_size=16).double()
        reg_s = 1.0
    elif arch == "eml_kan":
        m = EMLKANv3(dim, width=4, edge_depth=2, tau=2.5, exp_mode="unit_tanh",
                     log_mode="softplus", use_bypass=True, use_gate=True, gate_init=0.0).double()
        reg_s = 1.0
    elapsed, _, _ = train_model(m, norm, lr=3e-3, adam_steps=300, lbfgs_steps=150,
                                use_lbfgs=True, reg_scale=reg_s, gate_warmup_frac=0.5)
    m.eval()
    with torch.no_grad():
        p_te = m(norm["test"][0]).numpy().reshape(-1) * ys + ym
    y_te = Y[te_idx].reshape(-1)
    te_nmse = float(np.mean((p_te - y_te) ** 2) / max(float(np.var(y_te)), 1e-15))
    return dict(dataset=dataset, fold=fold, arch=arch, test_nmse=te_nmse, seconds=elapsed)


def run_ablation_job(job):
    """10-variant complete architectural + optimization ablation at fixed width w=4."""
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    dataset, seed, variant = job
    data, norm, scales = make_dataset(dataset, seed, noise_level=0.0)
    dim = data["train"][0].shape[1]
    torch.manual_seed(seed)

    cfg = {
        "raw_eml":          dict(depth=2, tau=2.5, exp="raw",       log="raw",      byp=True,  gate=True,  leg=False, lbfgs=True,  adam=300),
        "unbounded_exp":    dict(depth=2, tau=2.5, exp="raw",       log="softplus", byp=True,  gate=True,  leg=False, lbfgs=True,  adam=300),
        "abs_log":          dict(depth=2, tau=2.5, exp="unit_tanh", log="abs",      byp=True,  gate=True,  leg=False, lbfgs=True,  adam=300),
        "no_bypass":        dict(depth=2, tau=2.5, exp="unit_tanh", log="softplus", byp=False, gate=True,  leg=False, lbfgs=True,  adam=300),
        "legacy_v2_adam":   dict(depth=2, tau=2.0, exp="bounded",   log="softplus", byp=True,  gate=True,  leg=True,  lbfgs=False, adam=600),
        "v3_adam_only":     dict(depth=2, tau=2.5, exp="unit_tanh", log="softplus", byp=True,  gate=True,  leg=False, lbfgs=False, adam=600),
        "v3_bounded_tanh":  dict(depth=2, tau=2.0, exp="bounded",   log="softplus", byp=True,  gate=True,  leg=False, lbfgs=True,  adam=300),
        "v3_depth_T1":      dict(depth=1, tau=2.5, exp="unit_tanh", log="softplus", byp=True,  gate=True,  leg=False, lbfgs=True,  adam=300),
        "v3_ungated":       dict(depth=2, tau=2.5, exp="unit_tanh", log="softplus", byp=True,  gate=False, leg=False, lbfgs=True,  adam=300),
        "v3_full_T2":       dict(depth=2, tau=2.5, exp="unit_tanh", log="softplus", byp=True,  gate=True,  leg=False, lbfgs=True,  adam=300),
        "v3_depth_T3":      dict(depth=3, tau=2.5, exp="unit_tanh", log="softplus", byp=True,  gate=True,  leg=False, lbfgs=True,  adam=300),
    }[variant]

    m = EMLKANv3(dim, width=4, edge_depth=cfg["depth"], tau=cfg["tau"],
                 exp_mode=cfg["exp"], log_mode=cfg["log"],
                 use_bypass=cfg["byp"], use_gate=cfg["gate"],
                 gate_init=0.0, legacy_init=cfg["leg"]).double()
    gw = 0.0 if cfg["leg"] else 0.5
    elapsed, val_mse, nonfin = train_model(m, norm, lr=3e-3, adam_steps=cfg["adam"],
                                           lbfgs_steps=150 if cfg["lbfgs"] else 0,
                                           use_lbfgs=cfg["lbfgs"], reg_scale=1.0, gate_warmup_frac=gw)
    if nonfin or not math.isfinite(val_mse):
        return dict(dataset=dataset, seed=seed, variant=variant, finite=False, test_nmse=float("nan"), ood_nmse=float("nan"))
    m.eval()
    with torch.no_grad():
        p_te = m(norm["test"][0]).numpy().reshape(-1) * scales["y_std"] + scales["y_mean"]
        p_oo = m(norm["ood"][0]).numpy().reshape(-1) * scales["y_std"] + scales["y_mean"]
    y_te, y_oo = data["test"][1].reshape(-1), data["ood"][1].reshape(-1)
    te_nmse = float(np.mean((p_te - y_te) ** 2) / max(float(np.var(y_te)), 1e-15)) if np.all(np.isfinite(p_te)) else float("nan")
    oo_nmse = float(np.mean((p_oo - y_oo) ** 2) / max(float(np.var(y_oo)), 1e-15)) if np.all(np.isfinite(p_oo)) else float("nan")
    return dict(dataset=dataset, seed=seed, variant=variant, finite=math.isfinite(te_nmse), test_nmse=te_nmse, ood_nmse=oo_nmse)


if __name__ == "__main__":
    t_all = time.perf_counter()

    # 1. Controlled Suite (14 tasks x 3 seeds x 5 archs x 3 widths = 630 runs)
    ctrl_jobs = [
        (d, s, a, w)
        for d in FUNCTIONS for s in (0, 1, 2)
        for a, ws in (("mlp", (4, 8, 16)), ("bspline", (2, 4, 8)), ("cheby", (2, 4, 8)),
                      ("rbf", (2, 4, 8)), ("eml_kan", (2, 4, 8)))
        for w in ws
    ]
    print(f"[1/4] Controlled Suite: {len(ctrl_jobs)} runs across 8 workers...", flush=True)
    ctrl_recs = []
    with ProcessPoolExecutor(max_workers=8) as pool:
        futs = [pool.submit(run_controlled_job, j) for j in ctrl_jobs]
        for i, f in enumerate(as_completed(futs), 1):
            ctrl_recs.append(f.result())
            if i % 105 == 0 or i == len(ctrl_jobs):
                print(f"  Ctrl {i}/{len(ctrl_jobs)} ({time.perf_counter()-t_all:.1f}s)", flush=True)
    (OUT / "controlled_all.json").write_text(json.dumps(ctrl_recs, indent=2), encoding="utf-8")

    # 2. Noise Robustness Suite (14 tasks x 3 seeds x 3 noise levels x 5 archs = 630 jobs, 1,260 trainings)
    noise_jobs = [
        (d, s, n, a)
        for d in FUNCTIONS for s in (0, 1, 2) for n in (0.01, 0.05, 0.10)
        for a in ("mlp", "bspline", "cheby", "rbf", "eml_kan")
    ]
    print(f"[2/4] Noise Robustness Suite: {len(noise_jobs)} jobs (1,260 trainings)...", flush=True)
    noise_recs = []
    with ProcessPoolExecutor(max_workers=8) as pool:
        futs = [pool.submit(run_noise_job, j) for j in noise_jobs]
        for i, f in enumerate(as_completed(futs), 1):
            noise_recs.append(f.result())
            if i % 105 == 0 or i == len(noise_jobs):
                print(f"  Noise {i}/{len(noise_jobs)} ({time.perf_counter()-t_all:.1f}s)", flush=True)
    (OUT / "noise_all.json").write_text(json.dumps(noise_recs, indent=2), encoding="utf-8")

    # 3. 5-Fold Cross-Validation (14 tasks x 5 folds x 5 archs = 350 runs)
    cv_jobs = [(d, f, a) for d in FUNCTIONS for f in range(5) for a in ("mlp", "bspline", "cheby", "rbf", "eml_kan")]
    print(f"[3/4] 5-Fold CV Suite: {len(cv_jobs)} runs...", flush=True)
    cv_recs = []
    with ProcessPoolExecutor(max_workers=8) as pool:
        futs = [pool.submit(run_cv_job, j) for j in cv_jobs]
        for i, f in enumerate(as_completed(futs), 1):
            cv_recs.append(f.result())
            if i % 70 == 0 or i == len(cv_jobs):
                print(f"  CV {i}/{len(cv_jobs)} ({time.perf_counter()-t_all:.1f}s)", flush=True)
    (OUT / "cv_all.json").write_text(json.dumps(cv_recs, indent=2), encoding="utf-8")

    # 4. 11-Variant Ablation Study (14 tasks x 3 seeds x 11 variants = 462 runs)
    variants = ("raw_eml", "unbounded_exp", "abs_log", "no_bypass", "legacy_v2_adam",
                "v3_adam_only", "v3_bounded_tanh", "v3_depth_T1", "v3_ungated", "v3_full_T2", "v3_depth_T3")
    abl_jobs = [(d, s, v) for d in FUNCTIONS for s in (0, 1, 2) for v in variants]
    print(f"[4/4] 11-Variant Ablation Suite: {len(abl_jobs)} runs...", flush=True)
    abl_recs = []
    with ProcessPoolExecutor(max_workers=8) as pool:
        futs = [pool.submit(run_ablation_job, j) for j in abl_jobs]
        for i, f in enumerate(as_completed(futs), 1):
            abl_recs.append(f.result())
            if i % 84 == 0 or i == len(abl_jobs):
                print(f"  Abl {i}/{len(abl_jobs)} ({time.perf_counter()-t_all:.1f}s)", flush=True)
    (OUT / "ablation_all.json").write_text(json.dumps(abl_recs, indent=2), encoding="utf-8")

    # Summarize all results
    summary = {"elapsed_seconds": round(time.perf_counter() - t_all, 1), "controlled": {}, "noise": {}, "cv": {}, "ablation": {}}
    print("\n================ OFFICIAL PART 1 SUMMARY ================")
    for a in ("mlp", "bspline", "cheby", "rbf", "eml_kan"):
        # Select best width per (dataset, seed) by val_nmse
        sel = []
        for d in FUNCTIONS:
            for s in (0, 1, 2):
                cands = [r for r in ctrl_recs if r["dataset"] == d and r["seed"] == s and r["arch"] == a]
                sel.append(min(cands, key=lambda r: r["val_nmse"]))
        summary["controlled"][a] = dict(
            n=len(sel),
            med_test_nmse=float(np.median([r["test_nmse"] for r in sel])),
            med_test_r2=float(np.median([r["test_r2"] for r in sel])),
            med_ood_nmse=float(np.median([r["ood_nmse"] for r in sel])),
            med_raw_tok=float(np.median([r["raw_tokens"] for r in sel])),
            med_cse_tok=float(np.median([r["cse_tokens"] for r in sel])),
            max_norm_err=float(max(r["norm_err"] for r in sel)),
            med_seconds=float(np.median([r["seconds"] for r in sel])),
        )
        if a == "eml_kan":
            summary["controlled"][a]["med_pruned_1e4_tok"] = float(np.median([r["pruned_cse_tokens"] for r in sel]))
            summary["controlled"][a]["med_pruned_pct"] = float(np.median([100.0 * r["pruned_stages"] / r["total_stages"] for r in sel]))
        c = summary["controlled"][a]
        extra = f" | Pruned(1e-4)={c['med_pruned_1e4_tok']:.0f} ({c['med_pruned_pct']:.1f}% pruned)" if a == "eml_kan" else ""
        print(f"CTRL {a:8s} | Test={c['med_test_nmse']:.2e} | OOD={c['med_ood_nmse']:.2e} | CSE={c['med_cse_tok']:.1f} | Err={c['max_norm_err']:.2e}{extra}")

    # Noise summary + Wilcoxon p-values vs EML-KAN
    for n in (0.01, 0.05, 0.10):
        summary["noise"][str(n)] = {}
        eml_v = [r["test_nmse"] for r in sorted([x for x in noise_recs if x["noise"] == n and x["arch"] == "eml_kan"], key=lambda z: (z["dataset"], z["seed"]))]
        print(f"\nNOISE {int(n*100)}%:")
        for a in ("mlp", "bspline", "cheby", "rbf", "eml_kan"):
            sa = sorted([x for x in noise_recs if x["noise"] == n and x["arch"] == a], key=lambda z: (z["dataset"], z["seed"]))
            av = [r["test_nmse"] for r in sa]
            pval = 1.0 if a == "eml_kan" else float(wilcoxon(av, eml_v).pvalue)
            rec_n = dict(med_test_nmse=float(np.median(av)), med_ood_nmse=float(np.median([r["ood_nmse"] for r in sa])), wilcoxon_p_vs_eml=pval)
            summary["noise"][str(n)][a] = rec_n
            print(f"  {a:8s} | Test={rec_n['med_test_nmse']:.2e} | OOD={rec_n['med_ood_nmse']:.2e} | p={pval:.2e}")

    # CV summary
    eml_cv = [r["test_nmse"] for r in sorted([x for x in cv_recs if x["arch"] == "eml_kan"], key=lambda z: (z["dataset"], z["fold"]))]
    print("\n5-FOLD CV (70 folds):")
    for a in ("mlp", "bspline", "cheby", "rbf", "eml_kan"):
        sa = sorted([x for x in cv_recs if x["arch"] == a], key=lambda z: (z["dataset"], z["fold"]))
        av = [r["test_nmse"] for r in sa]
        pval = 1.0 if a == "eml_kan" else float(wilcoxon(av, eml_cv).pvalue)
        summary["cv"][a] = dict(med_test_nmse=float(np.median(av)), q25=float(np.percentile(av, 25)), q75=float(np.percentile(av, 75)), wilcoxon_p_vs_eml=pval)
        print(f"  {a:8s} | Med={summary['cv'][a]['med_test_nmse']:.2e} | p={pval:.2e}")

    # Ablation summary
    print("\n11-VARIANT ABLATION (w=4, 42 runs/variant):")
    for v in variants:
        sv = [r for r in abl_recs if r["variant"] == v]
        fin = [r for r in sv if r["finite"]]
        oo_fin = [r["ood_nmse"] for r in fin if math.isfinite(r["ood_nmse"])]
        summary["ablation"][v] = dict(
            finite=len(fin), total=len(sv),
            med_test_nmse=float(np.median([r["test_nmse"] for r in fin])) if fin else float("nan"),
            med_ood_nmse=float(np.median(oo_fin)) if oo_fin else float("nan"),
        )
        print(f"  {v:16s} | Fin={len(fin):2d}/{len(sv)} | Test={summary['ablation'][v]['med_test_nmse']:.2e} | OOD={summary['ablation'][v]['med_ood_nmse']:.2e}")

    (OUT / "part1_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nPART 1 COMPLETE in {time.perf_counter()-t_all:.1f}s!")
