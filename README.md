# Bounded Bilinear EML-KAN: Globally Lipschitz Exponentialâ€“Logarithmic Edge Networks for Auditable Scientific Regression

<p align="center">
  <b>æœ‰ç•ŒåŒçº¿æ€§ EML-KANï¼šç”¨äºŽå¯å®¡è®¡ç§‘å­¦å›žå½’çš„å…¨å±€ Lipschitz æŒ‡æ•°â€“å¯¹æ•°ç®—å­è¾¹å‡½æ•°ç½‘ç»œ</b><br>
  Yonghao Wu<sup>1</sup> &nbsp;and&nbsp; Wensheng Gan<sup>2,*</sup> (<i>Member, IEEE</i>)<br>
  <sup>1</sup>School of Electronic Science and Engineering (School of Microelectronics), South China Normal University &nbsp;â€¢&nbsp;
  <sup>2</sup>College of Cyber Security, Jinan University (<i>Corresponding author: wsgan001@gmail.com</i>)
</p>

<p align="center">
  <a href="#overview-english">English Documentation</a> â€¢
  <a href="#ä¸­æ–‡è¯´æ˜Ž-overview">ä¸­æ–‡è¯´æ˜Ž</a> â€¢
  <a href="#flash-eml-kan-rtx-3090-cuda-fused-kernel">Flash-EML-KAN CUDA</a> â€¢
  <a href="#quick-start--å¿«é€Ÿå¼€å§‹">Quick Start / å¿«é€Ÿå¼€å§‹</a> â€¢
  <a href="#repository-layout--ç›®å½•ç»“æž„">Repository Layout</a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/PyTorch-IEEE--754%20Float64-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch">
  <img src="https://img.shields.io/badge/CUDA-NVRTC%20Fused%20SFU-76B900?logo=nvidia&logoColor=white" alt="CUDA">
  <img src="https://img.shields.io/badge/SymPy-Zero--tanh%20CSE%20DAG-3B5526" alt="SymPy">
  <img src="https://img.shields.io/badge/License-MIT-green.svg" alt="License">
</p>

<p align="center">
  <img src="docs/assets/Figure2_architecture.png" alt="Bounded Bilinear EML-KAN Three-Module System Architecture" width="98%">
</p>

---

## Overview (English)

This repository provides the official open-source implementation, cached real-world UCI datasets with SHA-256 provenance, **9,364 deterministic IEEE-754 `float64` verification archives** (spanning **11 architectures** and **52 scientific benchmarks**), and **NVRTC CUDA C++ fused GPU kernels (`Flash-EML-KAN`)** for:

> **Bounded Bilinear EML-KAN: Globally Lipschitz Exponentialâ€“Logarithmic Edge Networks for Auditable Scientific Regression**  
> *Yonghao Wu and Wensheng Gan (Member, IEEE)* â€” Manuscript submitted to *IEEE Transactions on Neural Networks and Learning Systems (IEEE T-NNLS)*.

- **Manuscript & Supplementary PDFs:** [`paper/IEEE_Trans_main.pdf`](paper/IEEE_Trans_main.pdf) (14 pages) Â· [`paper/IEEE_Trans_supplement.pdf`](paper/IEEE_Trans_supplement.pdf) (7 pages, Appendices Aâ€“H, Tables S-I to S-XVIII).

### Core Method: Smooth Bounded-Manifold Closure

Scientific regression in physics and engineering demands continuous surrogates that suppress sensor noise, extrapolate safely beyond training bounds, compile into compact bit-exact auditable graphs, and scale efficiently on GPUs. **Bounded Bilinear EML-KAN** resolves the singularities of raw EML/EQL circuits, the basis-bloat and knot-boundary collapse of spline/RBF KANs, and the unbounded Jacobian blowup of KAN 2.0 through one unifying algebraic closure:

1. **Module 1 â€” Bounded Bilinear Operator-Edge Backbone:** Each edge combines a linear bypass $w_0 z$ with $K=2$ decoupled fifth-order $L_4$ saturated exponentials $E_\tau(u)=\exp(\psi_\tau(u))$, where $\psi_\tau(u)=u/(1+(u/\tau)^4)^{1/4}$, and $\delta$-independent sharp softplus-logarithms $L_{\beta,\delta}(v)=\log(\operatorname{softplus}(\beta v)/\beta + \delta)$, coupled with $m=\lfloor w/2\rfloor$ saturated pairwise bilinear nodes $p_r=\psi_\rho(h_{2r-1})\psi_\rho(h_{2r})$.
   - **Global $C^\infty$ closure & 5th-order local exactness** (Theorem 1), compact-domain uniform approximation in $\mathbb{R}_{\exp}$ (Corollary 1), exact slope supremum $M_E(2.6)=4.3966$ with $L'_{\beta,\delta}(v)<\beta$ strictly independent of $\delta$ (Theorem 2), and closed-form global spectral Lipschitz certificate $L_{\mathrm{net}}=\|\mathbf{G}^{(2)}\mathbf{B}_\rho\mathbf{G}^{(1)}\|_2<\infty$ verified across **504/504** trained checkpoints (Theorem 3, median $L_{\mathrm{net}}=35.2$).
2. **Module 2 â€” Variance-Adaptive Multiplicative Lipschitz Conditioning:** Minimizing $\mathcal{L}_{\mathrm{MSE}}\cdot(1+\lambda_{\mathrm{Lip}}\mathcal{R}_{\mathrm{Lip}})$ with one universal constant $\lambda_{\mathrm{Lip}}=0.02$ obeys an empirical-Bayes variance-scaling stationarity law (Proposition 1): damping vanishes on noise-free manifolds ($\lambda_{\mathrm{eff}}\to 10^{-10}$, avoiding LipKAN's $82\times$ clean bias floor) and scales automatically with observation variance $\sigma^2$ under 1%â€“10% sensor noise.
3. **Module 3 â€” Zero-`tanh` Affine-Absorbing Float64 DAG Compiler & Differential Trace Verification:** Folds standardization into Layer 1/2 as 17-digit IEEE-754 float64 literals, prunes weakly curved branches by absorbing exact 1D OLS lines into $(b_j, w_{0,ij})$ at zero extra CSE token cost, achieves **$E_\infty \le 3.97\times 10^{-15}$** across **1,050 audited checkpoints** (0 failures above $10^{-9}$) with **36/36** single-scan serialization fault localizations, and compacts pruned DAGs **$2.8\times$â€“$4.6\times$** beyond matched pruned MLPs (**23%â€“43%** beyond affine-absorbed pruned RBF-KANs).

<p align="center">
  <img src="docs/assets/Figure1_teaser_pareto.png" alt="Extrapolation Motivation and Neural DAG Pareto Frontier" width="96%">
</p>

### Headline Benchmark Results (9,364 Float64 Runs, 11 Architectures, 52 Benchmarks)

| Benchmark Suite / Metric | EML-KAN (Ours) | LipKAN (NeurIPS'25) | KAN 2.0 (PRX'25) | MLP (SiLU) | PyOperon (GP-SR) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Controlled Clean Test NMSE** (42 runs) | `2.70e-8` | `2.22e-6` ($82\times$ worse) | `5.78e-7` ($21.4\times$) | `2.75e-7` ($10.2\times$) | **`4.01e-11`** (33/42 rec.) |
| **Controlled Clean OOD NMSE** (42 runs) | `8.66e-4` (#1 KAN) | `2.46e-2` ($28.4\times$) | `1.52e-1` ($176\times$) | `6.36e-4` ($p=0.233$) | **`5.84e-7`** (41/42 fin.) |
| **1% Sensor Noise Clean Test NMSE** | **`6.05e-7` (#1 Overall)** | `3.22e-6` ($5.3\times$) | `1.82e-6` ($3.0\times$) | `8.14e-7` ($p=0.031$) | `6.19e-7` (3/42 rec.) |
| **10% Sensor Noise OOD NMSE** | **`5.90e-3` (#1 Neural)** | `2.41e-2` ($4.1\times$) | `1.18e-1` ($20.0\times$) | `6.71e-3` ($p=0.039$) | **`9.83e-4`** (0/42 rec.) |
| **Feynman-PMLB Feasibility** ($\le 10^{-3}$) | **33/36 (Tied #1)** (`7.30e-5`) | 31/36 (`1.02e-4`) | **33/36** (`7.59e-5`) | 30/36 (`1.84e-4`) | 12/36 (`6.85e-3`, $94\times$) |
| **NASA Airfoil Extreme OOD NMSE** | **`0.270` (#1 Overall)** | `1.055` ($3.9\times$) | `3.405` ($12.6\times$) | `0.522` ($1.93\times$) | `2.233` ($8.3\times$) |
| **Cross-Rat. 10D Clean / 5%N Test NMSE** | **`2.13e-3` / `2.61e-3`** | `4.04e-3` / `4.47e-3` | `3.43e-3` / `4.71e-3` | `5.03e-3` / `6.14e-3` | `2.55e-1` / `3.02e-1` |
| **Pruned CSE DAG Tokens** ($\epsilon_{\mathrm{prune}}=10^{-4}$) | **`611`** ($2.8\times$ smaller) | â€” | â€” | `1,687` | `18` (tree) |

<p align="center">
  <img src="docs/assets/Figure4_noise_ablation.png" alt="Sensor Noise Robustness and 12-Variant Ablation" width="96%">
</p>

### Flash-EML-KAN (RTX 3090 CUDA Fused Kernel)

Because $\psi_\tau$ eliminates both piecewise knot lookups and `tanh`, every EML-KAN edge maps directly to branchless NVIDIA SFU intrinsics (`rsqrtf`, `sqrtf`, `expf`, `log1pf`) in [`cuda_flash_eml/flash_eml_kernels.cu`](cuda_flash_eml/flash_eml_kernels.cu) with zero 3-D activation materialization (matching FP32 PyTorch autograd within $\le 1.03\times 10^{-6}$ across 11 unit tests):

| RTX 3090 (TF32 Off) | 1M Collocation Fwd (ms) | 1M Fwd+Bwd (ms) | 1M Peak VRAM (MB) | Wide 128Ã—128 F+B (ms) / VRAM (MB) |
| :--- | :---: | :---: | :---: | :---: |
| **Flash-EML-KAN (FP32)** | 2.83 | 13.82 | 745.1 | 5.84 / 42.8 |
| **Flash-EML-KAN (BF16)** | 2.97 | 13.67 | **382.1** ($38.8\times$ lower) | 5.93 / **41.5** ($297\times$ lower) |
| Eager EML-KAN (FP32) | 86.64 | 271.40 | 14,821.1 | 177.20 / 12,313.9 |
| BSpline-KAN / LipKAN (FP32) | 99.57 / 97.13 | 249.36 / 247.69 | 12,985.1 | 7.85â€“8.11 / 394.2â€“394.5 |
| MLP cuBLAS (FP32) | 7.66 | 13.60 | 1,321.2 | 0.18 / 45.2 |

---

## ä¸­æ–‡è¯´æ˜Ž (Overview)

æœ¬ä»“åº“å¼€æºäº†é¢å‘ *IEEE Transactions on Neural Networks and Learning Systems (IEEE T-NNLS)* è®ºæ–‡ **ã€ŠBounded Bilinear EML-KAN: Globally Lipschitz Exponentialâ€“Logarithmic Edge Networks for Auditable Scientific Regressionã€‹**ï¼ˆä½œè€…ï¼š**Yonghao Wu** ç¬¬ä¸€ä½œè€…ã€**Wensheng Gan, Member, IEEE** é€šè®¯ä½œè€…ï¼‰çš„å®Œæ•´å®žçŽ°ã€å« SHA-256 æ ¡éªŒçš„ UCI çœŸå®žç‰©ç†æ•°æ®é›†ã€**11 ç§æž¶æž„ Ã— 52 ä¸ªåŸºå‡† Ã— 9,364 æ¬¡ IEEE-754 `float64` ç¡®å®šæ€§éªŒè¯æ¡£æ¡ˆ**ï¼Œä»¥åŠ **NVIDIA RTX 3090 åŽŸç”Ÿ NVRTC CUDA èžåˆç®—å­åº“ï¼ˆ`Flash-EML-KAN`ï¼‰**ã€‚

- **æ ¸å¿ƒåˆ›æ–°ï¼ˆç»Ÿä¸€å…‰æ»‘æœ‰ç•Œæµå½¢é—­åŒ…ï¼‰ï¼š** ç”¨å•ä¸€äº”é˜¶ $L_4$ ä»£æ•°é¥±å’Œç®—å­ $\psi_\tau(u)=u/(1+(u/\tau)^4)^{1/4}$ åŒæ—¶å°é—­æŒ‡æ•°è¾¹ä¸Žä¸¤ä¸¤åŒçº¿æ€§äº¤å‰èŠ‚ç‚¹ï¼Œå¹¶é…ä»¥æ–œçŽ‡ç•Œä¸Žå®‰å…¨åº•å™ª $\delta$ ä¸¥æ ¼è§£è€¦çš„é”åŒ–å¯¹æ•° $L_{\beta,\delta}(v)$ï¼›ç”±æ­¤ä¸€æ¬¡æ€§å¯¼å‡ºç²¾ç¡®å¸¸æ•° $M_E(2.6)=4.3966$ã€å…¨å±€é—­å¼è°± Lipschitz è¯ä¹¦ï¼ˆ504/504 æˆç«‹ï¼Œä¸­ä½å€¼ 35.2ï¼‰ã€ç»éªŒè´å¶æ–¯æ–¹å·®è‡ªé€‚åº”ä¹˜æ³•æ­£åˆ™åŒ–ã€é›¶ `tanh` ä»¿å°„å¸æ”¶ `float64` DAG åŽ‹ç¼©ç¼–è¯‘ï¼ˆ1,050 æ¨¡åž‹ $E_\infty \le 3.97\times 10^{-15}$ï¼‰ï¼Œä»¥åŠç™¾ä¸‡ç‚¹çº§æ— åˆ†æ”¯ GPU SFU ç®—å­èžåˆï¼ˆè¾ƒ Eager PyTorch æé€Ÿ **$19.9\times$**ã€æ˜¾å­˜é™ **$38.8\times$**ï¼‰ã€‚

---

## Quick Start / å¿«é€Ÿå¼€å§‹

```bash
pip install -r requirements.txt

# 1. Run core unit & supplement verification tests
pytest tests/test_review_supplement.py -q

# 2. Verify Theorem 2 exact M_E(2.6) = 4.3966 & bounded bilinear forward/audit
python -c "import sys; sys.path.insert(0, 'experiments/journal_followup'); from eml_v5_model import exact_sup_E_prime; print(f'M_E(2.6) = {exact_sup_E_prime(2.6):.6f}')"

# 3. Run Flash-EML-KAN CUDA kernel unit tests (requires NVIDIA GPU + CUDA toolkit)
pytest cuda_flash_eml/test_flash_eml.py -q
```

---

## Repository Layout / ç›®å½•ç»“æž„

```text
â”œâ”€â”€ paper/                         # Final 14-page Main PDF, 7-page Supplement PDF, LaTeX source, and 7 pure-vector figures
â”œâ”€â”€ docs/assets/                   # High-resolution PNG previews of Figures 1â€“7
â”œâ”€â”€ experiments/journal_followup/  # Bounded Bilinear EML-KAN (eml_v5_model.py), 11-baseline runners (v5/v6/v7), DAG compiler & audits
â”œâ”€â”€ cuda_flash_eml/                # Branchless NVRTC CUDA C++ fused kernels (flash_eml_kernels.cu), 11 unit tests, RTX 3090 benchmarks
â”œâ”€â”€ results_v3_upgrade/            # Controlled 14-law & 24-law Feynman/SRSD summary archives
â”œâ”€â”€ results_v5_sota/               # Bounded Bilinear EML-KAN & 504-checkpoint Theorem 3 Lipschitz audit archives
â”œâ”€â”€ results_v6_realworld_fair/     # Cached UCI datasets (raw_uci/ + SHA-256 provenance.json), fair pruning & real-world benchmarks
â”œâ”€â”€ results_v7_reviewer_rescue/    # LipKAN, PyOperon, unbiased non-EML high-D (Friedman-1 & Cross-Rat.), and tanh vs. L4 sweeps
â”œâ”€â”€ src/ & scripts/ & tests/       # Symbolic DAG export utilities, historical v2 benchmark scripts, and pytest verification suites
â”œâ”€â”€ CITATION.cff                   # BibTeX/CFF citation metadata (Yonghao Wu & Wensheng Gan)
â””â”€â”€ LICENSE                        # MIT License
```

## Funding & License

Supported in part by the National Natural Science Foundation of China (No. 62272196) and the Guangzhou Basic and Applied Basic Research Foundation (No. 2024A04J9971). Released under the **MIT License**.
