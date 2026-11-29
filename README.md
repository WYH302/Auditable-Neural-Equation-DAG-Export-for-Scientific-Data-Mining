# Bounded Bilinear EML-KAN: Globally Lipschitz Exponential–Logarithmic Edge Networks for Auditable Scientific Regression

<p align="center">
  <b>有界双线性 EML-KAN：用于可审计科学回归的全局 Lipschitz 指数–对数算子边函数网络</b><br>
  Yonghao Wu<sup>1</sup>, Jiayang Wu<sup>2</sup>, Sirui He<sup>3</sup>, Wensheng Gan<sup>4,*</sup> (<i>Member, IEEE</i>), and Philip S. Yu<sup>5</sup> (<i>Life Fellow, IEEE</i>)<br>
  <sup>1</sup>South China Normal University &nbsp;•&nbsp;
  <sup>2</sup>Westlake University &nbsp;•&nbsp;
  <sup>3</sup>Xiamen University Malaysia &nbsp;•&nbsp;
  <sup>4</sup>Jinan University (<i>Corresponding author: wsgan001@gmail.com</i>) &nbsp;•&nbsp;
  <sup>5</sup>University of Illinois Chicago
</p>

<p align="center">
  <a href="#overview-english">English Documentation</a> •
  <a href="#中文说明-overview">中文说明</a> •
  <a href="#flash-eml-kan-rtx-3090-cuda-fused-kernel">Flash-EML-KAN CUDA</a> •
  <a href="#quick-start--快速开始">Quick Start / 快速开始</a> •
  <a href="#repository-layout--目录结构">Repository Layout</a>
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

> **Bounded Bilinear EML-KAN: Globally Lipschitz Exponential–Logarithmic Edge Networks for Auditable Scientific Regression**  
> *Yonghao Wu, Jiayang Wu, Sirui He, Wensheng Gan (Member, IEEE), and Philip S. Yu (Life Fellow, IEEE)* — Manuscript submitted to *IEEE Transactions on Neural Networks and Learning Systems (IEEE T-NNLS)*.

- **Manuscript & Supplementary PDFs:** [`paper/IEEE_Trans_main.pdf`](paper/IEEE_Trans_main.pdf) (14 pages) · [`paper/IEEE_Trans_supplement.pdf`](paper/IEEE_Trans_supplement.pdf) (7 pages, Appendices A–H, Tables S-I to S-XVIII).

### Core Method: Smooth Bounded-Manifold Closure

Scientific regression in physics and engineering demands continuous surrogates that suppress sensor noise, extrapolate safely beyond training bounds, compile into compact bit-exact auditable graphs, and scale efficiently on GPUs. **Bounded Bilinear EML-KAN** resolves the singularities of raw EML/EQL circuits, the basis-bloat and knot-boundary collapse of spline/RBF KANs, and the unbounded Jacobian blowup of KAN 2.0 through one unifying algebraic closure:

1. **Module 1 — Bounded Bilinear Operator-Edge Backbone:** Each edge combines a linear bypass $w_0 z$ with $K=2$ decoupled fifth-order $L_4$ saturated exponentials $E_\tau(u)=\exp(\psi_\tau(u))$, where $\psi_\tau(u)=u/(1+(u/\tau)^4)^{1/4}$, and $\delta$-independent sharp softplus-logarithms $L_{\beta,\delta}(v)=\log(\operatorname{softplus}(\beta v)/\beta + \delta)$, coupled with $m=\lfloor w/2\rfloor$ saturated pairwise bilinear nodes $p_r=\psi_\rho(h_{2r-1})\psi_\rho(h_{2r})$.
   - **Global $C^\infty$ closure & 5th-order local exactness** (Theorem 1), compact-domain uniform approximation in $\mathbb{R}_{\exp}$ (Corollary 1), exact slope supremum $M_E(2.6)=4.3966$ with $L'_{\beta,\delta}(v)<\beta$ strictly independent of $\delta$ (Theorem 2), and closed-form global spectral Lipschitz certificate $L_{\mathrm{net}}=\|\mathbf{G}^{(2)}\mathbf{B}_\rho\mathbf{G}^{(1)}\|_2<\infty$ verified across **504/504** trained checkpoints (Theorem 3, median $L_{\mathrm{net}}=35.2$).
2. **Module 2 — Variance-Adaptive Multiplicative Lipschitz Conditioning:** Minimizing $\mathcal{L}_{\mathrm{MSE}}\cdot(1+\lambda_{\mathrm{Lip}}\mathcal{R}_{\mathrm{Lip}})$ with one universal constant $\lambda_{\mathrm{Lip}}=0.02$ obeys an empirical-Bayes variance-scaling stationarity law (Proposition 1): damping vanishes on noise-free manifolds ($\lambda_{\mathrm{eff}}\to 10^{-10}$, avoiding LipKAN's $82\times$ clean bias floor) and scales automatically with observation variance $\sigma^2$ under 1%–10% sensor noise.
3. **Module 3 — Zero-`tanh` Affine-Absorbing Float64 DAG Compiler & Differential Trace Verification:** Folds standardization into Layer 1/2 as 17-digit IEEE-754 float64 literals, prunes weakly curved branches by absorbing exact 1D OLS lines into $(b_j, w_{0,ij})$ at zero extra CSE token cost, achieves **$E_\infty \le 3.97\times 10^{-15}$** across **1,050 audited checkpoints** (0 failures above $10^{-9}$) with **36/36** single-scan serialization fault localizations, and compacts pruned DAGs **$2.8\times$–$4.6\times$** beyond matched pruned MLPs (**23%–43%** beyond affine-absorbed pruned RBF-KANs).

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
| **Pruned CSE DAG Tokens** ($\epsilon_{\mathrm{prune}}=10^{-4}$) | **`611`** ($2.8\times$ smaller) | — | — | `1,687` | `18` (tree) |

<p align="center">
  <img src="docs/assets/Figure4_noise_ablation.png" alt="Sensor Noise Robustness and 12-Variant Ablation" width="96%">
</p>

### Flash-EML-KAN (RTX 3090 CUDA Fused Kernel)

Because $\psi_\tau$ eliminates both piecewise knot lookups and `tanh`, every EML-KAN edge maps directly to branchless NVIDIA SFU intrinsics (`rsqrtf`, `sqrtf`, `expf`, `log1pf`) in [`cuda_flash_eml/flash_eml_kernels.cu`](cuda_flash_eml/flash_eml_kernels.cu) with zero 3-D activation materialization (matching FP32 PyTorch autograd within $\le 1.03\times 10^{-6}$ across 11 unit tests):

| RTX 3090 (TF32 Off) | 1M Collocation Fwd (ms) | 1M Fwd+Bwd (ms) | 1M Peak VRAM (MB) | Wide 128×128 F+B (ms) / VRAM (MB) |
| :--- | :---: | :---: | :---: | :---: |
| **Flash-EML-KAN (FP32)** | 2.83 | 13.82 | 745.1 | 5.84 / 42.8 |
| **Flash-EML-KAN (BF16)** | 2.97 | 13.67 | **382.1** ($38.8\times$ lower) | 5.93 / **41.5** ($297\times$ lower) |
| Eager EML-KAN (FP32) | 86.64 | 271.40 | 14,821.1 | 177.20 / 12,313.9 |
| BSpline-KAN / LipKAN (FP32) | 99.57 / 97.13 | 249.36 / 247.69 | 12,985.1 | 7.85–8.11 / 394.2–394.5 |
| MLP cuBLAS (FP32) | 7.66 | 13.60 | 1,321.2 | 0.18 / 45.2 |

---

## 中文说明 (Overview)

本仓库开源了面向 *IEEE Transactions on Neural Networks and Learning Systems (IEEE T-NNLS)* 论文 **《Bounded Bilinear EML-KAN: Globally Lipschitz Exponential–Logarithmic Edge Networks for Auditable Scientific Regression》**（作者：**Yonghao Wu** 唯一第一作者、**Jiayang Wu**、**Sirui He**、**Wensheng Gan, Member, IEEE** 通讯作者、**Philip S. Yu, Life Fellow, IEEE**）的完整实现、含 SHA-256 校验的 UCI 真实物理数据集、**11 种架构 × 52 个基准 × 9,364 次 IEEE-754 `float64` 确定性验证档案**，以及 **NVIDIA RTX 3090 原生 NVRTC CUDA 融合算子库（`Flash-EML-KAN`）**。

- **核心创新（统一光滑有界流形闭包）：** 用单一五阶 $L_4$ 代数饱和算子 $\psi_\tau(u)=u/(1+(u/\tau)^4)^{1/4}$ 同时封闭指数边与两两双线性交叉节点，并配以斜率界与安全底噪 $\delta$ 严格解耦的锐化对数 $L_{\beta,\delta}(v)$；由此一次性导出精确常数 $M_E(2.6)=4.3966$、全局闭式谱 Lipschitz 证书（504/504 成立，中位值 35.2）、经验贝叶斯方差自适应乘法正则化、零 `tanh` 仿射吸收 `float64` DAG 压缩编译（1,050 模型 $E_\infty \le 3.97\times 10^{-15}$），以及百万点级无分支 GPU SFU 算子融合（较 Eager PyTorch 提速 **$19.9\times$**、显存降 **$38.8\times$**）。

---

## Quick Start / 快速开始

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

## Repository Layout / 目录结构

```text
├── paper/                         # Final 14-page Main PDF, 7-page Supplement PDF, LaTeX source, and 7 pure-vector figures
├── docs/assets/                   # High-resolution PNG previews of Figures 1–7
├── experiments/journal_followup/  # Bounded Bilinear EML-KAN (eml_v5_model.py), 11-baseline runners (v5/v6/v7), DAG compiler & audits
├── cuda_flash_eml/                # Branchless NVRTC CUDA C++ fused kernels (flash_eml_kernels.cu), 11 unit tests, RTX 3090 benchmarks
├── results_v3_upgrade/            # Controlled 14-law & 24-law Feynman/SRSD summary archives
├── results_v5_sota/               # Bounded Bilinear EML-KAN & 504-checkpoint Theorem 3 Lipschitz audit archives
├── results_v6_realworld_fair/     # Cached UCI datasets (raw_uci/ + SHA-256 provenance.json), fair pruning & real-world benchmarks
├── results_v7_reviewer_rescue/    # LipKAN, PyOperon, unbiased non-EML high-D (Friedman-1 & Cross-Rat.), and tanh vs. L4 sweeps
├── src/ & scripts/ & tests/       # Symbolic DAG export utilities, historical v2 benchmark scripts, and pytest verification suites
├── CITATION.cff                   # BibTeX/CFF citation metadata (Yonghao Wu, Jiayang Wu, Sirui He, Wensheng Gan, Philip S. Yu)
└── LICENSE                        # MIT License
```

## Funding & License

Supported in part by the National Natural Science Foundation of China (No. 62272196) and the Guangzhou Basic and Applied Basic Research Foundation (No. 2024A04J9971). Released under the **MIT License**.
