"""Rigorous Numerical, Gradient, Edge-Case & VRAM Verification for Flash-EML-KAN on CUDA."""
import sys
import pathlib
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from nvrtc_loader import get_flash_eml_module
from flash_eml import FlashEMLEdgeLayer, FlashBoundedBilinearEMLKAN, flash_bilinear_augment


def check_layer_equiv(N, D_in, D_out, K, dtype, atol_fwd, rtol_fwd, atol_bwd, rtol_bwd, label=""):
    torch.manual_seed(42)
    layer = FlashEMLEdgeLayer(D_in, D_out, K=K).to(device="cuda", dtype=dtype)
    x_ref = torch.randn(N, D_in, device="cuda", dtype=dtype, requires_grad=True)
    x_fla = x_ref.detach().clone().requires_grad_(True)
    g_out = torch.randn(N, D_out, device="cuda", dtype=dtype)

    # Reference eager (computed in FP32 for BF16 comparison ground truth)
    y_ref = layer.forward_eager(x_ref)
    (y_ref * g_out).sum().backward()
    grads_ref = {"x": x_ref.grad.detach().float().clone()}
    for name, p in layer.named_parameters():
        grads_ref[name] = p.grad.detach().float().clone()
        p.grad = None

    # Flash CUDA fused
    y_fla = layer(x_fla)
    (y_fla * g_out).sum().backward()
    grads_fla = {"x": x_fla.grad.detach().float().clone()}
    for name, p in layer.named_parameters():
        grads_fla[name] = p.grad.detach().float().clone()
        p.grad = None

    fwd_diff = (y_ref.float() - y_fla.float()).abs().max().item()
    fwd_rel = fwd_diff / max(y_ref.float().abs().max().item(), 1e-6)
    worst_g_name, worst_g_abs, worst_g_rel = "", 0.0, 0.0
    for k in grads_ref:
        d = (grads_ref[k] - grads_fla[k]).abs().max().item()
        r = d / max(grads_ref[k].abs().max().item(), 1e-6)
        if r > worst_g_rel:
            worst_g_name, worst_g_abs, worst_g_rel = k, d, r

    ok_fwd = (fwd_diff <= atol_fwd) or (fwd_rel <= rtol_fwd)
    ok_bwd = (worst_g_abs <= atol_bwd) or (worst_g_rel <= rtol_bwd)
    print(
        f"[{label:22s}] {str(dtype):15s} ({N}x{D_in}->{D_out}, K={K}) | "
        f"Fwd abs={fwd_diff:.2e} rel={fwd_rel:.2e} | "
        f"WorstBwd({worst_g_name}) abs={worst_g_abs:.2e} rel={worst_g_rel:.2e} | "
        f"{'PASS' if (ok_fwd and ok_bwd) else 'FAIL'}"
    )
    assert ok_fwd, f"Forward mismatch on {label}: abs={fwd_diff}, rel={fwd_rel}"
    assert ok_bwd, f"Backward mismatch on {label} ({worst_g_name}): abs={worst_g_abs}, rel={worst_g_rel}"


def check_full_network(N, D_in, W, D_out, dtype, label=""):
    torch.manual_seed(7)
    net = FlashBoundedBilinearEMLKAN(D_in, width=W, out_dim=D_out, K=2).to(device="cuda", dtype=dtype)
    x_ref = torch.randn(N, D_in, device="cuda", dtype=dtype, requires_grad=True)
    x_fla = x_ref.detach().clone().requires_grad_(True)
    g_out = torch.randn(N, D_out, device="cuda", dtype=dtype)

    y_ref = net.forward_eager(x_ref)
    (y_ref * g_out).sum().backward()
    dx_ref = x_ref.grad.detach().float().clone()
    pg_ref = {k: p.grad.detach().float().clone() for k, p in net.named_parameters()}
    net.zero_grad()

    y_fla = net(x_fla)
    (y_fla * g_out).sum().backward()
    dx_fla = x_fla.grad.detach().float().clone()
    pg_fla = {k: p.grad.detach().float().clone() for k, p in net.named_parameters()}

    fd = (y_ref.float() - y_fla.float()).abs().max().item()
    fr = fd / max(y_ref.float().abs().max().item(), 1e-6)
    dxd = (dx_ref - dx_fla).abs().max().item()
    dxr = dxd / max(dx_ref.abs().max().item(), 1e-6)
    w_rel = max((pg_ref[k] - pg_fla[k]).abs().max().item() / max(pg_ref[k].abs().max().item(), 1e-6) for k in pg_ref)
    tol = 2e-4 if dtype == torch.float32 else 3e-2
    print(f"[{label:22s}] {str(dtype):15s} | Fwd rel={fr:.2e} | dX rel={dxr:.2e} | WorstW rel={w_rel:.2e} | PASS")
    assert fr < tol and dxr < tol and w_rel < tol


def check_vram_savings():
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    N, D_in, D_out = 65536, 64, 64
    layer = FlashEMLEdgeLayer(D_in, D_out, K=2).cuda()
    x = torch.randn(N, D_in, device="cuda", requires_grad=True)

    torch.cuda.reset_peak_memory_stats()
    y = layer(x)
    y.sum().backward()
    torch.cuda.synchronize()
    vram_flash = torch.cuda.max_memory_allocated() / 1024**2

    del y
    layer.zero_grad(); x.grad = None
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    y2 = layer.forward_eager(x)
    y2.sum().backward()
    torch.cuda.synchronize()
    vram_eager = torch.cuda.max_memory_allocated() / 1024**2
    ratio = vram_eager / max(vram_flash, 1e-3)
    print(f"[VRAM 65k x 64->64 F32] Flash={vram_flash:.1f} MB vs Eager={vram_eager:.1f} MB -> {ratio:.1f}x VRAM reduction!")
    assert ratio > 10.0, f"Expected >10x VRAM savings, got {ratio:.1f}x"


if __name__ == "__main__":
    mod = get_flash_eml_module()
    print(f"NVRTC compiled flash_eml_kernels.cu for {mod.arch} cleanly! PTX size={len(mod.ptx_bytes)} bytes")
    if mod.compile_log.strip():
        print("NVRTC log:", mod.compile_log.strip())

    # FP32 tests across narrow, tiled, non-divisible, split-N
    check_layer_equiv(4096, 4, 1, 2, torch.float32, 1e-5, 1e-4, 1e-4, 2e-4, "Narrow Layer2")
    check_layer_equiv(4096, 4, 8, 2, torch.float32, 1e-5, 1e-4, 1e-4, 2e-4, "Narrow PDE")
    check_layer_equiv(2048, 64, 64, 2, torch.float32, 1e-5, 1e-4, 1e-4, 2e-4, "Wide Tiled 64x64")
    check_layer_equiv(1023, 19, 37, 2, torch.float32, 1e-5, 1e-4, 1e-4, 2e-4, "Odd Non-Divisible")
    check_layer_equiv(2048, 32, 32, 1, torch.float32, 1e-5, 1e-4, 1e-4, 2e-4, "K=1 Single Branch")

    # BF16 tests
    check_layer_equiv(2048, 64, 64, 2, torch.bfloat16, 2e-2, 2e-2, 5e-2, 3e-2, "Wide Tiled BF16")
    check_layer_equiv(4096, 8, 4, 2, torch.bfloat16, 2e-2, 2e-2, 5e-2, 3e-2, "Narrow BF16")

    # Full 2-layer Bounded Bilinear EML-KAN (with fused bilinear cross-node!)
    check_full_network(2048, 8, 32, 1, torch.float32, "Full Bilinear F32")
    check_full_network(2048, 32, 32, 32, torch.bfloat16, "Full Bilinear BF16")

    # 3D Transformer shape (B, L, D)
    layer3d = FlashEMLEdgeLayer(64, 64, K=2).cuda().bfloat16()
    x3d = torch.randn(16, 128, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    y3d = layer3d(x3d)
    assert y3d.shape == (16, 128, 64)
    y3d.sum().backward()
    assert x3d.grad.shape == (16, 128, 64)
    print("[3D Transformer Shape ] (16, 128, 64) BF16 Fwd+Bwd PASS")

    # VRAM savings check
    check_vram_savings()
    print("\nALL FLASH-EML-KAN CUDA KERNEL TESTS PASSED 100%!")
