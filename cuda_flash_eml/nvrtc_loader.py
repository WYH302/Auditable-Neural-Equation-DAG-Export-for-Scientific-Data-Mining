"""Zero-dependency NVIDIA NVRTC + CUDA Driver API (nvcuda.dll) runtime loader.
Compiles native .cu CUDA C++ kernels directly to PTX for the active GPU SM architecture
and launches them directly on PyTorch's active CUDA stream with zero host-compiler dependency.
"""
from __future__ import annotations

import ctypes
import pathlib
from typing import Dict

import torch


def _find_nvrtc_dll() -> str:
    torch_lib = pathlib.Path(torch.__file__).parent / "lib"
    for cand in sorted(torch_lib.glob("nvrtc64_*.dll")):
        if ".alt." not in cand.name:
            return str(cand)
    for cand in sorted(torch_lib.glob("*nvrtc*.dll")):
        return str(cand)
    return "nvrtc64_120_0.dll"


class _NVRTCModule:
    def __init__(self, cu_path: pathlib.Path):
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA GPU required for Flash-EML-KAN.")
        # Force PyTorch CUDA primary context initialization
        _ = torch.empty(1, device="cuda")

        nvrtc_path = _find_nvrtc_dll()
        self.nvrtc = ctypes.CDLL(nvrtc_path)
        self.cuda = ctypes.WinDLL("nvcuda.dll")

        # Configure NVRTC signatures
        c_vp = ctypes.c_void_p
        c_char_p = ctypes.c_char_p
        c_int = ctypes.c_int
        c_size_t = ctypes.c_size_t

        self.nvrtc.nvrtcCreateProgram.argtypes = [ctypes.POINTER(c_vp), c_char_p, c_char_p, c_int, ctypes.POINTER(c_char_p), ctypes.POINTER(c_char_p)]
        self.nvrtc.nvrtcCreateProgram.restype = c_int
        self.nvrtc.nvrtcCompileProgram.argtypes = [c_vp, c_int, ctypes.POINTER(c_char_p)]
        self.nvrtc.nvrtcCompileProgram.restype = c_int
        self.nvrtc.nvrtcGetProgramLogSize.argtypes = [c_vp, ctypes.POINTER(c_size_t)]
        self.nvrtc.nvrtcGetProgramLogSize.restype = c_int
        self.nvrtc.nvrtcGetProgramLog.argtypes = [c_vp, c_char_p]
        self.nvrtc.nvrtcGetProgramLog.restype = c_int
        self.nvrtc.nvrtcGetPTXSize.argtypes = [c_vp, ctypes.POINTER(c_size_t)]
        self.nvrtc.nvrtcGetPTXSize.restype = c_int
        self.nvrtc.nvrtcGetPTX.argtypes = [c_vp, c_char_p]
        self.nvrtc.nvrtcGetPTX.restype = c_int
        self.nvrtc.nvrtcDestroyProgram.argtypes = [ctypes.POINTER(c_vp)]
        self.nvrtc.nvrtcDestroyProgram.restype = c_int

        # Configure CUDA Driver API signatures
        self.cuda.cuModuleLoadData.argtypes = [ctypes.POINTER(c_vp), c_char_p]
        self.cuda.cuModuleLoadData.restype = c_int
        self.cuda.cuModuleGetFunction.argtypes = [ctypes.POINTER(c_vp), c_vp, c_char_p]
        self.cuda.cuModuleGetFunction.restype = c_int
        self.cuda.cuLaunchKernel.argtypes = [
            c_vp,
            ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
            ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
            ctypes.c_uint, c_vp,
            ctypes.POINTER(c_vp), c_vp,
        ]
        self.cuda.cuLaunchKernel.restype = c_int

        # Compile .cu source for active GPU compute capability
        src = cu_path.read_bytes()
        prog = c_vp()
        rc = self.nvrtc.nvrtcCreateProgram(ctypes.byref(prog), src, cu_path.name.encode("utf-8"), 0, None, None)
        if rc != 0:
            raise RuntimeError(f"nvrtcCreateProgram failed: {rc}")

        major, minor = torch.cuda.get_device_capability()
        opts = [
            f"--gpu-architecture=compute_{major}{minor}".encode("utf-8"),
            b"--use_fast_math",
            b"--std=c++17",
        ]
        opt_arr = (c_char_p * len(opts))(*opts)
        rc = self.nvrtc.nvrtcCompileProgram(prog, len(opts), opt_arr)

        log_sz = c_size_t()
        self.nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(log_sz))
        log_txt = ""
        if log_sz.value > 1:
            buf = ctypes.create_string_buffer(log_sz.value)
            self.nvrtc.nvrtcGetProgramLog(prog, buf)
            log_txt = buf.value.decode("utf-8", errors="ignore")
        if rc != 0:
            self.nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
            raise RuntimeError(f"NVRTC compilation failed (code={rc}):\n{log_txt}")

        ptx_sz = c_size_t()
        self.nvrtc.nvrtcGetPTXSize(prog, ctypes.byref(ptx_sz))
        ptx_buf = ctypes.create_string_buffer(ptx_sz.value)
        self.nvrtc.nvrtcGetPTX(prog, ptx_buf)
        self.nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
        self.ptx_bytes = ptx_buf.raw

        self.module = c_vp()
        rc = self.cuda.cuModuleLoadData(ctypes.byref(self.module), ptx_buf)
        if rc != 0:
            raise RuntimeError(f"cuModuleLoadData failed: {rc}")

        self._funcs: Dict[str, ctypes.c_void_p] = {}
        self.compile_log = log_txt
        self.arch = f"sm_{major}{minor}"

    def get_func(self, name: str) -> ctypes.c_void_p:
        if name not in self._funcs:
            fn = ctypes.c_void_p()
            rc = self.cuda.cuModuleGetFunction(ctypes.byref(fn), self.module, name.encode("utf-8"))
            if rc != 0:
                raise RuntimeError(f"cuModuleGetFunction({name}) failed: {rc}")
            self._funcs[name] = fn
        return self._funcs[name]

    def launch(self, name: str, grid, block, args, shared_mem: int = 0):
        fn = self.get_func(name)
        gx, gy, gz = (grid[0], grid[1] if len(grid) > 1 else 1, grid[2] if len(grid) > 2 else 1)
        bx, by, bz = (block[0], block[1] if len(block) > 1 else 1, block[2] if len(block) > 2 else 1)
        c_args = (ctypes.c_void_p * len(args))(*[ctypes.cast(ctypes.byref(a), ctypes.c_void_p) for a in args])
        stream = ctypes.c_void_p(int(torch.cuda.current_stream().cuda_stream))
        rc = self.cuda.cuLaunchKernel(
            fn, gx, gy, gz, bx, by, bz, shared_mem, stream, c_args, None
        )
        if rc != 0:
            raise RuntimeError(f"cuLaunchKernel({name}) failed: {rc}")


_CACHED_MOD: _NVRTCModule | None = None


def get_flash_eml_module() -> _NVRTCModule:
    global _CACHED_MOD
    if _CACHED_MOD is None:
        cu_path = pathlib.Path(__file__).resolve().parent / "flash_eml_kernels.cu"
        _CACHED_MOD = _NVRTCModule(cu_path)
    return _CACHED_MOD
