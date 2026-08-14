"""V5 kernel lab: RMSNorm in eager PyTorch, torch.compile, and Triton.

This module is optional. Importing it gives a clear error when PyTorch is absent;
the scheduler and cache package do not depend on it.
"""
from functools import lru_cache
from typing import Callable, Tuple

try:
    import torch
except ImportError as exc:  # pragma: no cover - depends on optional environment
    raise ImportError("V5 requires PyTorch: install with `pip install -e '.[gpu]'`") from exc

try:  # Triton supports Linux/NVIDIA environments, not the current macOS host.
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:  # pragma: no cover - depends on optional environment
    triton = None
    tl = None
    _HAS_TRITON = False


def rms_norm_pytorch(x: "torch.Tensor", weight: "torch.Tensor", eps: float = 1e-6) -> "torch.Tensor":
    """Numerically stable RMSNorm; accumulation is always float32."""
    variance = x.float().pow(2).mean(dim=-1, keepdim=True)
    normalized = x.float() * torch.rsqrt(variance + eps)
    return (normalized * weight.float()).to(x.dtype)


@lru_cache(maxsize=1)
def compiled_rms_norm() -> Callable:
    if not hasattr(torch, "compile"):
        raise RuntimeError("torch.compile is unavailable in this PyTorch build")
    return torch.compile(rms_norm_pytorch)


def triton_available() -> bool:
    return _HAS_TRITON and torch.cuda.is_available()


if _HAS_TRITON:  # pragma: no cover - requires Triton + CUDA
    @triton.jit
    def _rms_norm_kernel(x_ptr, w_ptr, out_ptr, width: tl.constexpr, eps: tl.constexpr, BLOCK: tl.constexpr):
        row = tl.program_id(0)
        offsets = tl.arange(0, BLOCK)
        mask = offsets < width
        x = tl.load(x_ptr + row * width + offsets, mask=mask, other=0.0).to(tl.float32)
        variance = tl.sum(x * x, axis=0) / width
        inv_rms = tl.rsqrt(variance + eps)
        weight = tl.load(w_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
        tl.store(out_ptr + row * width + offsets, x * inv_rms * weight, mask=mask)


def _triton_impl() -> Callable:
    if not _HAS_TRITON:
        raise RuntimeError("Triton is not installed; install the `triton` extra on Linux")

    def launch(x: "torch.Tensor", weight: "torch.Tensor", eps: float = 1e-6) -> "torch.Tensor":
        if not x.is_cuda or not weight.is_cuda:
            raise ValueError("Triton RMSNorm requires CUDA tensors")
        if x.shape[-1] != weight.numel():
            raise ValueError("weight width must match the final x dimension")
        if not x.is_contiguous() or not weight.is_contiguous():
            raise ValueError("Triton RMSNorm expects contiguous tensors")
        width = x.shape[-1]
        if width > 65_536:
            raise ValueError("width exceeds this educational kernel's block limit")
        rows = x.numel() // width
        output = torch.empty_like(x)
        block = triton.next_power_of_2(width)
        _rms_norm_kernel[(rows,)](x, weight, output, width=width, eps=eps, BLOCK=block)
        return output

    return launch


@lru_cache(maxsize=1)
def _cached_triton_impl() -> Callable:
    return _triton_impl()


def rms_norm_triton(x: "torch.Tensor", weight: "torch.Tensor", eps: float = 1e-6) -> "torch.Tensor":
    if not triton_available():
        raise RuntimeError("Triton RMSNorm requires Triton and a CUDA device")
    return _cached_triton_impl()(x, weight, eps)


def validate_rms_norm(rows: int = 32, width: int = 1024, dtype_name: str = "float16") -> dict:
    """Compare every locally available implementation against float32 eager."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = getattr(torch, dtype_name)
    if device == "cpu" and dtype == torch.float16:
        dtype = torch.float32
    torch.manual_seed(7)
    x = torch.randn(rows, width, device=device, dtype=dtype)
    weight = torch.randn(width, device=device, dtype=dtype)
    reference = rms_norm_pytorch(x.float(), weight.float())
    eager = rms_norm_pytorch(x, weight).float()
    results = {
        "device": device,
        "dtype": str(dtype),
        "eager_max_abs_error": (eager - reference).abs().max().item(),
    }
    if triton_available():
        actual = rms_norm_triton(x, weight).float()
        results["triton_max_abs_error"] = (actual - reference).abs().max().item()
    return results
