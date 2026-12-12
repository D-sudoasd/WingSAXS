"""Unified GPU + multi-core CPU compute engine for WingSAXS.

This module implements the cross-project SAXS compute contract:

- ``SAXS_COMPUTE_BACKEND=auto|gpu|cuda|opencl|cpu`` (default ``auto``)
- ``SAXS_GPU_DEVICE=auto|<platform>:<device>|<cuda_idx>|<name_substr>`` (default ``auto``)
- ``SAXS_WORKERS=auto|<int>`` (default ``auto``)

Design invariants
-----------------
1. **Stdlib-only at import time**: importing ``butterfly_saxs.compute`` must never
   import ``numpy``, ``scipy``, ``pyopencl``, ``cupy``, ``torch``, ``pyFAI``, or
   ``psutil`` so ``bsaxs --help``, ``bsaxs describe``, and ``bsaxs doctor`` stay
   fast and dependency-free.
2. **Discrete GPU priority**: discrete NVIDIA GPUs (RTX / GTX / GeForce / Quadro /
   Tesla / Blackwell ``sm_120``) always outrank integrated GPUs such as 1–2 CU
   AMD/Intel display GPUs regardless of reported shared system memory size.
   Under ``device="auto"``, low-CU integrated GPUs are never auto-selected.
3. **Architecture-agnostic GPU compatibility**: backend probe order is
   ``cupy`` -> ``torch.cuda`` (with live kernel smoke-test catching architecture
   mismatch) -> ``pyopencl`` (NVIDIA driver JIT compiles at runtime for the
   installed device without static arch rebuilds) -> ``numpy`` CPU fallback.
   Unavailable or incompatible GPUs fall back gracefully without crashing.
4. **Scientific parity & honest execution telemetry**: all GPU kernels accumulate
   sums in float64 (when supported) with exact bin-edge parity against the NumPy
   reference paths, never invent masked pixels or alter scientific semantics, and
   record their actual runtime backend (reporting ``"cpu"`` whenever zero GPU
   kernels executed).
"""

from __future__ import annotations

import ast
from collections import OrderedDict
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass
import importlib.util
import math
import os
from pathlib import Path
import platform
import re
import sys
import threading
import time
from typing import Any
import warnings
import weakref


ENV_COMPUTE_BACKEND = "SAXS_COMPUTE_BACKEND"
ENV_GPU_DEVICE = "SAXS_GPU_DEVICE"
ENV_WORKERS = "SAXS_WORKERS"
ENV_GPU_MIN_PIXELS = "SAXS_GPU_MIN_PIXELS"

VALID_COMPUTE_BACKENDS: tuple[str, ...] = ("auto", "gpu", "cuda", "opencl", "cpu")
DEFAULT_GPU_MIN_PIXELS = 131_072  # 256x512 / ~362x362 pixels

_BLAS_THREAD_ENV_KEYS: tuple[str, ...] = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "BLIS_NUM_THREADS",
)

# Device classification tokens (case-insensitive)
_DISCRETE_NVIDIA_TOKENS: tuple[str, ...] = (
    "nvidia",
    "geforce",
    "rtx",
    "gtx",
    "quadro",
    "tesla",
    "titan",
    "blackwell",
    "ampere",
    "hopper",
    "ada",
    "l40",
    "a100",
    "h100",
    "h200",
    "b100",
    "b200",
    "5060",
    "5070",
    "5080",
    "5090",
    "4060",
    "4070",
    "4080",
    "4090",
    "3060",
    "3070",
    "3080",
    "3090",
    "1070",
    "1080",
)

_INTEGRATED_GPU_TOKENS: tuple[str, ...] = (
    "gfx1036",
    "gfx1035",
    "gfx1103",
    "gfx90c",
    "gfx902",
    "radeon(tm) graphics",
    "amd radeon graphics",
    "amd radeon(tm) graphics",
    "radeon vega",
    "intel(r) uhd",
    "intel uhd",
    "intel(r) iris",
    "intel iris",
    "intel(r) hd graphics",
    "intel hd graphics",
    "llvmpipe",
    "microsoft basic",
    "swiftshader",
    "apple m",
)

_DISCRETE_AMD_INTEL_TOKENS: tuple[str, ...] = (
    "radeon rx",
    "radeon pro",
    "instinct",
    "firepro",
    "arc a",
    "arc b",
    "arc pro",
)

_PLATFORM_DEVICE_RE = re.compile(r"^\s*(\d+)\s*:\s*(\d+)\s*$")
_INT_RE = re.compile(r"^\s*\d+\s*$")


@dataclass(frozen=True)
class GPUDeviceInfo:
    """Normalized descriptor for one probed GPU or OpenCL device."""

    backend: str
    name: str
    vendor: str
    platform_name: str
    platform_index: int
    device_index: int
    compute_units: int
    memory_mb: int
    fp64: bool
    device_type: str = "GPU"
    is_discrete: bool = False
    is_integrated: bool = False
    is_nvidia: bool = False
    compute_capability: tuple[int, int] | None = None
    driver_version: str = ""

    @property
    def selector(self) -> str:
        if self.backend == "opencl":
            return f"{self.platform_index}:{self.device_index}"
        return str(self.device_index)

    @property
    def rank_score(self) -> tuple[int, int, int, int, int, int]:
        return score_gpu_device(self)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["selector"] = self.selector
        payload["rank_score"] = list(self.rank_score)
        if self.compute_capability is not None:
            payload["compute_capability"] = list(self.compute_capability)
        return payload


@dataclass(frozen=True)
class ComputeCapabilities:
    """Cached, thread-safe snapshot of CPU and GPU capabilities."""

    physical_cores: int
    logical_cores: int
    cpu_model: str
    recommended_workers: int
    cupy_available: bool
    cupy_usable: bool
    cupy_version: str | None
    cupy_error: str | None
    cupy_devices: tuple[GPUDeviceInfo, ...]
    torch_available: bool
    torch_cuda_available: bool
    torch_cuda_usable: bool
    torch_version: str | None
    torch_cuda_version: str | None
    torch_arch_list: tuple[str, ...]
    torch_error: str | None
    torch_devices: tuple[GPUDeviceInfo, ...]
    pyopencl_available: bool
    pyopencl_version: str | None
    pyopencl_error: str | None
    opencl_devices: tuple[GPUDeviceInfo, ...]
    selected_opencl_device: GPUDeviceInfo | None
    rejected_igpu_devices: tuple[GPUDeviceInfo, ...]
    pyfai_available: bool
    pyfai_version: str | None
    pyfai_opencl_available: bool
    preferred_backend: str
    blackwell_sm120_ready: bool
    blackwell_readiness_notes: tuple[str, ...]
    total_ram_mb: int = 0
    available_ram_mb: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "cpu": {
                "physical_cores": self.physical_cores,
                "logical_cores": self.logical_cores,
                "model": self.cpu_model,
                "recommended_workers": self.recommended_workers,
                "total_ram_mb": self.total_ram_mb,
                "available_ram_mb": self.available_ram_mb,
            },
            "cuda": {
                "cupy_available": self.cupy_available,
                "cupy_usable": self.cupy_usable,
                "cupy_version": self.cupy_version,
                "cupy_error": self.cupy_error,
                "cupy_devices": [d.to_dict() for d in self.cupy_devices],
                "torch_available": self.torch_available,
                "torch_cuda_available": self.torch_cuda_available,
                "torch_cuda_usable": self.torch_cuda_usable,
                "torch_version": self.torch_version,
                "torch_cuda_version": self.torch_cuda_version,
                "torch_arch_list": list(self.torch_arch_list),
                "torch_error": self.torch_error,
                "torch_devices": [d.to_dict() for d in self.torch_devices],
            },
            "opencl": {
                "available": self.pyopencl_available,
                "version": self.pyopencl_version,
                "error": self.pyopencl_error,
                "devices": [d.to_dict() for d in self.opencl_devices],
                "selected_device": (
                    None
                    if self.selected_opencl_device is None
                    else self.selected_opencl_device.to_dict()
                ),
                "rejected_igpu_devices": [d.to_dict() for d in self.rejected_igpu_devices],
            },
            "pyfai": {
                "available": self.pyfai_available,
                "version": self.pyfai_version,
                "opencl_available": self.pyfai_opencl_available,
            },
            "preferred_backend": self.preferred_backend,
            "blackwell_sm120_ready": self.blackwell_sm120_ready,
            "blackwell_readiness_notes": list(self.blackwell_readiness_notes),
        }


@dataclass(frozen=True)
class ComputePolicy:
    """Resolved runtime compute policy for one execution context."""

    requested_backend: str
    effective_backend: str
    device_spec: str
    selected_device: GPUDeviceInfo | None
    workers: int
    min_pixels: int
    fallback_reason: str | None = None

    @property
    def uses_gpu(self) -> bool:
        return self.effective_backend in {"cupy", "torch_cuda", "opencl"}

    def to_dict(self) -> dict[str, Any]:
        return {
            "requested_backend": self.requested_backend,
            "effective_backend": self.effective_backend,
            "uses_gpu": self.uses_gpu,
            "device_spec": self.device_spec,
            "selected_device": (
                None if self.selected_device is None else self.selected_device.to_dict()
            ),
            "workers": self.workers,
            "min_pixels": self.min_pixels,
            "fallback_reason": self.fallback_reason,
        }


_CAPABILITY_LOCK = threading.RLock()
_CACHED_CAPABILITIES: ComputeCapabilities | None = None
_THREAD_POLICY = threading.local()
_THREAD_TRACKERS = threading.local()
_GPU_BACKENDS = frozenset({"opencl", "cupy", "torch_cuda"})
_NON_FALLBACK_ERRORS = (ValueError, TypeError, KeyError, IndexError, FileNotFoundError)
_OOM_ERROR_RE = re.compile(
    r"(?:out[\s_-]*of[\s_-]*memory"
    r"|outofmemory"
    r"|cuda_error_out_of_memory"
    r"|cudaerrormemoryallocation"
    r"|cl_mem_object_allocation_failure"
    r"|cl_out_of_host_memory"
    r"|cl_out_of_resources"
    r"|(?<![\w-])oom(?![\w-]))",
    re.IGNORECASE,
)
_NON_OOM_TOKEN_RE = re.compile(r"\bnon[-\s_]*oom\b", re.IGNORECASE)


def _is_explicit_gpu_request(policy: ComputePolicy) -> bool:
    """Return True when caller explicitly pinned a CUDA/OpenCL backend or GPU device."""

    if policy.requested_backend == "cpu":
        return False
    dev = str(policy.device_spec or "auto").strip().lower()
    return policy.requested_backend in {"cuda", "opencl"} or dev != "auto"


def _is_oom_error(exc: BaseException) -> bool:
    """Return True if *exc* (or its cause/context chain) indicates memory/resource exhaustion."""

    seen: set[int] = set()
    cur: BaseException | None = exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        if isinstance(cur, MemoryError):
            return True
        cls_name = _NON_OOM_TOKEN_RE.sub(" ", type(cur).__name__)
        msg = _NON_OOM_TOKEN_RE.sub(" ", str(cur))
        if _OOM_ERROR_RE.search(cls_name) or _OOM_ERROR_RE.search(msg):
            return True
        cur = cur.__cause__ if cur.__cause__ is not None else cur.__context__
    return False


def _should_propagate_gpu_error(policy: ComputePolicy, exc: BaseException) -> bool:
    """Return True when a non-OOM GPU runtime error must surface rather than degrade to CPU."""

    return _is_explicit_gpu_request(policy) and not _is_oom_error(exc)
_DEFAULT_RAM_MB_PER_WORKER = 512
_DEFAULT_VRAM_MB_PER_WORKER = 512
_PYFAI_AI_LOCKS_GUARD = threading.RLock()
_PYFAI_AI_LOCKS: weakref.WeakKeyDictionary[Any, threading.RLock] = weakref.WeakKeyDictionary()
_PYFAI_AI_FALLBACK_LOCK = threading.RLock()
_CUPY_KERNEL_LOCK = threading.RLock()
_CUPY_SEGMENTED_SUM_KERNEL: Any = None


def _get_cupy_segmented_sum_kernel(cp: Any) -> Any:
    """Return a cached deterministic per-segment FP64 reduction CUDA kernel.

    Avoids both atomic non-determinism and CUB ``cumsum`` decoupled-lookback
    non-determinism / catastrophic prefix-sum cancellation.
    """
    global _CUPY_SEGMENTED_SUM_KERNEL
    with _CUPY_KERNEL_LOCK:
        if _CUPY_SEGMENTED_SUM_KERNEL is None:
            _CUPY_SEGMENTED_SUM_KERNEL = cp.RawKernel(
                r"""
                extern "C" __global__ void segmented_sum_f64(
                    const double* __restrict__ sorted_vals,
                    const long long* __restrict__ start_idx,
                    const long long* __restrict__ end_idx,
                    double* __restrict__ out_sums,
                    long long n_segs
                ) {
                    long long tid = (long long)blockDim.x * (long long)blockIdx.x
                                    + (long long)threadIdx.x;
                    if (tid >= n_segs) return;
                    long long s = start_idx[tid];
                    long long e = end_idx[tid];
                    double acc = 0.0;
                    for (long long i = s; i <= e; ++i) {
                        acc += sorted_vals[i];
                    }
                    out_sums[tid] = acc;
                }
                """,
                "segmented_sum_f64",
            )
        return _CUPY_SEGMENTED_SUM_KERNEL


def _get_pyfai_integrator_lock(ai: Any) -> threading.RLock:
    """Return a per-integrator re-entrant lock serializing pyFAI OpenCL/CSR state."""
    with _PYFAI_AI_LOCKS_GUARD:
        try:
            lock = _PYFAI_AI_LOCKS.get(ai)
            if lock is None:
                lock = threading.RLock()
                _PYFAI_AI_LOCKS[ai] = lock
            return lock
        except TypeError:
            return _PYFAI_AI_FALLBACK_LOCK


def _is_bool_scalar(value: Any) -> bool:
    return isinstance(value, bool) or type(value).__name__ == "bool_"


def _validate_finite_float(
    name: str,
    value: Any,
    *,
    min_value: float | None = None,
    strict_min: bool = False,
) -> float:
    if _is_bool_scalar(value):
        raise ValueError(f"{name} must be a finite number, not bool")
    try:
        out = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a finite number; got {value!r}") from exc
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite; got {value!r}")
    if min_value is not None:
        if (strict_min and out <= min_value) or (not strict_min and out < min_value):
            op = ">" if strict_min else ">="
            raise ValueError(f"{name} must be {op} {min_value:g}; got {value!r}")
    return out


def _validate_positive_int(name: str, value: Any, *, min_value: int = 1) -> int:
    if _is_bool_scalar(value):
        raise ValueError(f"{name} must be an integer >= {min_value}, not bool")
    if isinstance(value, float):
        if not math.isfinite(value) or not value.is_integer():
            raise ValueError(f"{name} must be an integer >= {min_value}; got {value!r}")
        out = int(value)
    else:
        try:
            out = int(value)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"{name} must be an integer >= {min_value}; got {value!r}") from exc
    if out < min_value:
        raise ValueError(f"{name} must be >= {min_value}; got {value!r}")
    return out


def _validate_q_bounds(
    q_min: Any,
    q_max: Any,
    *,
    allow_equal: bool = True,
) -> tuple[float, float]:
    lo = _validate_finite_float("q_min", q_min)
    hi = _validate_finite_float("q_max", q_max)
    if (allow_equal and lo > hi) or (not allow_equal and lo >= hi):
        cmp_text = "<=" if allow_equal else "<"
        raise ValueError(f"q_min ({lo:g}) must be {cmp_text} q_max ({hi:g})")
    return lo, hi


def _current_requested_backend(
    backend: str | None = None,
    *,
    env: Mapping[str, str] | None = None,
) -> str:
    """Resolve the normalized requested backend without triggering hardware probes."""

    source_env = os.environ if env is None else env
    raw_backend = (
        backend
        if backend is not None
        else getattr(_THREAD_POLICY, "backend", None)
        or source_env.get(ENV_COMPUTE_BACKEND, "auto")
    )
    return normalize_compute_backend(raw_backend)


class ComputeExecutionTracker:
    """Thread-safe recorder for actual runtime GPU vs CPU kernel executions.

    Invariant
    ---------
    If ``gpu_ops_executed == 0``, :meth:`summary` ALWAYS reports
    ``actual_backend == "cpu"`` and ``gpu_device is None`` regardless of what
    backend was requested or probed.
    """

    def __init__(
        self,
        *,
        requested_backend: str | None = None,
        workers_used: int = 1,
    ) -> None:
        self._lock = threading.Lock()
        self.requested_backend = _current_requested_backend(requested_backend)
        self.workers_used = max(1, int(workers_used))
        self._gpu_ops_executed = 0
        self._cpu_ops_executed = 0
        self._backend_counts: dict[str, int] = {}
        self._gpu_devices: list[str] = []
        self._fallback_reasons: list[str] = []

    def set_workers_used(self, workers: int) -> None:
        with self._lock:
            self.workers_used = max(1, int(workers))

    def record(
        self,
        op_name: str,
        *,
        actual_backend: str,
        requested_backend: str | None = None,
        device_name: str | None = None,
        fallback_reason: str | None = None,
        n_pixels: int | None = None,
    ) -> None:
        """Record one completed compute operation's actual runtime execution."""

        del op_name, n_pixels
        backend_tok = str(actual_backend or "cpu").strip().lower()
        is_gpu = backend_tok in _GPU_BACKENDS
        eff_backend = backend_tok if is_gpu else "cpu"
        with self._lock:
            if requested_backend is not None and not self.requested_backend:
                self.requested_backend = normalize_compute_backend(requested_backend)
            if is_gpu:
                self._gpu_ops_executed += 1
                self._backend_counts[eff_backend] = self._backend_counts.get(eff_backend, 0) + 1
                if device_name:
                    dev_str = str(device_name).strip()
                    if dev_str and dev_str not in self._gpu_devices:
                        self._gpu_devices.append(dev_str)
            else:
                self._cpu_ops_executed += 1
                self._backend_counts["cpu"] = self._backend_counts.get("cpu", 0) + 1
            if fallback_reason:
                reason_str = str(fallback_reason).strip()
                if reason_str and reason_str not in self._fallback_reasons:
                    self._fallback_reasons.append(reason_str)

    def _merge_unlocked(self, other: ComputeExecutionTracker | Mapping[str, Any]) -> None:
        if isinstance(other, ComputeExecutionTracker):
            if other is self:
                return
            with other._lock:
                gpu_ops = int(other._gpu_ops_executed)
                cpu_ops = int(other._cpu_ops_executed)
                b_counts = dict(other._backend_counts)
                devices = list(other._gpu_devices) if gpu_ops > 0 else []
                reasons = list(other._fallback_reasons)
        elif isinstance(other, Mapping):
            gpu_ops = max(0, int(other.get("gpu_ops_executed", 0) or 0))
            cpu_ops = max(0, int(other.get("cpu_ops_executed", 0) or 0))
            b_counts = {}
            raw_actual = str(other.get("actual_backend", "cpu") or "cpu").strip().lower()
            if gpu_ops > 0 and raw_actual in _GPU_BACKENDS:
                b_counts[raw_actual] = gpu_ops
            elif gpu_ops > 0:
                b_counts["opencl"] = gpu_ops
            if cpu_ops > 0:
                b_counts["cpu"] = cpu_ops
            raw_dev = other.get("gpu_device")
            devices = []
            if gpu_ops > 0 and isinstance(raw_dev, str) and raw_dev.strip():
                for part in raw_dev.split(","):
                    tok = part.strip()
                    if tok and tok not in devices:
                        devices.append(tok)
            raw_reasons = other.get("fallback_reasons") or ()
            reasons = [str(r).strip() for r in raw_reasons if str(r).strip()]
        else:
            return

        self._gpu_ops_executed += gpu_ops
        self._cpu_ops_executed += cpu_ops
        for key, count in b_counts.items():
            if count > 0:
                self._backend_counts[key] = self._backend_counts.get(key, 0) + int(count)
        for dev in devices:
            if dev not in self._gpu_devices:
                self._gpu_devices.append(dev)
        for reason in reasons:
            if reason not in self._fallback_reasons:
                self._fallback_reasons.append(reason)

    def merge(
        self,
        other: ComputeExecutionTracker | Mapping[str, Any] | None,
        *,
        propagate: bool = False,
    ) -> None:
        """Aggregate another tracker or serialized ``summary()`` dict into this tracker."""

        if other is None:
            return
        with self._lock:
            self._merge_unlocked(other)
        if propagate:
            stack = getattr(_THREAD_TRACKERS, "stack", None)
            if stack:
                for parent in list(stack):
                    if parent is not self and parent is not other:
                        parent.merge(other, propagate=False)

    def summary(
        self,
        *,
        workers_used: int | None = None,
        requested_backend: str | None = None,
    ) -> dict[str, Any]:
        """Return an honest JSON-safe execution summary.

        Whenever ``gpu_ops_executed == 0``, ``actual_backend`` is strictly
        ``"cpu"`` and ``gpu_device`` is ``None``.
        """

        with self._lock:
            req = (
                normalize_compute_backend(requested_backend)
                if requested_backend is not None
                else self.requested_backend
            )
            eff_workers = self.workers_used if workers_used is None else max(1, int(workers_used))
            gpu_ops = int(self._gpu_ops_executed)
            cpu_ops = int(self._cpu_ops_executed)
            if gpu_ops <= 0:
                actual_backend = "cpu"
                gpu_device: str | None = None
            else:
                gpu_items = [
                    (bk, cnt)
                    for bk, cnt in self._backend_counts.items()
                    if bk in _GPU_BACKENDS and cnt > 0
                ]
                actual_backend = (
                    max(gpu_items, key=lambda item: item[1])[0] if gpu_items else "opencl"
                )
                gpu_device = ", ".join(self._gpu_devices) if self._gpu_devices else None
            return {
                "requested_backend": req,
                "actual_backend": actual_backend,
                "gpu_device": gpu_device,
                "gpu_ops_executed": gpu_ops,
                "cpu_ops_executed": cpu_ops,
                "fallback_reasons": list(self._fallback_reasons),
                "workers_used": int(eff_workers),
            }


def record_compute_execution(
    op_name: str,
    *,
    actual_backend: str,
    requested_backend: str | None = None,
    device_name: str | None = None,
    fallback_reason: str | None = None,
    n_pixels: int | None = None,
) -> None:
    """Record one kernel execution into all active trackers on the current thread."""

    stack = getattr(_THREAD_TRACKERS, "stack", None)
    if not stack:
        return
    for tracker in tuple(stack):
        tracker.record(
            op_name,
            actual_backend=actual_backend,
            requested_backend=requested_backend,
            device_name=device_name,
            fallback_reason=fallback_reason,
            n_pixels=n_pixels,
        )


@contextmanager
def track_compute_execution(
    *,
    requested_backend: str | None = None,
    workers_used: int = 1,
) -> Iterator[ComputeExecutionTracker]:
    """Context manager tracking every actual GPU/CPU kernel execution in scope."""

    tracker = ComputeExecutionTracker(
        requested_backend=requested_backend,
        workers_used=workers_used,
    )
    stack = getattr(_THREAD_TRACKERS, "stack", None)
    if stack is None:
        stack = []
        _THREAD_TRACKERS.stack = stack
    stack.append(tracker)
    try:
        yield tracker
    finally:
        if stack and stack[-1] is tracker:
            stack.pop()
        elif tracker in stack:
            stack.remove(tracker)


def normalize_compute_backend(value: str | None) -> str:
    """Validate and normalize a compute backend selector."""

    if value is None or not str(value).strip():
        return "auto"
    token = str(value).strip().lower().replace("-", "_")
    aliases = {
        "auto": "auto",
        "gpu": "gpu",
        "cuda": "cuda",
        "cupy": "cuda",
        "torch": "cuda",
        "opencl": "opencl",
        "ocl": "opencl",
        "cpu": "cpu",
        "numpy": "cpu",
        "none": "cpu",
    }
    normalized = aliases.get(token)
    if normalized is None:
        allowed = ", ".join(VALID_COMPUTE_BACKENDS)
        raise ValueError(
            f"invalid compute backend {value!r}; expected one of: {allowed}"
        )
    return normalized


def classify_gpu_device(
    name: str,
    *,
    vendor: str = "",
    platform_name: str = "",
    compute_units: int = 0,
    device_type: str = "GPU",
    vendor_id: int | None = None,
    host_unified_memory: bool | None = None,
) -> tuple[bool, bool, bool]:
    """Return ``(is_discrete, is_integrated, is_nvidia)`` for a device descriptor."""

    name_l = str(name or "").strip().lower()
    vendor_l = str(vendor or "").strip().lower()
    plat_l = str(platform_name or "").strip().lower()
    dtype_l = str(device_type or "GPU").strip().upper()
    combined = f"{name_l} {vendor_l} {plat_l}"

    is_gpu = "GPU" in dtype_l
    if not is_gpu:
        return False, False, False

    is_nvidia = (
        vendor_id == 0x10DE
        or "nvidia" in vendor_l
        or "nvidia" in plat_l
        or any(tok in name_l for tok in _DISCRETE_NVIDIA_TOKENS)
    )
    if is_nvidia and "tegra" not in name_l:
        return True, False, True

    if any(tok in combined for tok in _INTEGRATED_GPU_TOKENS):
        return False, True, False

    if host_unified_memory is True and not any(tok in name_l for tok in _DISCRETE_AMD_INTEL_TOKENS):
        return False, True, False

    if any(tok in name_l for tok in _DISCRETE_AMD_INTEL_TOKENS):
        if compute_units <= 0 or compute_units >= 4:
            return True, False, False

    # AMD/Intel OpenCL GPU with <= 2 compute units is an integrated display iGPU,
    # never a discrete compute accelerator.
    if compute_units > 0 and compute_units <= 2 and (
        "amd" in combined or "advanced micro devices" in combined or "intel" in combined
    ):
        return False, True, False

    if "intel" in vendor_l and compute_units <= 8:
        return False, True, False

    # Unknown GPU with substantial compute units (>= 8) is treated as discrete.
    if compute_units >= 8:
        return True, False, is_nvidia
    return False, False, is_nvidia


def score_gpu_device(device: GPUDeviceInfo) -> tuple[int, int, int, int, int, int]:
    """Deterministic hardware priority tuple (higher is better).

    Discrete NVIDIA GPUs strictly outrank discrete non-NVIDIA GPUs, which
    strictly outrank unknown/integrated GPUs.  Shared system memory on an
    integrated GPU can NEVER outweigh the discrete tier or compute-unit count.
    """

    is_gpu = 1 if "GPU" in str(device.device_type).upper() else 0
    if device.is_discrete:
        tier = 2
    elif device.is_integrated:
        tier = 0
    else:
        tier = 1
    nvidia_discrete = 1 if (device.is_nvidia and device.is_discrete) else 0
    fp64_score = 1 if device.fp64 else 0
    cu_score = max(0, int(device.compute_units))
    mem_score = max(0, int(device.memory_mb))
    return (is_gpu, tier, nvidia_discrete, fp64_score, cu_score, mem_score)


def rank_gpu_devices(devices: Sequence[GPUDeviceInfo]) -> list[GPUDeviceInfo]:
    """Return devices sorted from highest to lowest compute priority."""

    return sorted(
        devices,
        key=lambda d: (
            score_gpu_device(d),
            -int(d.platform_index),
            -int(d.device_index),
        ),
        reverse=True,
    )


def select_gpu_device(
    devices: Sequence[GPUDeviceInfo],
    device_spec: str | None = "auto",
    *,
    allow_integrated_auto: bool = False,
) -> GPUDeviceInfo | None:
    """Select one GPU device honoring ``SAXS_GPU_DEVICE`` syntax.

    Supported ``device_spec`` forms:
    - ``"auto"`` (or empty/``None``): highest-ranked non-integrated GPU
      (never selects 1-CU ``gfx1036`` unless ``allow_integrated_auto=True``).
    - ``"<platform>:<device>"``: exact OpenCL platform & device index match.
    - ``"<idx>"``: CUDA/OpenCL numeric ``device_index`` (or numeric model substring
      such as ``"5060"`` when ``idx >= 100``).
    - ``"<name_substr>"``: case-insensitive substring match against device name,
      vendor, or platform name (highest-ranked match wins).
    """

    if not devices:
        return None
    ranked = rank_gpu_devices(devices)
    spec = "auto" if device_spec is None or not str(device_spec).strip() else str(device_spec).strip()
    spec_lower = spec.lower()

    if spec_lower == "auto":
        for dev in ranked:
            if "GPU" not in dev.device_type.upper():
                continue
            if dev.is_integrated and not allow_integrated_auto:
                continue
            return dev
        return None

    m_pd = _PLATFORM_DEVICE_RE.match(spec)
    if m_pd is not None:
        plat_idx, dev_idx = int(m_pd.group(1)), int(m_pd.group(2))
        for dev in devices:
            if dev.platform_index == plat_idx and dev.device_index == dev_idx:
                return dev
        return None

    if ":" in spec:
        plat_part, dev_part = spec.rsplit(":", 1)
        plat_tok = plat_part.strip().lower()
        dev_tok = dev_part.strip()
        if ":" in plat_tok or not plat_tok or not dev_tok or not _INT_RE.match(dev_tok):
            return None
        target_dev = int(dev_tok)
        matches = [
            d
            for d in ranked
            if d.device_index == target_dev
            and (
                plat_tok in d.platform_name.lower()
                or plat_tok in d.name.lower()
                or plat_tok in d.vendor.lower()
                or (plat_tok == "nvidia cuda" and d.is_nvidia and "cuda" in d.platform_name.lower())
            )
        ]
        return matches[0] if matches else None

    if _INT_RE.match(spec):
        idx = int(spec)
        # Prefer exact device_index match among discrete GPUs first, then all.
        discrete_matches = [d for d in ranked if d.is_discrete and d.device_index == idx]
        if discrete_matches:
            return discrete_matches[0]
        all_matches = [d for d in ranked if d.device_index == idx]
        if all_matches:
            return all_matches[0]
        # Small integers denote explicit device indices and must not fall back
        # positionally to an unrelated iGPU or substring-match digits like "gfx1036".
        if idx < 100:
            return None
        # Fall through to substring match so numeric model tokens like "5060" or "1070" work!

    # Substring match across name / platform / vendor; pick highest-ranked hit.
    matches = [
        d
        for d in ranked
        if spec_lower in d.name.lower()
        or spec_lower in d.platform_name.lower()
        or spec_lower in d.vendor.lower()
    ]
    return matches[0] if matches else None


def _query_host_memory_mb() -> tuple[int, int]:
    """Query ``(total_ram_mb, available_ram_mb)`` dynamically without heavy top-level imports."""

    try:
        import psutil  # type: ignore[import-not-found]

        vm = psutil.virtual_memory()
        total_mb = int(vm.total) // (1024 * 1024)
        avail_mb = int(vm.available) // (1024 * 1024)
        return max(0, total_mb), max(0, avail_mb)
    except Exception:
        pass

    if os.name == "nt":
        try:
            import ctypes

            class _MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = _MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                total_mb = int(stat.ullTotalPhys) // (1024 * 1024)
                avail_mb = int(stat.ullAvailPhys) // (1024 * 1024)
                return max(0, total_mb), max(0, avail_mb)
        except Exception:
            pass

    if hasattr(os, "sysconf"):
        try:
            page_size = int(os.sysconf("SC_PAGE_SIZE"))
            phys_pages = int(os.sysconf("SC_PHYS_PAGES"))
            total_mb = (page_size * phys_pages) // (1024 * 1024)
            avail_mb = total_mb
            try:
                avail_pages = int(os.sysconf("SC_AVPHYS_PAGES"))
                avail_mb = (page_size * avail_pages) // (1024 * 1024)
            except Exception:
                pass
            return max(0, total_mb), max(0, avail_mb)
        except Exception:
            pass

    return 0, 0


def detect_cpu_topology() -> dict[str, Any]:
    """Detect physical/logical CPU counts, host RAM, and dynamic recommended workers."""

    logical = os.cpu_count() or 1
    physical: int | None = None
    try:
        import psutil  # type: ignore[import-not-found]

        physical = psutil.cpu_count(logical=False)
    except Exception:
        physical = None
    if physical is None or physical < 1:
        physical = max(1, logical // 2) if logical >= 4 else logical

    total_ram_mb, available_ram_mb = _query_host_memory_mb()
    # Size auto worker pool dynamically from physical cores and available host RAM
    # (leaving SMT/hyperthreads for OS/I/O/GPU dispatch and avoiding memory pressure).
    ram_budget_workers = (
        max(1, available_ram_mb // _DEFAULT_RAM_MB_PER_WORKER)
        if available_ram_mb > 0
        else int(physical)
    )
    recommended = max(1, min(int(physical), int(ram_budget_workers)))
    cpu_model = platform.processor() or platform.machine() or "unknown"
    return {
        "physical_cores": int(physical),
        "logical_cores": int(logical),
        "cpu_model": str(cpu_model),
        "total_ram_mb": int(total_ram_mb),
        "available_ram_mb": int(available_ram_mb),
        "recommended_workers": int(recommended),
    }


def resolve_workers(
    workers: int | str | None = "auto",
    *,
    n_tasks: int | None = None,
    allow_zero_auto: bool = True,
    env: Mapping[str, str] | None = None,
    gpu_memory_mb: int | None = None,
    per_worker_ram_mb: int = _DEFAULT_RAM_MB_PER_WORKER,
    per_worker_vram_mb: int = _DEFAULT_VRAM_MB_PER_WORKER,
) -> int:
    """Resolve worker count from explicit argument, ``SAXS_WORKERS``, or host resources.

    - Explicit integer ``workers >= 1`` (including ``workers=1``) is returned verbatim
      (optionally capped by ``n_tasks`` only when ``auto`` is requested).
    - ``"auto"`` or ``None`` (or ``0`` when ``allow_zero_auto=True``) checks
      ``SAXS_WORKERS`` and otherwise sizes dynamically from physical CPU cores,
      available host RAM, and optional queried GPU VRAM capacity.
    - Negative integers or invalid strings raise ``ValueError``.
    """

    source_env = os.environ if env is None else env
    raw: Any = workers

    if isinstance(raw, bool):
        raise ValueError("max_workers/workers must be a positive integer or 'auto'")

    is_auto = False
    if raw is None:
        is_auto = True
    elif isinstance(raw, str):
        token = raw.strip().lower()
        if token in {"", "auto"}:
            is_auto = True
        else:
            try:
                parsed = int(token)
            except ValueError as exc:
                raise ValueError(
                    f"max_workers/workers must be a positive integer or 'auto', got {raw!r}"
                ) from exc
            if parsed == 0 and allow_zero_auto:
                is_auto = True
            elif parsed < 1:
                raise ValueError(f"max_workers/workers must be >= 1 or 'auto', got {raw!r}")
            else:
                return int(parsed)
    elif isinstance(raw, int):
        if raw == 0 and allow_zero_auto:
            is_auto = True
        elif raw < 1:
            raise ValueError(f"max_workers/workers must be >= 1 or 'auto', got {raw!r}")
        else:
            return int(raw)
    else:
        try:
            # Handle numpy integer scalars without importing numpy
            if hasattr(raw, "__index__"):
                parsed_int = int(raw.__index__())
                if parsed_int == 0 and allow_zero_auto:
                    is_auto = True
                elif parsed_int < 1:
                    raise ValueError(f"max_workers/workers must be >= 1 or 'auto', got {raw!r}")
                else:
                    return parsed_int
            raise TypeError
        except (TypeError, ValueError) as exc:
            if isinstance(exc, ValueError):
                raise
            raise ValueError(
                f"max_workers/workers must be a positive integer or 'auto', got {raw!r}"
            ) from exc

    if is_auto:
        env_raw = str(source_env.get(ENV_WORKERS, "auto") or "auto").strip().lower()
        env_pinned = False
        if env_raw not in {"", "auto"}:
            try:
                env_val = int(env_raw)
            except ValueError:
                env_val = 0
            if env_val >= 1:
                chosen = env_val
                env_pinned = True
            else:
                topo = detect_cpu_topology()
                chosen = int(topo["physical_cores"])
                avail_ram = int(topo.get("available_ram_mb", 0) or 0)
                if avail_ram > 0 and per_worker_ram_mb > 0:
                    chosen = max(1, min(chosen, avail_ram // int(per_worker_ram_mb)))
        else:
            topo = detect_cpu_topology()
            chosen = int(topo["physical_cores"])
            avail_ram = int(topo.get("available_ram_mb", 0) or 0)
            if avail_ram > 0 and per_worker_ram_mb > 0:
                chosen = max(1, min(chosen, avail_ram // int(per_worker_ram_mb)))
        if (
            not env_pinned
            and gpu_memory_mb is not None
            and int(gpu_memory_mb) > 0
            and int(per_worker_vram_mb) > 0
        ):
            # Reserve 20% VRAM headroom for OS/driver allocations; size dynamically
            # from the queried device memory without hardcoding any GPU SKU capacity.
            usable_vram = int(int(gpu_memory_mb) * 0.8)
            vram_cap = max(1, usable_vram // int(per_worker_vram_mb))
            chosen = max(1, min(chosen, vram_cap))
        if n_tasks is not None and n_tasks >= 1:
            return max(1, min(chosen, int(n_tasks)))
        return max(1, chosen)

    return 1  # pragma: no cover - defensive


def apply_worker_blas_guard() -> dict[str, str]:
    """Clamp BLAS/OpenMP thread pools to 1 inside multiprocessing workers."""

    applied: dict[str, str] = {}
    for key in _BLAS_THREAD_ENV_KEYS:
        os.environ[key] = "1"
        applied[key] = "1"
    try:
        import threadpoolctl  # type: ignore[import-not-found]

        threadpoolctl.threadpool_limits(limits=1)
    except Exception:
        pass
    return applied


def worker_process_options() -> dict[str, Any]:
    """Use fresh interpreters without changing the embedding application's start method."""
    import multiprocessing

    # The parent may already have Qt, OpenMP or GPU driver threads. Forking
    # here could leave their locks owned by threads missing from the child.
    policy = resolve_compute_policy()
    caps = detect_compute_capabilities() if policy.requested_backend != "cpu" else None
    return {
        "mp_context": multiprocessing.get_context("spawn"),
        "initializer": worker_process_initializer,
        "initargs": (policy.requested_backend, policy.device_spec, caps),
    }


def worker_process_initializer(
    compute_backend: str | None = None,
    gpu_device: str | None = None,
    cached_capabilities: ComputeCapabilities | None = None,
) -> None:
    """Initialize BLAS limits and the compute policy in a spawned worker."""

    global _CACHED_CAPABILITIES
    apply_worker_blas_guard()
    if compute_backend is not None:
        os.environ[ENV_COMPUTE_BACKEND] = str(compute_backend)
    if gpu_device is not None:
        os.environ[ENV_GPU_DEVICE] = str(gpu_device)
    if cached_capabilities is not None:
        with _CAPABILITY_LOCK:
            _CACHED_CAPABILITIES = cached_capabilities


def _probe_cupy() -> tuple[bool, bool, str | None, str | None, tuple[GPUDeviceInfo, ...]]:
    try:
        import cupy as cp  # type: ignore[import-not-found]
    except Exception as exc:
        return False, False, None, f"{type(exc).__name__}: {exc}", ()

    version = str(getattr(cp, "__version__", "unknown"))
    try:
        if not cp.cuda.is_available():
            return True, False, version, "CUDA runtime unavailable", ()
        count = int(cp.cuda.runtime.getDeviceCount())
    except Exception as exc:
        return True, False, version, f"{type(exc).__name__}: {exc}", ()

    devices: list[GPUDeviceInfo] = []
    usable = False
    smoke_err: str | None = None
    for idx in range(count):
        try:
            props = cp.cuda.runtime.getDeviceProperties(idx)
            raw_name = props.get("name", f"CUDA:{idx}")
            name = raw_name.decode("utf-8", errors="replace") if isinstance(raw_name, bytes) else str(raw_name)
            major = int(props.get("major", 0))
            minor = int(props.get("minor", 0))
            cu = int(props.get("multiProcessorCount", 0))
            mem_mb = int(props.get("totalGlobalMem", 0)) // (1024 * 1024)
            is_disc, is_igpu, is_nv = classify_gpu_device(
                name, vendor="NVIDIA Corporation", platform_name="CUDA", compute_units=cu
            )
            devices.append(
                GPUDeviceInfo(
                    backend="cupy",
                    name=name,
                    vendor="NVIDIA Corporation",
                    platform_name="CUDA",
                    platform_index=0,
                    device_index=idx,
                    compute_units=cu,
                    memory_mb=mem_mb,
                    fp64=True,
                    device_type="GPU",
                    is_discrete=is_disc,
                    is_integrated=is_igpu,
                    is_nvidia=is_nv,
                    compute_capability=(major, minor),
                )
            )
        except Exception as exc:
            smoke_err = f"{type(exc).__name__}: {exc}"

    if devices:
        best = select_gpu_device(devices, "auto") or devices[0]
        try:
            with cp.cuda.Device(best.device_index):
                probe = cp.hypot(
                    cp.asarray([3.0], dtype=cp.float64),
                    cp.asarray([4.0], dtype=cp.float64),
                )
                val = float(cp.asnumpy(probe)[0])
                if math.isfinite(val) and abs(val - 5.0) < 1e-12:
                    usable = True
                else:
                    smoke_err = f"unexpected CuPy smoke-test result: {val!r}"
        except Exception as exc:
            smoke_err = f"CuPy kernel smoke-test failed: {type(exc).__name__}: {exc}"

    return True, usable, version, smoke_err, tuple(rank_gpu_devices(devices))


def _inspect_torch_cpu_only_fast() -> tuple[bool, str | None]:
    """Fast-path check for CPU-only PyTorch wheels without loading native DLLs.

    Returns ``(is_definitely_cpu_only, version_str)`` only when ``torch`` is not
    already loaded in ``sys.modules`` and ``torch/version.py`` explicitly sets
    ``cuda = None``.  CUDA-enabled installs proceed to full import + smoke-test.
    """

    if "torch" in sys.modules:
        return False, None
    try:
        spec = importlib.util.find_spec("torch")
    except Exception:
        return False, None
    if spec is None or not spec.origin:
        return False, None
    ver_path = Path(spec.origin).parent / "version.py"
    if not ver_path.is_file():
        return False, None
    try:
        tree = ast.parse(ver_path.read_text(encoding="utf-8", errors="ignore"))
    except Exception:
        return False, None
    parsed_version: str | None = None
    cuda_seen = False
    cuda_value: Any = object()
    for node in tree.body:
        target_name: str | None = None
        val_node: ast.AST | None = None
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            target_name = node.targets[0].id
            val_node = node.value
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            target_name = node.target.id
            val_node = node.value
        if target_name is None or val_node is None:
            continue
        if target_name == "__version__" and isinstance(val_node, ast.Constant) and isinstance(val_node.value, str):
            parsed_version = val_node.value
        elif target_name == "cuda" and isinstance(val_node, ast.Constant):
            cuda_seen = True
            cuda_value = val_node.value
    if cuda_seen and cuda_value is None and parsed_version:
        return True, parsed_version
    return False, None


def _probe_torch() -> tuple[
    bool,
    bool,
    bool,
    str | None,
    str | None,
    tuple[str, ...],
    str | None,
    tuple[GPUDeviceInfo, ...],
]:
    fast_cpu, fast_ver = _inspect_torch_cpu_only_fast()
    if fast_cpu:
        return True, False, False, fast_ver, None, (), "PyTorch built without CUDA", ()
    try:
        import torch  # type: ignore[import-not-found]
    except Exception as exc:
        return False, False, False, None, None, (), f"{type(exc).__name__}: {exc}", ()

    version = str(getattr(torch, "__version__", "unknown"))
    cuda_ver = getattr(getattr(torch, "version", None), "cuda", None)
    cuda_ver_str = None if cuda_ver is None else str(cuda_ver)
    try:
        arch_list = tuple(str(a) for a in torch.cuda.get_arch_list()) if hasattr(torch.cuda, "get_arch_list") else ()
    except Exception:
        arch_list = ()

    try:
        cuda_avail = bool(torch.cuda.is_available())
    except Exception as exc:
        return True, False, False, version, cuda_ver_str, arch_list, f"{type(exc).__name__}: {exc}", ()

    if not cuda_avail:
        reason = "PyTorch built without CUDA" if cuda_ver is None else "torch.cuda.is_available() is False"
        return True, False, False, version, cuda_ver_str, arch_list, reason, ()

    devices: list[GPUDeviceInfo] = []
    usable = False
    smoke_err: str | None = None
    try:
        count = int(torch.cuda.device_count())
    except Exception as exc:
        return True, True, False, version, cuda_ver_str, arch_list, f"{type(exc).__name__}: {exc}", ()

    for idx in range(count):
        try:
            props = torch.cuda.get_device_properties(idx)
            name = str(getattr(props, "name", f"CUDA:{idx}"))
            major = int(getattr(props, "major", 0))
            minor = int(getattr(props, "minor", 0))
            cu = int(getattr(props, "multi_processor_count", 0))
            mem_mb = int(getattr(props, "total_memory", 0)) // (1024 * 1024)
            is_disc, is_igpu, is_nv = classify_gpu_device(
                name, vendor="NVIDIA Corporation", platform_name="CUDA", compute_units=cu
            )
            devices.append(
                GPUDeviceInfo(
                    backend="torch_cuda",
                    name=name,
                    vendor="NVIDIA Corporation",
                    platform_name="PyTorch CUDA",
                    platform_index=0,
                    device_index=idx,
                    compute_units=cu,
                    memory_mb=mem_mb,
                    fp64=True,
                    device_type="GPU",
                    is_discrete=is_disc,
                    is_integrated=is_igpu,
                    is_nvidia=is_nv,
                    compute_capability=(major, minor),
                )
            )
        except Exception as exc:
            smoke_err = f"{type(exc).__name__}: {exc}"

    if devices:
        best = select_gpu_device(devices, "auto") or devices[0]
        try:
            # Live runtime smoke test catches sm_120 / Blackwell arch mismatch cleanly!
            dev = torch.device(f"cuda:{best.device_index}")
            a = torch.tensor([3.0], dtype=torch.float64, device=dev)
            b = torch.tensor([4.0], dtype=torch.float64, device=dev)
            val = float(torch.hypot(a, b).cpu().item())
            if math.isfinite(val) and abs(val - 5.0) < 1e-12:
                usable = True
            else:
                smoke_err = f"unexpected torch.cuda smoke-test result: {val!r}"
        except Exception as exc:
            smoke_err = f"torch.cuda kernel smoke-test failed (arch mismatch or driver error): {type(exc).__name__}: {exc}"

    return True, True, usable, version, cuda_ver_str, arch_list, smoke_err, tuple(rank_gpu_devices(devices))


def _probe_opencl() -> tuple[
    bool,
    str | None,
    str | None,
    tuple[GPUDeviceInfo, ...],
    GPUDeviceInfo | None,
    tuple[GPUDeviceInfo, ...],
]:
    try:
        import pyopencl as cl  # type: ignore[import-not-found]
    except Exception as exc:
        return False, None, f"{type(exc).__name__}: {exc}", (), None, ()

    version = str(getattr(cl, "VERSION_TEXT", getattr(cl, "__version__", "unknown")))
    devices: list[GPUDeviceInfo] = []
    try:
        platforms = cl.get_platforms()
    except Exception as exc:
        return True, version, f"{type(exc).__name__}: {exc}", (), None, ()

    for p_idx, plat in enumerate(platforms):
        plat_name = str(getattr(plat, "name", "") or "").strip()
        try:
            plat_devs = plat.get_devices()
        except Exception:
            continue
        for d_idx, dev in enumerate(plat_devs):
            try:
                name = str(getattr(dev, "name", "") or "").strip()
                vendor = str(getattr(dev, "vendor", "") or "").strip()
                cu = int(getattr(dev, "max_compute_units", 0) or 0)
                mem_mb = int(getattr(dev, "global_mem_size", 0) or 0) // (1024 * 1024)
                exts = str(getattr(dev, "extensions", "") or "")
                fp64 = "cl_khr_fp64" in exts
                raw_type = getattr(dev, "type", 0)
                if raw_type & cl.device_type.GPU:
                    dtype = "GPU"
                elif raw_type & cl.device_type.CPU:
                    dtype = "CPU"
                elif raw_type & cl.device_type.ACCELERATOR:
                    dtype = "ACCELERATOR"
                else:
                    dtype = "OTHER"
                driver = str(getattr(dev, "driver_version", "") or "").strip()
                raw_vid = getattr(dev, "vendor_id", None)
                vid_int = int(raw_vid) if isinstance(raw_vid, int) else None
                raw_hum = getattr(dev, "host_unified_memory", None)
                hum_bool = bool(raw_hum) if raw_hum is not None else None
                is_disc, is_igpu, is_nv = classify_gpu_device(
                    name,
                    vendor=vendor,
                    platform_name=plat_name,
                    compute_units=cu,
                    device_type=dtype,
                    vendor_id=vid_int,
                    host_unified_memory=hum_bool,
                )
                devices.append(
                    GPUDeviceInfo(
                        backend="opencl",
                        name=name,
                        vendor=vendor,
                        platform_name=plat_name,
                        platform_index=p_idx,
                        device_index=d_idx,
                        compute_units=cu,
                        memory_mb=mem_mb,
                        fp64=fp64,
                        device_type=dtype,
                        is_discrete=is_disc,
                        is_integrated=is_igpu,
                        is_nvidia=is_nv,
                        driver_version=driver,
                    )
                )
            except Exception:
                continue

    ranked = tuple(rank_gpu_devices(devices))
    selected = select_gpu_device(ranked, "auto", allow_integrated_auto=False)
    rejected_igpus = tuple(d for d in ranked if d.is_integrated)
    err = None if ranked else "no OpenCL devices found"
    return True, version, err, ranked, selected, rejected_igpus


def _probe_pyfai(opencl_selected: GPUDeviceInfo | None) -> tuple[bool, str | None, bool]:
    try:
        import pyFAI  # type: ignore[import-not-found]
    except Exception:
        return False, None, False
    ver = str(getattr(pyFAI, "version", getattr(pyFAI, "__version__", "unknown")))
    pyfai_ocl = False
    if opencl_selected is not None:
        try:
            from pyFAI.opencl import ocl as pyfai_ocl_mgr  # type: ignore[import-not-found]

            pyfai_ocl = bool(
                pyfai_ocl_mgr is not None and getattr(pyfai_ocl_mgr, "platforms", None)
            )
        except Exception:
            try:
                import pyFAI.integrator.azimuthal  # noqa: F401  # type: ignore[import-not-found]
                from pyFAI.method_registry import IntegrationMethod  # type: ignore[import-not-found]

                pyfai_ocl = bool(IntegrationMethod.select_method(dim=1, impl="opencl"))
            except Exception:
                pyfai_ocl = False
    return True, ver, pyfai_ocl


def detect_compute_capabilities(*, force_refresh: bool = False) -> ComputeCapabilities:
    """Probe CPU cores, CUDA (CuPy/PyTorch), PyOpenCL, and pyFAI OpenCL readiness.

    Results are cached in-process and thread-safe.  Pass ``force_refresh=True``
    to re-probe hardware/drivers.
    """

    global _CACHED_CAPABILITIES
    with _CAPABILITY_LOCK:
        if _CACHED_CAPABILITIES is not None and not force_refresh:
            return _CACHED_CAPABILITIES

        cpu = detect_cpu_topology()
        cupy_avail, cupy_usable, cupy_ver, cupy_err, cupy_devs = _probe_cupy()
        (
            torch_avail,
            torch_cuda_avail,
            torch_cuda_usable,
            torch_ver,
            torch_cuda_ver,
            torch_arches,
            torch_err,
            torch_devs,
        ) = _probe_torch()
        ocl_avail, ocl_ver, ocl_err, ocl_devs, ocl_sel, rejected_igpus = _probe_opencl()
        pyfai_avail, pyfai_ver, pyfai_ocl = _probe_pyfai(ocl_sel)

        if cupy_usable and select_gpu_device(cupy_devs, "auto") is not None:
            preferred = "cupy"
        elif torch_cuda_usable and select_gpu_device(torch_devs, "auto") is not None:
            preferred = "torch_cuda"
        elif ocl_sel is not None:
            preferred = "opencl"
        else:
            preferred = "cpu"

        notes: list[str] = []
        blackwell_ready = False
        host_gpu = (
            select_gpu_device(cupy_devs, "auto")
            if cupy_usable
            else select_gpu_device(torch_devs, "auto")
            if torch_cuda_usable
            else ocl_sel
        )
        host_is_blackwell = bool(
            host_gpu is not None
            and (
                (host_gpu.compute_capability is not None and host_gpu.compute_capability[0] >= 12)
                or any(tok in host_gpu.name.lower() for tok in ("blackwell", "5060", "5070", "5080", "5090", "b100", "b200"))
            )
        )
        if ocl_sel is not None and ocl_sel.is_nvidia:
            blackwell_ready = True
            if host_is_blackwell:
                notes.append(
                    f"Verified active host Blackwell GPU via PyOpenCL NVIDIA driver JIT: "
                    f"{ocl_sel.name} ({ocl_sel.memory_mb} MB, driver {ocl_sel.driver_version or 'unknown'})."
                )
            else:
                notes.append(
                    f"Verified active host GPU: {ocl_sel.name} ({ocl_sel.memory_mb} MB, "
                    f"driver {ocl_sel.driver_version or 'unknown'}) via PyOpenCL NVIDIA driver JIT. "
                    "Target Blackwell (sm_120) hardware is not installed on this host (unverified on physical target); "
                    "driver-JIT OpenCL requires no static binary arch rebuild."
                )
        if cupy_usable:
            blackwell_ready = True
            notes.append(f"CuPy {cupy_ver} CUDA runtime smoke-test passed on host GPU.")
        if any("120" in a or "12.0" in a for a in torch_arches):
            blackwell_ready = True
            notes.append(f"PyTorch {torch_ver} includes sm_120/Blackwell kernels.")
        elif torch_avail and not torch_cuda_avail:
            notes.append(
                f"PyTorch {torch_ver} is CPU-only; native CUDA builds with sm_120 support are optional "
                "when targeting Blackwell GPUs (PyOpenCL GPU path remains active)."
            )
        elif torch_cuda_avail and not torch_cuda_usable:
            notes.append(
                f"PyTorch CUDA {torch_cuda_ver} failed live kernel smoke-test (likely architecture mismatch); "
                "falling back cleanly to PyOpenCL/CPU."
            )
        if not blackwell_ready:
            notes.append(
                "No discrete NVIDIA GPU backend active on this host; install pyopencl "
                "(or a CUDA-matched CuPy/PyTorch build) for NVIDIA GPU acceleration."
            )

        caps = ComputeCapabilities(
            physical_cores=cpu["physical_cores"],
            logical_cores=cpu["logical_cores"],
            cpu_model=cpu["cpu_model"],
            recommended_workers=cpu["recommended_workers"],
            cupy_available=cupy_avail,
            cupy_usable=cupy_usable,
            cupy_version=cupy_ver,
            cupy_error=cupy_err,
            cupy_devices=cupy_devs,
            torch_available=torch_avail,
            torch_cuda_available=torch_cuda_avail,
            torch_cuda_usable=torch_cuda_usable,
            torch_version=torch_ver,
            torch_cuda_version=torch_cuda_ver,
            torch_arch_list=torch_arches,
            torch_error=torch_err,
            torch_devices=torch_devs,
            pyopencl_available=ocl_avail,
            pyopencl_version=ocl_ver,
            pyopencl_error=ocl_err,
            opencl_devices=ocl_devs,
            selected_opencl_device=ocl_sel,
            rejected_igpu_devices=rejected_igpus,
            pyfai_available=pyfai_avail,
            pyfai_version=pyfai_ver,
            pyfai_opencl_available=pyfai_ocl,
            preferred_backend=preferred,
            blackwell_sm120_ready=blackwell_ready,
            blackwell_readiness_notes=tuple(notes),
            total_ram_mb=cpu["total_ram_mb"],
            available_ram_mb=cpu["available_ram_mb"],
        )
        _CACHED_CAPABILITIES = caps
        return caps


def reset_compute_cache() -> None:
    """Clear cached capability probe, OpenCL runtime handles, and pyFAI lock registry."""

    global _CACHED_CAPABILITIES
    with _CAPABILITY_LOCK:
        _CACHED_CAPABILITIES = None
    with _OCL_RUNTIME_LOCK:
        _OCL_RUNTIMES.clear()
    with _PYFAI_AI_LOCKS_GUARD:
        _PYFAI_AI_LOCKS.clear()
    global _CUPY_SEGMENTED_SUM_KERNEL
    with _CUPY_KERNEL_LOCK:
        _CUPY_SEGMENTED_SUM_KERNEL = None


@contextmanager
def use_compute_policy(
    *,
    backend: str | None = None,
    device: str | None = None,
    propagate_env: bool = True,
) -> Iterator[ComputePolicy]:
    """Temporarily override compute backend/device for the current thread (and child env)."""

    prev_backend = getattr(_THREAD_POLICY, "backend", None)
    prev_device = getattr(_THREAD_POLICY, "device", None)
    prev_env_backend = os.environ.get(ENV_COMPUTE_BACKEND)
    prev_env_device = os.environ.get(ENV_GPU_DEVICE)

    norm_backend = None if backend is None else normalize_compute_backend(backend)
    norm_device = None if device is None else str(device).strip()

    try:
        if norm_backend is not None:
            _THREAD_POLICY.backend = norm_backend
            if propagate_env:
                os.environ[ENV_COMPUTE_BACKEND] = norm_backend
        if norm_device is not None:
            _THREAD_POLICY.device = norm_device
            if propagate_env:
                os.environ[ENV_GPU_DEVICE] = norm_device
        yield resolve_compute_policy(backend=norm_backend, device=norm_device)
    finally:
        _THREAD_POLICY.backend = prev_backend
        _THREAD_POLICY.device = prev_device
        if propagate_env:
            if prev_env_backend is None:
                os.environ.pop(ENV_COMPUTE_BACKEND, None)
            else:
                os.environ[ENV_COMPUTE_BACKEND] = prev_env_backend
            if prev_env_device is None:
                os.environ.pop(ENV_GPU_DEVICE, None)
            else:
                os.environ[ENV_GPU_DEVICE] = prev_env_device


def _resolve_min_pixels(min_pixels: int | None, env: Mapping[str, str]) -> int:
    if min_pixels is not None:
        return max(0, int(min_pixels))
    raw = str(env.get(ENV_GPU_MIN_PIXELS, "") or "").strip()
    if raw:
        try:
            return max(0, int(raw))
        except ValueError:
            pass
    return DEFAULT_GPU_MIN_PIXELS


def resolve_compute_policy(
    backend: str | None = None,
    device: str | None = None,
    workers: int | str | None = "auto",
    *,
    min_pixels: int | None = None,
    env: Mapping[str, str] | None = None,
    capabilities: ComputeCapabilities | None = None,
    work_pixels: int | None = None,
    force_gpu: bool | None = None,
) -> ComputePolicy:
    """Resolve a compute policy, optionally for a known amount of work.

    Standalone hardware reports omit work_pixels. Small automatic kernels
    can decide on the CPU without importing a GPU runtime or querying a driver.
    """

    source_env = os.environ if env is None else env
    raw_backend = (
        backend
        if backend is not None
        else getattr(_THREAD_POLICY, "backend", None)
        or source_env.get(ENV_COMPUTE_BACKEND, "auto")
    )
    req_backend = normalize_compute_backend(raw_backend)

    raw_device = (
        device
        if device is not None
        else getattr(_THREAD_POLICY, "device", None)
        or source_env.get(ENV_GPU_DEVICE, "auto")
    )
    dev_spec = "auto" if raw_device is None or not str(raw_device).strip() else str(raw_device).strip()
    eff_workers = resolve_workers(workers, env=source_env)
    eff_min_pixels = _resolve_min_pixels(min_pixels, source_env)

    small_auto = (
        req_backend == "auto"
        and dev_spec.lower() == "auto"
        and work_pixels is not None
        and force_gpu is not True
        and work_pixels < eff_min_pixels
    )
    if req_backend == "cpu" or force_gpu is False or small_auto:
        reason = None
        if req_backend != "cpu":
            reason = "force_cpu" if force_gpu is False else "below_pixel_threshold"
        return ComputePolicy(
            requested_backend=req_backend,
            effective_backend="cpu",
            device_spec=dev_spec,
            selected_device=None,
            workers=eff_workers,
            min_pixels=eff_min_pixels,
            fallback_reason=reason,
        )

    caps = capabilities if capabilities is not None else detect_compute_capabilities()

    def _try_cupy() -> GPUDeviceInfo | None:
        if not caps.cupy_usable:
            return None
        return select_gpu_device(caps.cupy_devices, dev_spec)

    def _try_torch() -> GPUDeviceInfo | None:
        if not caps.torch_cuda_usable:
            return None
        return select_gpu_device(caps.torch_devices, dev_spec)

    def _try_opencl() -> GPUDeviceInfo | None:
        if not caps.pyopencl_available or not caps.opencl_devices:
            return None
        return select_gpu_device(caps.opencl_devices, dev_spec, allow_integrated_auto=False)

    order: tuple[str, ...]
    if req_backend in {"auto", "gpu"}:
        order = ("cupy", "torch_cuda", "opencl")
    elif req_backend == "cuda":
        order = ("cupy", "torch_cuda")
    elif req_backend == "opencl":
        order = ("opencl",)
    else:  # pragma: no cover - defensive
        order = ()

    for candidate in order:
        chosen = (
            _try_cupy()
            if candidate == "cupy"
            else _try_torch()
            if candidate == "torch_cuda"
            else _try_opencl()
        )
        if chosen is not None:
            return ComputePolicy(
                requested_backend=req_backend,
                effective_backend=candidate,
                device_spec=dev_spec,
                selected_device=chosen,
                workers=eff_workers,
                min_pixels=eff_min_pixels,
                fallback_reason=None,
            )

    reason = (
        f"no compatible discrete GPU available for backend={req_backend!r}, "
        f"device={dev_spec!r}; falling back to NumPy CPU"
    )
    return ComputePolicy(
        requested_backend=req_backend,
        effective_backend="cpu",
        device_spec=dev_spec,
        selected_device=None,
        workers=eff_workers,
        min_pixels=eff_min_pixels,
        fallback_reason=reason,
    )


def query_gpu_vram_bytes(policy: ComputePolicy | None = None) -> tuple[int, int]:
    """Return ``(free_bytes, total_bytes)`` for the active discrete GPU, or ``(0, 0)``."""

    pol = policy if policy is not None else resolve_compute_policy()
    if pol.effective_backend == "cupy" and pol.selected_device is not None:
        try:
            import cupy as cp  # type: ignore[import-not-found]

            with cp.cuda.Device(pol.selected_device.device_index):
                free_b, total_b = cp.cuda.runtime.memGetInfo()
                return int(free_b), int(total_b)
        except Exception:
            total = max(0, int(pol.selected_device.memory_mb)) * 1024 * 1024
            return int(total * 0.80), total
    if pol.effective_backend == "torch_cuda" and pol.selected_device is not None:
        try:
            import torch  # type: ignore[import-not-found]

            free_b, total_b = torch.cuda.mem_get_info(pol.selected_device.device_index)
            return int(free_b), int(total_b)
        except Exception:
            total = max(0, int(pol.selected_device.memory_mb)) * 1024 * 1024
            return int(total * 0.80), total
    if pol.selected_device is not None and pol.selected_device.is_discrete:
        total = max(0, int(pol.selected_device.memory_mb)) * 1024 * 1024
        return int(total * 0.80), total
    return 0, 0


def compute_vram_batch_size(
    elements_per_item: int,
    *,
    bytes_per_element: int = 32,
    min_batch: int = 1,
    max_batch: int = 1024,
    vram_fraction: float = 0.65,
    policy: ComputePolicy | None = None,
) -> int:
    """Dynamically size frame/sector batches to ~65% of available discrete VRAM."""

    elems = max(1, int(elements_per_item))
    bpe = max(4, int(bytes_per_element))
    free_b, total_b = query_gpu_vram_bytes(policy)
    avail = free_b if free_b > 0 else total_b
    if avail <= 0:
        return max(int(min_batch), min(int(max_batch), 32))
    budget = int(avail * max(0.10, min(float(vram_fraction), 0.85)))
    est = budget // max(1, elems * bpe)
    return max(int(min_batch), min(int(max_batch), int(est)))


# ---------------------------------------------------------------------------
# PyOpenCL cached runtime & custom FP64/FP32 2D SAXS compute kernels
# ---------------------------------------------------------------------------

_OPENCL_KERNEL_FP64 = r"""
#pragma OPENCL EXTENSION cl_khr_fp64 : enable
#pragma OPENCL EXTENSION cl_khr_int64_base_atomics : enable

inline void atomic_add_f64_global(__global double *addr, double val) {
    union { ulong u; double d; } old_v, new_v;
    __global ulong *uaddr = (__global ulong *)addr;
    old_v.u = *uaddr;
    do {
        new_v.d = old_v.d + val;
        ulong prev = atom_cmpxchg(uaddr, old_v.u, new_v.u);
        if (prev == old_v.u) break;
        old_v.u = prev;
    } while (1);
}

inline void atomic_add_f64_local(__local double *addr, double val) {
    union { ulong u; double d; } old_v, new_v;
    __local ulong *uaddr = (__local ulong *)addr;
    old_v.u = *uaddr;
    do {
        new_v.d = old_v.d + val;
        ulong prev = atom_cmpxchg(uaddr, old_v.u, new_v.u);
        if (prev == old_v.u) break;
        old_v.u = prev;
    } while (1);
}

__kernel void bin_sector_local_f64(
    __global const double *image,
    __global const double *qx,
    __global const double *qy,
    __global const uchar *usable,
    __global const double *edges,
    const ulong n_pixels,
    const double q_min,
    const double q_max,
    const double center_deg,
    const double half_width_deg,
    const int n_q,
    __global ulong *geom_counts,
    __global ulong *counts,
    __global double *sums,
    __global uint *flags_out,
    __local ulong *l_geom,
    __local ulong *l_cnt,
    __local double *l_sum
) {
    const uint lid = get_local_id(0);
    const uint lsz = get_local_size(0);
    const ulong gid = get_global_id(0);
    const ulong gsz = get_global_size(0);

    for (int b = (int)lid; b < n_q; b += (int)lsz) {
        l_geom[b] = 0UL;
        l_cnt[b] = 0UL;
        l_sum[b] = 0.0;
    }
    __local uint l_flags;
    if (lid == 0) l_flags = 0U;
    barrier(CLK_LOCAL_MEM_FENCE);

    const double inv_span = (double)n_q / fmax(q_max - q_min, 1e-30);
    const double rad2deg = 57.2957795130823208768;
    uint my_flags = 0U;

    for (ulong i = gid; i < n_pixels; i += gsz) {
        double vx = qx[i];
        double vy = qy[i];
        if (!isfinite(vx) || !isfinite(vy)) continue;
        double qr = hypot(vx, vy);
        if (!isfinite(qr)) continue;
        if (qr == 0.0) {
            if (q_min <= 0.0 && 0.0 <= q_max) my_flags |= 1U;
            continue;
        }
        if (qr < q_min || qr > q_max) continue;
        double ang = fmod(atan2(vy, vx) * rad2deg, 360.0);
        if (ang < 0.0) ang += 360.0;
        double diff = fmod(ang - center_deg + 180.0, 360.0);
        if (diff < 0.0) diff += 360.0;
        diff -= 180.0;
        if (fabs(diff) > half_width_deg) continue;

        int bin = (int)floor((qr - q_min) * inv_span);
        if (bin < 0) bin = 0;
        if (bin >= n_q) bin = n_q - 1;
        while (bin + 1 < n_q && qr >= edges[bin + 1]) bin++;
        while (bin > 0 && qr < edges[bin]) bin--;
        atom_inc(&l_geom[bin]);

        uchar u = usable[i];
        double val = image[i];
        if (!u) my_flags |= 2U;
        if (!isfinite(val)) my_flags |= 4U;
        if (u && isfinite(val)) {
            my_flags |= 8U;
            atom_inc(&l_cnt[bin]);
            atomic_add_f64_local(&l_sum[bin], val);
        }
    }
    if (my_flags) atomic_or(&l_flags, my_flags);
    barrier(CLK_LOCAL_MEM_FENCE);

    for (int b = (int)lid; b < n_q; b += (int)lsz) {
        ulong gc = l_geom[b];
        if (gc) atom_add(&geom_counts[b], gc);
        ulong c = l_cnt[b];
        if (c) {
            atom_add(&counts[b], c);
            atomic_add_f64_global(&sums[b], l_sum[b]);
        }
    }
    if (lid == 0 && l_flags) atomic_or(flags_out, l_flags);
}

__kernel void bin_sector_global_f64(
    __global const double *image,
    __global const double *qx,
    __global const double *qy,
    __global const uchar *usable,
    __global const double *edges,
    const ulong n_pixels,
    const double q_min,
    const double q_max,
    const double center_deg,
    const double half_width_deg,
    const int n_q,
    __global ulong *geom_counts,
    __global ulong *counts,
    __global double *sums,
    __global uint *flags_out
) {
    const ulong gid = get_global_id(0);
    const ulong gsz = get_global_size(0);
    const double inv_span = (double)n_q / fmax(q_max - q_min, 1e-30);
    const double rad2deg = 57.2957795130823208768;
    uint my_flags = 0U;

    for (ulong i = gid; i < n_pixels; i += gsz) {
        double vx = qx[i];
        double vy = qy[i];
        if (!isfinite(vx) || !isfinite(vy)) continue;
        double qr = hypot(vx, vy);
        if (!isfinite(qr)) continue;
        if (qr == 0.0) {
            if (q_min <= 0.0 && 0.0 <= q_max) my_flags |= 1U;
            continue;
        }
        if (qr < q_min || qr > q_max) continue;
        double ang = fmod(atan2(vy, vx) * rad2deg, 360.0);
        if (ang < 0.0) ang += 360.0;
        double diff = fmod(ang - center_deg + 180.0, 360.0);
        if (diff < 0.0) diff += 360.0;
        diff -= 180.0;
        if (fabs(diff) > half_width_deg) continue;

        int bin = (int)floor((qr - q_min) * inv_span);
        if (bin < 0) bin = 0;
        if (bin >= n_q) bin = n_q - 1;
        while (bin + 1 < n_q && qr >= edges[bin + 1]) bin++;
        while (bin > 0 && qr < edges[bin]) bin--;
        atom_inc(&geom_counts[bin]);

        uchar u = usable[i];
        double val = image[i];
        if (!u) my_flags |= 2U;
        if (!isfinite(val)) my_flags |= 4U;
        if (u && isfinite(val)) {
            my_flags |= 8U;
            atom_inc(&counts[bin]);
            atomic_add_f64_global(&sums[bin], val);
        }
    }
    if (my_flags) atomic_or(flags_out, my_flags);
}

__kernel void bin_azimuthal_local_f64(
    __global const double *image,
    __global const double *qx,
    __global const double *qy,
    __global const uchar *usable,
    __global const double *edges,
    const ulong n_pixels,
    const double q_min,
    const double q_max,
    const int n_bins,
    const int mode_zero_360,
    const int exclude_zero_q,
    const int require_finite_val_for_cand,
    __global ulong *cand_counts,
    __global ulong *counts,
    __global double *sums,
    __global ulong *quad_counts,
    __global double *quad_sums,
    __global uint *flags_out,
    __local ulong *l_cand,
    __local ulong *l_cnt,
    __local double *l_sum
) {
    const uint lid = get_local_id(0);
    const uint lsz = get_local_size(0);
    const ulong gid = get_global_id(0);
    const ulong gsz = get_global_size(0);

    for (int b = (int)lid; b < n_bins; b += (int)lsz) {
        l_cand[b] = 0UL;
        l_cnt[b] = 0UL;
        l_sum[b] = 0.0;
    }
    __local ulong l_qcnt[4];
    __local double l_qsum[4];
    __local uint l_flags;
    if (lid < 4U) {
        l_qcnt[lid] = 0UL;
        l_qsum[lid] = 0.0;
    }
    if (lid == 0U) l_flags = 0U;
    barrier(CLK_LOCAL_MEM_FENCE);

    const double pi = 3.14159265358979323846;
    const double two_pi = 6.28318530717958647693;
    const double rad2deg = 57.2957795130823208768;
    const double inv_step_360 = (double)n_bins / 360.0;
    const double inv_step_rad = (double)n_bins / two_pi;
    uint my_flags = 0U;

    for (ulong i = gid; i < n_pixels; i += gsz) {
        double vx = qx[i];
        double vy = qy[i];
        if (!isfinite(vx) || !isfinite(vy)) continue;
        double qr = hypot(vx, vy);
        if (!isfinite(qr)) continue;
        my_flags |= 1U;
        if (exclude_zero_q && qr <= 0.0) continue;
        if (qr < q_min || qr > q_max) continue;

        double val = image[i];
        int val_finite = isfinite(val);
        if (require_finite_val_for_cand && !val_finite) continue;

        double phi = atan2(vy, vx);
        if (!isfinite(phi)) continue;
        int bin;
        if (mode_zero_360) {
            double ang = fmod(phi * rad2deg, 360.0);
            if (ang < 0.0) ang += 360.0;
            bin = (int)floor(ang * inv_step_360);
            if (bin < 0) bin = 0;
            if (bin >= n_bins) bin = n_bins - 1;
        } else {
            double ang = fmod(phi + pi, two_pi);
            if (ang < 0.0) ang += two_pi;
            ang -= pi;
            bin = (int)floor((ang + pi) * inv_step_rad);
            if (bin < 0) bin = 0;
            if (bin >= n_bins) bin = n_bins - 1;
            while (bin + 1 < n_bins && ang >= edges[bin + 1]) bin++;
            while (bin > 0 && ang < edges[bin]) bin--;
        }

        atom_inc(&l_cand[bin]);
        uchar u = usable[i];
        if (!u) my_flags |= 2U;
        if (!val_finite) my_flags |= 4U;
        if (u && val_finite) {
            atom_inc(&l_cnt[bin]);
            atomic_add_f64_local(&l_sum[bin], val);
            int qcode = (vx < 0.0 ? 1 : 0) | (vy < 0.0 ? 2 : 0);
            atom_inc(&l_qcnt[qcode]);
            atomic_add_f64_local(&l_qsum[qcode], val);
        }
    }
    if (my_flags) atomic_or(&l_flags, my_flags);
    barrier(CLK_LOCAL_MEM_FENCE);

    for (int b = (int)lid; b < n_bins; b += (int)lsz) {
        ulong cc = l_cand[b];
        if (cc) atom_add(&cand_counts[b], cc);
        ulong c = l_cnt[b];
        if (c) {
            atom_add(&counts[b], c);
            atomic_add_f64_global(&sums[b], l_sum[b]);
        }
    }
    if (lid < 4U) {
        if (l_qcnt[lid]) {
            atom_add(&quad_counts[lid], l_qcnt[lid]);
            atomic_add_f64_global(&quad_sums[lid], l_qsum[lid]);
        }
    }
    if (lid == 0U && l_flags) atomic_or(flags_out, l_flags);
}

__kernel void bin_polar_2d_f64(
    __global const double *image,
    __global const double *q_arr,
    __global const double *angle_arr,
    __global const uchar *valid_arr,
    const ulong n_pixels,
    const double q_min,
    const double q_max,
    const int n_q,
    const int n_angle,
    __global ulong *cand_counts,
    __global ulong *counts,
    __global double *sums
) {
    const ulong gid = get_global_id(0);
    const ulong gsz = get_global_size(0);
    const double pi = 3.14159265358979323846;
    const double two_pi = 6.28318530717958647693;
    const double q_span = fmax(q_max - q_min, 2.220446049250313e-16);

    for (ulong i = gid; i < n_pixels; i += gsz) {
        double qv = q_arr[i];
        double av = angle_arr[i];
        if (!isfinite(qv) || !isfinite(av)) continue;
        if (qv < q_min || qv > q_max) continue;

        int qi = (int)floor(((qv - q_min) / q_span) * (double)n_q);
        if (qi < 0) qi = 0;
        if (qi >= n_q) qi = n_q - 1;

        int ai = (int)floor(((av + pi) / two_pi) * (double)n_angle);
        if (ai < 0) ai = 0;
        if (ai >= n_angle) ai = n_angle - 1;

        const long flat = (long)qi * (long)n_angle + (long)ai;
        atom_inc(&cand_counts[flat]);

        uchar v = valid_arr[i];
        double val = image[i];
        if (v && isfinite(val)) {
            atom_inc(&counts[flat]);
            atomic_add_f64_global(&sums[flat], val);
        }
    }
}

__kernel void multi_sector_chunk_f64(
    __global const double *q_vals,
    __global const double *angle_deg_vals,
    __global const double *image_vals,
    __global const uchar *valid_vals,
    __global const double *q_edges,
    __global const double *sector_centers,
    const ulong n_window,
    const double q_min,
    const double q_max,
    const double half_width_tol,
    const int n_q,
    const int n_sectors,
    const int n_chunks,
    __global ulong *part_gc,
    __global ulong *part_rc,
    __global double *part_rs
) {
    const int tid = (int)get_global_id(0);
    if (tid >= n_sectors * n_chunks) return;
    const int s = tid / n_chunks;
    const int c = tid % n_chunks;
    const ulong chunk_size = (n_window + (ulong)n_chunks - 1UL) / (ulong)n_chunks;
    const ulong start = (ulong)c * chunk_size;
    ulong end = start + chunk_size;
    if (end > n_window) end = n_window;

    const ulong base = (ulong)tid * (ulong)n_q;
    for (int b = 0; b < n_q; b++) {
        part_gc[base + (ulong)b] = 0UL;
        part_rc[base + (ulong)b] = 0UL;
        part_rs[base + (ulong)b] = 0.0;
    }

    const double centre = sector_centers[s];
    const double inv_q = (double)n_q / fmax(q_max - q_min, 1e-30);
    for (ulong i = start; i < end; i++) {
        double ang = angle_deg_vals[i];
        double diff = fmod(ang - centre + 180.0, 360.0);
        if (diff < 0.0) diff += 360.0;
        diff -= 180.0;
        if (fabs(diff) > half_width_tol) continue;

        double qv = q_vals[i];
        int qb = (int)floor((qv - q_min) * inv_q);
        if (qb < 0) qb = 0;
        if (qb >= n_q) qb = n_q - 1;
        while (qb + 1 < n_q && qv >= q_edges[qb + 1]) qb++;
        while (qb > 0 && qv < q_edges[qb]) qb--;

        part_gc[base + (ulong)qb] += 1UL;
        if (valid_vals[i]) {
            double val = image_vals[i];
            if (isfinite(val)) {
                part_rc[base + (ulong)qb] += 1UL;
                part_rs[base + (ulong)qb] += val;
            }
        }
    }
}

__kernel void multi_sector_reduce_f64(
    __global const ulong *part_gc,
    __global const ulong *part_rc,
    __global const double *part_rs,
    const int n_q,
    const int n_sectors,
    const int n_chunks,
    __global ulong *geom_counts,
    __global ulong *raw_counts,
    __global double *raw_sums
) {
    const int idx = (int)get_global_id(0);
    if (idx >= n_sectors * n_q) return;
    const int s = idx / n_q;
    const int b = idx % n_q;
    ulong gc = 0UL;
    ulong rc = 0UL;
    double rs = 0.0;
    for (int c = 0; c < n_chunks; c++) {
        ulong off = ((ulong)s * (ulong)n_chunks + (ulong)c) * (ulong)n_q + (ulong)b;
        gc += part_gc[off];
        rc += part_rc[off];
        rs += part_rs[off];
    }
    geom_counts[idx] = gc;
    raw_counts[idx] = rc;
    raw_sums[idx] = rs;
}

__kernel void azimuthal_harmonics_f64(
    __global const double *image,
    __global const double *qx,
    __global const double *qy,
    __global const uchar *usable,
    const ulong n_pixels,
    const double q_min,
    const double q_max,
    __global ulong *out_count,
    __global double *out_moments
) {
    // Accumulate 7 moments over observed pixels in [q_min, q_max]:
    // [0]=sum(I), [1]=sum(I*cos2), [2]=sum(I*sin2),
    // [3]=sum(I*cos4), [4]=sum(I*sin4), [5]=sum(I*cos6), [6]=sum(I*sin6)
    const uint lid = get_local_id(0);
    const uint lsz = get_local_size(0);
    const ulong gid = get_global_id(0);
    const ulong gsz = get_global_size(0);

    __local ulong l_cnt[256];
    __local double l_m0[256];
    __local double l_m1[256];
    __local double l_m2[256];
    __local double l_m3[256];
    __local double l_m4[256];
    __local double l_m5[256];
    __local double l_m6[256];

    ulong c = 0UL;
    double m0 = 0.0, m1 = 0.0, m2 = 0.0, m3 = 0.0, m4 = 0.0, m5 = 0.0, m6 = 0.0;

    for (ulong i = gid; i < n_pixels; i += gsz) {
        if (!usable[i]) continue;
        double val = image[i];
        if (!isfinite(val)) continue;
        double vx = qx[i];
        double vy = qy[i];
        if (!isfinite(vx) || !isfinite(vy)) continue;
        double qr = hypot(vx, vy);
        if (!isfinite(qr) || qr <= 0.0 || qr < q_min || qr > q_max) continue;
        double phi = atan2(vy, vx);
        c += 1UL;
        m0 += val;
        double p2 = 2.0 * phi;
        double p4 = 4.0 * phi;
        double p6 = 6.0 * phi;
        m1 += val * cos(p2);
        m2 += val * sin(p2);
        m3 += val * cos(p4);
        m4 += val * sin(p4);
        m5 += val * cos(p6);
        m6 += val * sin(p6);
    }

    l_cnt[lid] = c;
    l_m0[lid] = m0; l_m1[lid] = m1; l_m2[lid] = m2;
    l_m3[lid] = m3; l_m4[lid] = m4; l_m5[lid] = m5; l_m6[lid] = m6;
    barrier(CLK_LOCAL_MEM_FENCE);

    for (uint stride = lsz >> 1; stride > 0; stride >>= 1) {
        if (lid < stride) {
            l_cnt[lid] += l_cnt[lid + stride];
            l_m0[lid] += l_m0[lid + stride];
            l_m1[lid] += l_m1[lid + stride];
            l_m2[lid] += l_m2[lid + stride];
            l_m3[lid] += l_m3[lid + stride];
            l_m4[lid] += l_m4[lid + stride];
            l_m5[lid] += l_m5[lid + stride];
            l_m6[lid] += l_m6[lid + stride];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (lid == 0U && l_cnt[0] > 0UL) {
        atom_add(out_count, l_cnt[0]);
        atomic_add_f64_global(&out_moments[0], l_m0[0]);
        atomic_add_f64_global(&out_moments[1], l_m1[0]);
        atomic_add_f64_global(&out_moments[2], l_m2[0]);
        atomic_add_f64_global(&out_moments[3], l_m3[0]);
        atomic_add_f64_global(&out_moments[4], l_m4[0]);
        atomic_add_f64_global(&out_moments[5], l_m5[0]);
        atomic_add_f64_global(&out_moments[6], l_m6[0]);
    }
}

__kernel void gaussian_dual_row_f64(
    __global const double *src_w,
    __global const double *src_v,
    __global const double *k1d,
    const int rows,
    const int cols,
    const int radius,
    __global double *tmp_w,
    __global double *tmp_v
) {
    const int c = (int)get_global_id(0);
    const int r = (int)get_global_id(1);
    if (r >= rows || c >= cols) return;
    const long row_base = (long)r * (long)cols;
    double sw = 0.0;
    double sv = 0.0;
    for (int d = -radius; d <= radius; ++d) {
        int cc = c + d;
        if (cc < 0) cc = 0;
        if (cc >= cols) cc = cols - 1;
        double kw = k1d[d + radius];
        long idx = row_base + (long)cc;
        sw += kw * src_w[idx];
        sv += kw * src_v[idx];
    }
    tmp_w[row_base + (long)c] = sw;
    tmp_v[row_base + (long)c] = sv;
}

__kernel void gaussian_dual_col_f64(
    __global const double *tmp_w,
    __global const double *tmp_v,
    __global const double *k1d,
    const int rows,
    const int cols,
    const int radius,
    __global double *out_w,
    __global double *out_v
) {
    const int c = (int)get_global_id(0);
    const int r = (int)get_global_id(1);
    if (r >= rows || c >= cols) return;
    double sw = 0.0;
    double sv = 0.0;
    for (int d = -radius; d <= radius; ++d) {
        int rr = r + d;
        if (rr < 0) rr = 0;
        if (rr >= rows) rr = rows - 1;
        double kw = k1d[d + radius];
        long idx = (long)rr * (long)cols + (long)c;
        sw += kw * tmp_w[idx];
        sv += kw * tmp_v[idx];
    }
    long oidx = (long)r * (long)cols + (long)c;
    out_w[oidx] = sw;
    out_v[oidx] = sv;
}

__kernel void bin_ellipse_azimuthal_f64(
    __global const double *image,
    __global const double *qx,
    __global const double *qy,
    __global const uchar *usable,
    const ulong n_pixels,
    const double a_semi,
    const double b_semi,
    const double theta_rad,
    const double center_qx,
    const double center_qy,
    const double half_band_q,
    const int n_bins,
    __global ulong *cand_counts,
    __global ulong *counts,
    __global double *sums
) {
    const ulong gid = get_global_id(0);
    const ulong gsz = get_global_size(0);
    const double pi = 3.14159265358979323846;
    const double two_pi = 6.28318530717958647693;
    const double ct = cos(theta_rad);
    const double st = sin(theta_rad);
    const double ab = a_semi * b_semi;

    for (ulong i = gid; i < n_pixels; i += gsz) {
        double vx = qx[i] - center_qx;
        double vy = qy[i] - center_qy;
        if (!isfinite(vx) || !isfinite(vy)) continue;
        double qr = hypot(vx, vy);
        if (!isfinite(qr) || qr <= 0.0) continue;
        double phi = atan2(vy, vx);
        double u = vx * ct + vy * st;
        double w = -vx * st + vy * ct;
        double cp_rel = u / qr;
        double sp_rel = w / qr;
        double den = hypot(b_semi * cp_rel, a_semi * sp_rel);
        if (den <= 1.0e-30) continue;
        double q_ell = ab / den;
        if (fabs(qr - q_ell) > half_band_q) continue;

        int bin = (int)floor(((phi + pi) / two_pi) * (double)n_bins);
        if (bin < 0) bin = 0;
        if (bin >= n_bins) bin = n_bins - 1;
        atom_inc(&cand_counts[bin]);

        double val = image[i];
        if (usable[i] && isfinite(val)) {
            atom_inc(&counts[bin]);
            atomic_add_f64_global(&sums[bin], val);
        }
    }
}
"""


class _OpenCLRuntime:
    """Thread-safe OpenCL context, cached compiled kernels, and immutable geometry cache."""

    def __init__(self, device_info: GPUDeviceInfo) -> None:
        import pyopencl as cl  # type: ignore[import-not-found]

        self.device_info = device_info
        plat = cl.get_platforms()[device_info.platform_index]
        dev = plat.get_devices()[device_info.device_index]
        self.cl = cl
        self.device = dev
        self.ctx = cl.Context([dev])
        self.queue = cl.CommandQueue(self.ctx)
        self.local_mem_bytes = int(getattr(dev, "local_mem_size", 32768) or 32768)
        self.lock = threading.RLock()
        self._geom_cache: OrderedDict[tuple[Any, ...], tuple[Any, int, Any]] = OrderedDict()
        self._geom_cache_bytes = 0
        # Derive device buffer cache budget dynamically from queried VRAM (5%, 64-1024 MiB)
        vram_bytes = max(0, int(device_info.memory_mb)) * 1024 * 1024
        self._max_cache_bytes = max(
            64 * 1024 * 1024,
            min(1024 * 1024 * 1024, vram_bytes // 20 if vram_bytes > 0 else 128 * 1024 * 1024),
        )
        self._max_cache_entries = 16

        exts = str(getattr(dev, "extensions", "") or "")
        if "cl_khr_fp64" not in exts or "cl_khr_int64_base_atomics" not in exts:
            raise RuntimeError(
                f"OpenCL device {device_info.name!r} lacks cl_khr_fp64 or cl_khr_int64_base_atomics"
            )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.program = cl.Program(self.ctx, _OPENCL_KERNEL_FP64).build()
        self.kernels: dict[str, Any] = {
            "bin_sector_local_f64": cl.Kernel(self.program, "bin_sector_local_f64"),
            "bin_sector_global_f64": cl.Kernel(self.program, "bin_sector_global_f64"),
            "bin_azimuthal_local_f64": cl.Kernel(self.program, "bin_azimuthal_local_f64"),
            "bin_polar_2d_f64": cl.Kernel(self.program, "bin_polar_2d_f64"),
            "multi_sector_chunk_f64": cl.Kernel(self.program, "multi_sector_chunk_f64"),
            "multi_sector_reduce_f64": cl.Kernel(self.program, "multi_sector_reduce_f64"),
            "azimuthal_harmonics_f64": cl.Kernel(self.program, "azimuthal_harmonics_f64"),
            "gaussian_dual_row_f64": cl.Kernel(self.program, "gaussian_dual_row_f64"),
            "gaussian_dual_col_f64": cl.Kernel(self.program, "gaussian_dual_col_f64"),
            "bin_ellipse_azimuthal_f64": cl.Kernel(self.program, "bin_ellipse_azimuthal_f64"),
        }

    def get_or_upload_buffer(
        self,
        array: Any,
        *,
        cache_key: tuple[Any, ...] | None = None,
        allow_readonly_cache: bool = False,
    ) -> Any:
        cl = self.cl
        mf = cl.mem_flags
        eff_key = cache_key
        keep_ref: Any = None
        if eff_key is None and allow_readonly_cache:
            flags = getattr(array, "flags", None)
            if flags is not None and not bool(getattr(flags, "writeable", True)):
                eff_key = ("ro", id(array), getattr(array, "shape", None), str(getattr(array, "dtype", "")))
                keep_ref = array

        if eff_key is not None and eff_key in self._geom_cache:
            entry = self._geom_cache.pop(eff_key)
            # For read-only identity keys verify exact object identity.
            if keep_ref is None or entry[2] is keep_ref:
                self._geom_cache[eff_key] = entry
                return entry[0]
            self._geom_cache_bytes = max(0, self._geom_cache_bytes - entry[1])

        buf = cl.Buffer(self.ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=array)
        nbytes = int(getattr(array, "nbytes", 0) or 0)
        if eff_key is not None and nbytes <= self._max_cache_bytes:
            self._geom_cache[eff_key] = (buf, nbytes, keep_ref)
            self._geom_cache_bytes += nbytes
            while (
                len(self._geom_cache) > self._max_cache_entries
                or self._geom_cache_bytes > self._max_cache_bytes
            ) and len(self._geom_cache) > 1:
                _ev_key, ev_entry = self._geom_cache.popitem(last=False)
                self._geom_cache_bytes = max(0, self._geom_cache_bytes - ev_entry[1])
        return buf


_OCL_RUNTIME_LOCK = threading.RLock()
_OCL_RUNTIMES: OrderedDict[tuple[int, int], _OpenCLRuntime] = OrderedDict()
_MAX_OCL_RUNTIMES = 16


def _get_opencl_runtime(device_info: GPUDeviceInfo) -> _OpenCLRuntime:
    key = (int(device_info.platform_index), int(device_info.device_index))
    with _OCL_RUNTIME_LOCK:
        rt = _OCL_RUNTIMES.get(key)
        if rt is not None:
            _OCL_RUNTIMES.move_to_end(key)
            return rt
        rt = _OpenCLRuntime(device_info)
        _OCL_RUNTIMES[key] = rt
        while len(_OCL_RUNTIMES) > _MAX_OCL_RUNTIMES:
            _OCL_RUNTIMES.popitem(last=False)
        return rt


def _kernel_dispatch(
    n_pixels: int,
    *,
    backend: str | None = None,
    device: str | None = None,
    min_pixels: int | None = None,
    force_gpu: bool | None = None,
) -> tuple[ComputePolicy, bool, str | None]:
    """Resolve one in-process kernel without sizing a new worker pool."""

    policy = resolve_compute_policy(
        backend=backend,
        device=device,
        workers=1,
        min_pixels=min_pixels,
        work_pixels=n_pixels,
        force_gpu=force_gpu,
    )
    if n_pixels == 0:
        return policy, False, "empty_input"
    if policy.requested_backend == "cpu":
        return policy, False, "cpu_requested"
    if force_gpu is False:
        return policy, False, "force_cpu"
    if not policy.uses_gpu:
        if policy.fallback_reason == "below_pixel_threshold":
            return policy, False, policy.fallback_reason
        return policy, False, "no_compatible_gpu"
    if force_gpu is not True and n_pixels < policy.min_pixels:
        return policy, False, "below_pixel_threshold"
    return policy, True, None


# ---------------------------------------------------------------------------
# Kernel 1: 2D Sector / Radial Binning (density2d & radial sector profiles)
# ---------------------------------------------------------------------------

def _cpu_bin_sector_profile(
    image: Any,
    qx: Any,
    qy: Any,
    *,
    q_min: float,
    q_max: float,
    azimuth_center_deg: float,
    azimuth_half_width_deg: float,
    n_q: int,
    usable: Any,
    edges: Any,
) -> dict[str, Any]:
    import numpy as np

    q_radius = np.hypot(qx, qy)
    angle = np.mod(np.degrees(np.arctan2(qy, qx)), 360.0)
    finite_geometry = np.isfinite(qx) & np.isfinite(qy) & np.isfinite(q_radius)
    in_window = (q_radius >= q_min) & (q_radius <= q_max)
    center = float(azimuth_center_deg) % 360.0
    diff = (angle - center + 180.0) % 360.0 - 180.0
    in_sector = np.abs(diff) <= float(azimuth_half_width_deg)
    zero_q_in_window = bool(
        np.any(finite_geometry & (q_radius == 0.0) & (q_min <= 0.0 <= q_max))
    )
    geometry = finite_geometry & (q_radius > 0.0) & in_window & in_sector
    has_geometry = bool(np.any(geometry))
    q_centers = 0.5 * (edges[:-1] + edges[1:])
    if not has_geometry:
        zeros_i = np.zeros(n_q, dtype=np.int64)
        zeros_f = np.zeros(n_q, dtype=np.float64)
        return {
            "q": q_centers,
            "geometry_counts": zeros_i,
            "counts": zeros_i.copy(),
            "sums": zeros_f,
            "intensity": np.full(n_q, np.nan, dtype=np.float64),
            "coverage": zeros_f.copy(),
            "flags": {
                "zero_q_in_window": zero_q_in_window,
                "masked_in_sector": False,
                "nonfinite_in_sector": False,
                "has_geometry": False,
                "has_measured": False,
            },
            "backend_used": "cpu",
        }

    radial_bin = np.searchsorted(edges, q_radius[geometry], side="right") - 1
    radial_bin = np.clip(radial_bin, 0, n_q - 1)
    geometry_counts = np.bincount(radial_bin, minlength=n_q).astype(np.int64)

    selected_rows, selected_cols = np.nonzero(geometry)
    measured_values = image[selected_rows, selected_cols]
    usable_sel = usable[selected_rows, selected_cols]
    finite_vals = np.isfinite(measured_values)
    measured = usable_sel & finite_vals
    counts = np.bincount(radial_bin[measured], minlength=n_q).astype(np.int64)
    sums = np.bincount(
        radial_bin[measured], weights=measured_values[measured], minlength=n_q
    ).astype(np.float64)
    intensity = np.full(n_q, np.nan, dtype=np.float64)
    np.divide(sums, counts, out=intensity, where=counts > 0)
    coverage = np.divide(
        counts,
        geometry_counts,
        out=np.zeros(n_q, dtype=np.float64),
        where=geometry_counts > 0,
    )
    return {
        "q": q_centers,
        "geometry_counts": geometry_counts,
        "counts": counts,
        "sums": sums,
        "intensity": intensity,
        "coverage": coverage,
        "flags": {
            "zero_q_in_window": zero_q_in_window,
            "masked_in_sector": bool(np.any(~usable_sel)),
            "nonfinite_in_sector": bool(np.any(~finite_vals)),
            "has_geometry": True,
            "has_measured": bool(np.any(measured)),
        },
        "backend_used": "cpu",
    }


def gpu_bin_sector_profile(
    image: Any,
    qx: Any,
    qy: Any,
    *,
    q_min: float,
    q_max: float,
    azimuth_center_deg: float = 0.0,
    azimuth_half_width_deg: float = 18.0,
    n_q: int = 120,
    valid_mask: Any = None,
    q_edges: Any = None,
    backend: str | None = None,
    device: str | None = None,
    min_pixels: int | None = None,
    force_gpu: bool | None = None,
    geometry_fingerprint: str | None = None,
) -> dict[str, Any]:
    """Bin 2D SAXS image pixels into radial q bins inside one angular sector.

    Dispatches across ``cupy`` -> ``torch_cuda`` -> ``opencl`` -> ``cpu`` (NumPy)
    with float64 accumulation and graceful fallback.
    """

    import numpy as np

    q_lo, q_hi = _validate_q_bounds(q_min, q_max, allow_equal=False)
    az_center = _validate_finite_float("azimuth_center_deg", azimuth_center_deg)
    az_half_w = _validate_finite_float(
        "azimuth_half_width_deg", azimuth_half_width_deg, min_value=0.0
    )
    n_q_int = _validate_positive_int("n_q", n_q, min_value=1)

    img = np.ascontiguousarray(image, dtype=np.float64)
    qx_arr = np.ascontiguousarray(np.broadcast_to(np.asarray(qx, dtype=np.float64), img.shape))
    qy_arr = np.ascontiguousarray(np.broadcast_to(np.asarray(qy, dtype=np.float64), img.shape))
    if valid_mask is None:
        usable = np.ones(img.shape, dtype=bool)
    else:
        usable = np.ascontiguousarray(np.broadcast_to(np.asarray(valid_mask, dtype=bool), img.shape))
    if q_edges is None:
        edges = np.linspace(q_lo, q_hi, n_q_int + 1, dtype=np.float64)
    else:
        edges = np.ascontiguousarray(q_edges, dtype=np.float64)
        if edges.ndim != 1 or edges.size != n_q_int + 1 or not np.all(np.isfinite(edges)):
            raise ValueError(f"q_edges must be a 1D finite array of length n_q + 1 ({n_q_int + 1})")
        if np.any(np.diff(edges) <= 0.0):
            raise ValueError("q_edges must be strictly increasing")
    q_centers = 0.5 * (edges[:-1] + edges[1:])

    policy, use_gpu, dispatch_reason = _kernel_dispatch(
        img.size, backend=backend, device=device, min_pixels=min_pixels, force_gpu=force_gpu,
    )
    if not use_gpu:
        out = _cpu_bin_sector_profile(
            img,
            qx_arr,
            qy_arr,
            q_min=q_lo,
            q_max=q_hi,
            azimuth_center_deg=az_center,
            azimuth_half_width_deg=az_half_w,
            n_q=n_q_int,
            usable=usable,
            edges=edges,
        )
        out["device_name"] = None
        out["fallback_reason"] = dispatch_reason
        record_compute_execution(
            "bin_sector_profile",
            actual_backend="cpu",
            requested_backend=policy.requested_backend,
            device_name=None,
            fallback_reason=dispatch_reason,
            n_pixels=int(img.size),
        )
        return out

    center = az_center % 360.0
    half_w = az_half_w
    q_min = q_lo
    q_max = q_hi
    runtime_fallback: str | None = None

    if policy.effective_backend == "cupy" and policy.selected_device is not None:
        try:
            import cupy as cp  # type: ignore[import-not-found]

            with cp.cuda.Device(policy.selected_device.device_index):
                d_img = cp.asarray(img)
                d_qx = cp.asarray(qx_arr)
                d_qy = cp.asarray(qy_arr)
                d_u = cp.asarray(usable)
                d_edges = cp.asarray(edges)
                d_qr = cp.hypot(d_qx, d_qy)
                d_ang = cp.mod(cp.degrees(cp.arctan2(d_qy, d_qx)), 360.0)
                finite_g = cp.isfinite(d_qx) & cp.isfinite(d_qy) & cp.isfinite(d_qr)
                zero_q = bool(cp.any(finite_g & (d_qr == 0.0) & (q_min <= 0.0 <= q_max)).item())
                diff = cp.mod(d_ang - center + 180.0, 360.0) - 180.0
                geom = finite_g & (d_qr > 0.0) & (d_qr >= q_min) & (d_qr <= q_max) & (cp.abs(diff) <= half_w)
                has_geom = bool(cp.any(geom).item())
                if not has_geom:
                    zeros_i = np.zeros(n_q_int, dtype=np.int64)
                    zeros_f = np.zeros(n_q_int, dtype=np.float64)
                    record_compute_execution(
                        "bin_sector_profile",
                        actual_backend="cupy",
                        requested_backend=policy.requested_backend,
                        device_name=policy.selected_device.name,
                        n_pixels=int(img.size),
                    )
                    return {
                        "q": q_centers,
                        "geometry_counts": zeros_i,
                        "counts": zeros_i.copy(),
                        "sums": zeros_f,
                        "intensity": np.full(n_q_int, np.nan, dtype=np.float64),
                        "coverage": zeros_f.copy(),
                        "flags": {
                            "zero_q_in_window": zero_q,
                            "masked_in_sector": False,
                            "nonfinite_in_sector": False,
                            "has_geometry": False,
                            "has_measured": False,
                        },
                        "backend_used": "cupy",
                        "device_name": policy.selected_device.name,
                        "fallback_reason": None,
                    }
                rb = cp.clip(cp.searchsorted(d_edges, d_qr[geom], side="right") - 1, 0, n_q_int - 1)
                geom_cnt = cp.asnumpy(cp.bincount(rb, minlength=n_q_int)).astype(np.int64)
                vals = d_img[geom]
                u_sel = d_u[geom]
                f_sel = cp.isfinite(vals)
                meas = u_sel & f_sel
                cnt = cp.asnumpy(cp.bincount(rb[meas], minlength=n_q_int)).astype(np.int64)
                sums = cp.asnumpy(cp.bincount(rb[meas], weights=vals[meas], minlength=n_q_int)).astype(np.float64)
                intensity = np.full(n_q_int, np.nan, dtype=np.float64)
                np.divide(sums, cnt, out=intensity, where=cnt > 0)
                coverage = np.divide(cnt, geom_cnt, out=np.zeros(n_q_int, dtype=np.float64), where=geom_cnt > 0)
                record_compute_execution(
                    "bin_sector_profile",
                    actual_backend="cupy",
                    requested_backend=policy.requested_backend,
                    device_name=policy.selected_device.name,
                    n_pixels=int(img.size),
                )
                return {
                    "q": q_centers,
                    "geometry_counts": geom_cnt,
                    "counts": cnt,
                    "sums": sums,
                    "intensity": intensity,
                    "coverage": coverage,
                    "flags": {
                        "zero_q_in_window": zero_q,
                        "masked_in_sector": bool(cp.any(~u_sel).item()),
                        "nonfinite_in_sector": bool(cp.any(~f_sel).item()),
                        "has_geometry": True,
                        "has_measured": bool(cp.any(meas).item()),
                    },
                    "backend_used": "cupy",
                    "device_name": policy.selected_device.name,
                    "fallback_reason": None,
                }
        except _NON_FALLBACK_ERRORS:
            raise
        except Exception as exc:
            if _should_propagate_gpu_error(policy, exc):
                raise
            runtime_fallback = "cupy_runtime_error"

    if policy.effective_backend == "torch_cuda" and policy.selected_device is not None:
        try:
            import torch  # type: ignore[import-not-found]

            dev = torch.device(f"cuda:{policy.selected_device.device_index}")
            t_img = torch.as_tensor(img, dtype=torch.float64, device=dev)
            t_qx = torch.as_tensor(qx_arr, dtype=torch.float64, device=dev)
            t_qy = torch.as_tensor(qy_arr, dtype=torch.float64, device=dev)
            t_u = torch.as_tensor(usable, dtype=torch.bool, device=dev)
            t_edges = torch.as_tensor(edges, dtype=torch.float64, device=dev)
            t_qr = torch.hypot(t_qx, t_qy)
            t_ang = torch.remainder(torch.rad2deg(torch.atan2(t_qy, t_qx)), 360.0)
            finite_g = torch.isfinite(t_qx) & torch.isfinite(t_qy) & torch.isfinite(t_qr)
            zero_q = bool((finite_g & (t_qr == 0.0) & (q_min <= 0.0 <= q_max)).any().item())
            diff = torch.remainder(t_ang - center + 180.0, 360.0) - 180.0
            geom = finite_g & (t_qr > 0.0) & (t_qr >= q_min) & (t_qr <= q_max) & (torch.abs(diff) <= half_w)
            has_geom = bool(geom.any().item())
            if not has_geom:
                zeros_i = np.zeros(n_q_int, dtype=np.int64)
                zeros_f = np.zeros(n_q_int, dtype=np.float64)
                record_compute_execution(
                    "bin_sector_profile",
                    actual_backend="torch_cuda",
                    requested_backend=policy.requested_backend,
                    device_name=policy.selected_device.name,
                    n_pixels=int(img.size),
                )
                return {
                    "q": q_centers,
                    "geometry_counts": zeros_i,
                    "counts": zeros_i.copy(),
                    "sums": zeros_f,
                    "intensity": np.full(n_q_int, np.nan, dtype=np.float64),
                    "coverage": zeros_f.copy(),
                    "flags": {
                        "zero_q_in_window": zero_q,
                        "masked_in_sector": False,
                        "nonfinite_in_sector": False,
                        "has_geometry": False,
                        "has_measured": False,
                    },
                    "backend_used": "torch_cuda",
                    "device_name": policy.selected_device.name,
                    "fallback_reason": None,
                }
            rb = torch.clamp(torch.searchsorted(t_edges, t_qr[geom], right=True) - 1, 0, n_q_int - 1)
            geom_cnt = torch.bincount(rb, minlength=n_q_int).cpu().numpy().astype(np.int64)
            vals = t_img[geom]
            u_sel = t_u[geom]
            f_sel = torch.isfinite(vals)
            meas = u_sel & f_sel
            rb_m = rb[meas]
            cnt = torch.bincount(rb_m, minlength=n_q_int).cpu().numpy().astype(np.int64)
            sums = torch.bincount(rb_m, weights=vals[meas], minlength=n_q_int).cpu().numpy().astype(np.float64)
            intensity = np.full(n_q_int, np.nan, dtype=np.float64)
            np.divide(sums, cnt, out=intensity, where=cnt > 0)
            coverage = np.divide(cnt, geom_cnt, out=np.zeros(n_q_int, dtype=np.float64), where=geom_cnt > 0)
            record_compute_execution(
                "bin_sector_profile",
                actual_backend="torch_cuda",
                requested_backend=policy.requested_backend,
                device_name=policy.selected_device.name,
                n_pixels=int(img.size),
            )
            return {
                "q": q_centers,
                "geometry_counts": geom_cnt,
                "counts": cnt,
                "sums": sums,
                "intensity": intensity,
                "coverage": coverage,
                "flags": {
                    "zero_q_in_window": zero_q,
                    "masked_in_sector": bool((~u_sel).any().item()),
                    "nonfinite_in_sector": bool((~f_sel).any().item()),
                    "has_geometry": True,
                    "has_measured": bool(meas.any().item()),
                },
                "backend_used": "torch_cuda",
                "device_name": policy.selected_device.name,
                "fallback_reason": None,
            }
        except _NON_FALLBACK_ERRORS:
            raise
        except Exception as exc:
            if _should_propagate_gpu_error(policy, exc):
                raise
            runtime_fallback = "torch_cuda_runtime_error"

    if policy.effective_backend == "opencl" and policy.selected_device is not None:
        try:
            rt = _get_opencl_runtime(policy.selected_device)
            cl = rt.cl
            mf = cl.mem_flags
            usable_u8 = np.ascontiguousarray(usable, dtype=np.uint8)
            n_pixels = int(img.size)
            with rt.lock:
                qx_key = None if geometry_fingerprint is None else ("qx", geometry_fingerprint, qx_arr.shape)
                qy_key = None if geometry_fingerprint is None else ("qy", geometry_fingerprint, qy_arr.shape)
                b_img = rt.get_or_upload_buffer(img)
                b_qx = rt.get_or_upload_buffer(qx_arr, cache_key=qx_key, allow_readonly_cache=True)
                b_qy = rt.get_or_upload_buffer(qy_arr, cache_key=qy_key, allow_readonly_cache=True)
                b_u = rt.get_or_upload_buffer(usable_u8)
                b_edges = rt.get_or_upload_buffer(edges)
                b_gc = cl.Buffer(rt.ctx, mf.READ_WRITE | mf.COPY_HOST_PTR, hostbuf=np.zeros(n_q_int, dtype=np.uint64))
                b_cnt = cl.Buffer(rt.ctx, mf.READ_WRITE | mf.COPY_HOST_PTR, hostbuf=np.zeros(n_q_int, dtype=np.uint64))
                b_sum = cl.Buffer(rt.ctx, mf.READ_WRITE | mf.COPY_HOST_PTR, hostbuf=np.zeros(n_q_int, dtype=np.float64))
                b_flg = cl.Buffer(rt.ctx, mf.READ_WRITE | mf.COPY_HOST_PTR, hostbuf=np.zeros(1, dtype=np.uint32))

                wg = 256
                n_groups = max(1, min(128, (n_pixels + wg - 1) // wg))
                use_local = (n_q_int * 24 + 64) <= rt.local_mem_bytes
                if use_local:
                    rt.kernels["bin_sector_local_f64"](
                        rt.queue,
                        (n_groups * wg,),
                        (wg,),
                        b_img,
                        b_qx,
                        b_qy,
                        b_u,
                        b_edges,
                        np.uint64(n_pixels),
                        np.float64(q_min),
                        np.float64(q_max),
                        np.float64(center),
                        np.float64(half_w),
                        np.int32(n_q_int),
                        b_gc,
                        b_cnt,
                        b_sum,
                        b_flg,
                        cl.LocalMemory(n_q_int * 8),
                        cl.LocalMemory(n_q_int * 8),
                        cl.LocalMemory(n_q_int * 8),
                    )
                else:
                    rt.kernels["bin_sector_global_f64"](
                        rt.queue,
                        (n_groups * wg,),
                        (wg,),
                        b_img,
                        b_qx,
                        b_qy,
                        b_u,
                        b_edges,
                        np.uint64(n_pixels),
                        np.float64(q_min),
                        np.float64(q_max),
                        np.float64(center),
                        np.float64(half_w),
                        np.int32(n_q_int),
                        b_gc,
                        b_cnt,
                        b_sum,
                        b_flg,
                    )
                out_gc = np.empty(n_q_int, dtype=np.uint64)
                out_c = np.empty(n_q_int, dtype=np.uint64)
                out_s = np.empty(n_q_int, dtype=np.float64)
                out_f = np.empty(1, dtype=np.uint32)
                cl.enqueue_copy(rt.queue, out_gc, b_gc)
                cl.enqueue_copy(rt.queue, out_c, b_cnt)
                cl.enqueue_copy(rt.queue, out_s, b_sum)
                cl.enqueue_copy(rt.queue, out_f, b_flg)
                rt.queue.finish()

            geom_cnt = out_gc.astype(np.int64)
            cnt = out_c.astype(np.int64)
            flag_bits = int(out_f[0])
            has_geom = bool(np.any(geom_cnt > 0))
            intensity = np.full(n_q_int, np.nan, dtype=np.float64)
            np.divide(out_s, cnt, out=intensity, where=cnt > 0)
            coverage = np.divide(
                cnt, geom_cnt, out=np.zeros(n_q_int, dtype=np.float64), where=geom_cnt > 0
            )
            record_compute_execution(
                "bin_sector_profile",
                actual_backend="opencl",
                requested_backend=policy.requested_backend,
                device_name=policy.selected_device.name,
                n_pixels=n_pixels,
            )
            return {
                "q": q_centers,
                "geometry_counts": geom_cnt,
                "counts": cnt,
                "sums": out_s,
                "intensity": intensity,
                "coverage": coverage,
                "flags": {
                    "zero_q_in_window": bool(flag_bits & 1),
                    "masked_in_sector": bool(flag_bits & 2),
                    "nonfinite_in_sector": bool(flag_bits & 4),
                    "has_geometry": has_geom,
                    "has_measured": bool(flag_bits & 8),
                },
                "backend_used": "opencl",
                "device_name": policy.selected_device.name,
                "fallback_reason": None,
            }
        except _NON_FALLBACK_ERRORS:
            raise
        except Exception as exc:
            if _should_propagate_gpu_error(policy, exc):
                raise
            runtime_fallback = "opencl_runtime_error"

    out = _cpu_bin_sector_profile(
        img,
        qx_arr,
        qy_arr,
        q_min=float(q_min),
        q_max=float(q_max),
        azimuth_center_deg=float(azimuth_center_deg),
        azimuth_half_width_deg=float(azimuth_half_width_deg),
        n_q=n_q_int,
        usable=usable,
        edges=edges,
    )
    reason = runtime_fallback or "no_compatible_gpu"
    out["device_name"] = None
    out["fallback_reason"] = reason
    record_compute_execution(
        "bin_sector_profile",
        actual_backend="cpu",
        requested_backend=policy.requested_backend,
        device_name=None,
        fallback_reason=reason,
        n_pixels=int(img.size),
    )
    return out


# ---------------------------------------------------------------------------
# Kernel 2: 2D Azimuthal Binning (azimuthal_analysis, observables, physics)
# ---------------------------------------------------------------------------

def _cpu_bin_azimuthal_profile(
    img: Any,
    qx: Any,
    qy: Any,
    usable: Any,
    *,
    q_min: float,
    q_max: float,
    n_bins: int,
    angle_range: str,
    statistic: str,
    exclude_zero_q: bool,
    require_finite_val_for_cand: bool,
) -> dict[str, Any]:
    import numpy as np

    q = np.hypot(qx, qy)
    finite_geom = np.isfinite(qx) & np.isfinite(qy) & np.isfinite(q)
    has_finite_geom = bool(np.any(finite_geom))
    cand = finite_geom & (q >= q_min) & (q <= q_max)
    if exclude_zero_q:
        cand &= q > 0.0
    if require_finite_val_for_cand:
        cand &= np.isfinite(img)
    selected = cand & usable & np.isfinite(img)

    if angle_range == "zero_360":
        step = 360.0 / float(n_bins)
        centers = (np.arange(n_bins, dtype=np.float64) + 0.5) * step
        ang_c = np.mod(np.degrees(np.arctan2(qy[cand], qx[cand])), 360.0)
        idx_c = np.clip(np.floor(ang_c * (float(n_bins) / 360.0)).astype(np.int64), 0, n_bins - 1)
        ang_s = np.mod(np.degrees(np.arctan2(qy[selected], qx[selected])), 360.0)
        idx_s = np.clip(np.floor(ang_s * (float(n_bins) / 360.0)).astype(np.int64), 0, n_bins - 1)
    else:
        edges = np.linspace(-np.pi, np.pi, n_bins + 1, dtype=np.float64)
        centers = 0.5 * (edges[:-1] + edges[1:])
        ang_c = np.mod(np.arctan2(qy[cand], qx[cand]) + np.pi, 2.0 * np.pi) - np.pi
        idx_c = np.clip(np.digitize(ang_c, edges, right=False) - 1, 0, n_bins - 1)
        ang_s = np.mod(np.arctan2(qy[selected], qx[selected]) + np.pi, 2.0 * np.pi) - np.pi
        idx_s = np.clip(np.digitize(ang_s, edges, right=False) - 1, 0, n_bins - 1)

    cand_counts = np.bincount(idx_c, minlength=n_bins).astype(np.int64)
    counts = np.bincount(idx_s, minlength=n_bins).astype(np.int64)
    vals_s = img[selected]
    sums = np.bincount(idx_s, weights=vals_s, minlength=n_bins).astype(np.float64)
    intensity = np.full(n_bins, np.nan, dtype=np.float64)
    if statistic == "sum":
        intensity[counts > 0] = sums[counts > 0]
    else:
        np.divide(sums, counts, out=intensity, where=counts > 0)
    coverage = np.divide(
        counts, cand_counts, out=np.zeros(n_bins, dtype=np.float64), where=cand_counts > 0
    )

    qx_s = qx[selected]
    qy_s = qy[selected]
    qcode = (qx_s < 0.0).astype(np.int8) | ((qy_s < 0.0).astype(np.int8) << 1)
    q_cnt = np.bincount(qcode, minlength=4).astype(np.int64)
    q_sum = (
        np.bincount(qcode, weights=vals_s, minlength=4).astype(np.float64)
        if vals_s.size
        else np.zeros(4, dtype=np.float64)
    )
    return {
        "centers": centers,
        "candidate_counts": cand_counts,
        "counts": counts,
        "sums": sums,
        "intensity": intensity,
        "coverage": coverage,
        "quadrant_counts": q_cnt,
        "quadrant_sums": q_sum,
        "has_finite_geometry": has_finite_geom,
        "masked_in_window": bool(np.any(cand & ~usable)),
        "nonfinite_in_window": bool(np.any(cand & ~np.isfinite(img))),
        "backend_used": "cpu",
    }


def gpu_bin_azimuthal_profile(
    image: Any,
    qx: Any,
    qy: Any,
    *,
    q_min: float,
    q_max: float,
    n_bins: int = 360,
    valid_mask: Any = None,
    angle_range: str = "minus_pi_pi",
    statistic: str = "mean",
    exclude_zero_q: bool = True,
    require_finite_val_for_cand: bool = False,
    backend: str | None = None,
    device: str | None = None,
    min_pixels: int | None = None,
    force_gpu: bool | None = None,
    geometry_fingerprint: str | None = None,
) -> dict[str, Any]:
    """Bin 2D pixels inside ``[q_min, q_max]`` into uniform azimuthal bins on GPU/CPU."""

    import numpy as np

    q_lo, q_hi = _validate_q_bounds(q_min, q_max, allow_equal=True)
    n_b = _validate_positive_int("n_bins", n_bins, min_value=1)
    if angle_range not in {"minus_pi_pi", "zero_360"}:
        raise ValueError(f"angle_range must be 'minus_pi_pi' or 'zero_360'; got {angle_range!r}")
    if statistic not in {"mean", "sum"}:
        raise ValueError(f"statistic must be 'mean' or 'sum'; got {statistic!r}")

    img = np.ascontiguousarray(image, dtype=np.float64)
    qx_arr = np.ascontiguousarray(np.broadcast_to(np.asarray(qx, dtype=np.float64), img.shape))
    qy_arr = np.ascontiguousarray(np.broadcast_to(np.asarray(qy, dtype=np.float64), img.shape))
    usable = (
        np.ones(img.shape, dtype=bool)
        if valid_mask is None
        else np.ascontiguousarray(np.broadcast_to(np.asarray(valid_mask, dtype=bool), img.shape))
    )
    q_min = q_lo
    q_max = q_hi
    policy, use_gpu, dispatch_reason = _kernel_dispatch(
        img.size, backend=backend, device=device, min_pixels=min_pixels, force_gpu=force_gpu,
    )
    if not use_gpu:
        out = _cpu_bin_azimuthal_profile(
            img,
            qx_arr,
            qy_arr,
            usable,
            q_min=float(q_min),
            q_max=float(q_max),
            n_bins=n_b,
            angle_range=angle_range,
            statistic=statistic,
            exclude_zero_q=bool(exclude_zero_q),
            require_finite_val_for_cand=bool(require_finite_val_for_cand),
        )
        out["device_name"] = None
        out["fallback_reason"] = dispatch_reason
        record_compute_execution(
            "bin_azimuthal_profile",
            actual_backend="cpu",
            requested_backend=policy.requested_backend,
            device_name=None,
            fallback_reason=dispatch_reason,
            n_pixels=int(img.size),
        )
        return out

    runtime_fallback: str | None = None
    if policy.effective_backend == "opencl" and policy.selected_device is not None:
        try:
            rt = _get_opencl_runtime(policy.selected_device)
            if (n_b * 24 + 128) <= rt.local_mem_bytes:
                cl = rt.cl
                mf = cl.mem_flags
                mode_zero_360 = 1 if angle_range == "zero_360" else 0
                edges = np.linspace(-np.pi, np.pi, n_b + 1, dtype=np.float64)
                centers = (
                    (np.arange(n_b, dtype=np.float64) + 0.5) * (360.0 / float(n_b))
                    if mode_zero_360
                    else 0.5 * (edges[:-1] + edges[1:])
                )
                usable_u8 = np.ascontiguousarray(usable, dtype=np.uint8)
                n_pixels = int(img.size)
                with rt.lock:
                    qx_key = None if geometry_fingerprint is None else ("qx", geometry_fingerprint, qx_arr.shape)
                    qy_key = None if geometry_fingerprint is None else ("qy", geometry_fingerprint, qy_arr.shape)
                    b_img = rt.get_or_upload_buffer(img)
                    b_qx = rt.get_or_upload_buffer(qx_arr, cache_key=qx_key, allow_readonly_cache=True)
                    b_qy = rt.get_or_upload_buffer(qy_arr, cache_key=qy_key, allow_readonly_cache=True)
                    b_u = rt.get_or_upload_buffer(usable_u8)
                    b_edges = rt.get_or_upload_buffer(edges)
                    b_cc = cl.Buffer(rt.ctx, mf.READ_WRITE | mf.COPY_HOST_PTR, hostbuf=np.zeros(n_b, dtype=np.uint64))
                    b_cnt = cl.Buffer(rt.ctx, mf.READ_WRITE | mf.COPY_HOST_PTR, hostbuf=np.zeros(n_b, dtype=np.uint64))
                    b_sum = cl.Buffer(rt.ctx, mf.READ_WRITE | mf.COPY_HOST_PTR, hostbuf=np.zeros(n_b, dtype=np.float64))
                    b_qc = cl.Buffer(rt.ctx, mf.READ_WRITE | mf.COPY_HOST_PTR, hostbuf=np.zeros(4, dtype=np.uint64))
                    b_qs = cl.Buffer(rt.ctx, mf.READ_WRITE | mf.COPY_HOST_PTR, hostbuf=np.zeros(4, dtype=np.float64))
                    b_flg = cl.Buffer(rt.ctx, mf.READ_WRITE | mf.COPY_HOST_PTR, hostbuf=np.zeros(1, dtype=np.uint32))

                    wg = 256
                    n_groups = max(1, min(128, (n_pixels + wg - 1) // wg))
                    rt.kernels["bin_azimuthal_local_f64"](
                        rt.queue,
                        (n_groups * wg,),
                        (wg,),
                        b_img,
                        b_qx,
                        b_qy,
                        b_u,
                        b_edges,
                        np.uint64(n_pixels),
                        np.float64(q_min),
                        np.float64(q_max),
                        np.int32(n_b),
                        np.int32(mode_zero_360),
                        np.int32(1 if exclude_zero_q else 0),
                        np.int32(1 if require_finite_val_for_cand else 0),
                        b_cc,
                        b_cnt,
                        b_sum,
                        b_qc,
                        b_qs,
                        b_flg,
                        cl.LocalMemory(n_b * 8),
                        cl.LocalMemory(n_b * 8),
                        cl.LocalMemory(n_b * 8),
                    )
                    out_cc = np.empty(n_b, dtype=np.uint64)
                    out_c = np.empty(n_b, dtype=np.uint64)
                    out_s = np.empty(n_b, dtype=np.float64)
                    out_qc = np.empty(4, dtype=np.uint64)
                    out_qs = np.empty(4, dtype=np.float64)
                    out_f = np.empty(1, dtype=np.uint32)
                    cl.enqueue_copy(rt.queue, out_cc, b_cc)
                    cl.enqueue_copy(rt.queue, out_c, b_cnt)
                    cl.enqueue_copy(rt.queue, out_s, b_sum)
                    cl.enqueue_copy(rt.queue, out_qc, b_qc)
                    cl.enqueue_copy(rt.queue, out_qs, b_qs)
                    cl.enqueue_copy(rt.queue, out_f, b_flg)
                    rt.queue.finish()

                cand_counts = out_cc.astype(np.int64)
                counts = out_c.astype(np.int64)
                intensity = np.full(n_b, np.nan, dtype=np.float64)
                if statistic == "sum":
                    intensity[counts > 0] = out_s[counts > 0]
                else:
                    np.divide(out_s, counts, out=intensity, where=counts > 0)
                coverage = np.divide(
                    counts, cand_counts, out=np.zeros(n_b, dtype=np.float64), where=cand_counts > 0
                )
                record_compute_execution(
                    "bin_azimuthal_profile",
                    actual_backend="opencl",
                    requested_backend=policy.requested_backend,
                    device_name=policy.selected_device.name,
                    n_pixels=n_pixels,
                )
                return {
                    "centers": centers,
                    "candidate_counts": cand_counts,
                    "counts": counts,
                    "sums": out_s,
                    "intensity": intensity,
                    "coverage": coverage,
                    "quadrant_counts": out_qc.astype(np.int64),
                    "quadrant_sums": out_qs,
                    "has_finite_geometry": bool(int(out_f[0]) & 1),
                    "masked_in_window": bool(int(out_f[0]) & 2),
                    "nonfinite_in_window": bool(int(out_f[0]) & 4),
                    "backend_used": "opencl",
                    "device_name": policy.selected_device.name,
                    "fallback_reason": None,
                }
            runtime_fallback = "opencl_local_mem_exceeded"
        except _NON_FALLBACK_ERRORS:
            raise
        except Exception as exc:
            if _should_propagate_gpu_error(policy, exc):
                raise
            runtime_fallback = "opencl_runtime_error"

    if policy.effective_backend in {"cupy", "torch_cuda"} and policy.selected_device is not None:
        try:
            if policy.effective_backend == "cupy":
                import cupy as cp  # type: ignore[import-not-found]

                with cp.cuda.Device(policy.selected_device.device_index):
                    d_img = cp.asarray(img)
                    d_qx = cp.asarray(qx_arr)
                    d_qy = cp.asarray(qy_arr)
                    d_u = cp.asarray(usable)
                    d_q = cp.hypot(d_qx, d_qy)
                    finite_g = cp.isfinite(d_qx) & cp.isfinite(d_qy) & cp.isfinite(d_q)
                    has_fg = bool(cp.any(finite_g).item())
                    cand = finite_g & (d_q >= q_min) & (d_q <= q_max)
                    if exclude_zero_q:
                        cand &= d_q > 0.0
                    if require_finite_val_for_cand:
                        cand &= cp.isfinite(d_img)
                    sel = cand & d_u & cp.isfinite(d_img)
                    if angle_range == "zero_360":
                        centers = (np.arange(n_b, dtype=np.float64) + 0.5) * (360.0 / float(n_b))
                        ac = cp.mod(cp.degrees(cp.arctan2(d_qy[cand], d_qx[cand])), 360.0)
                        ic = cp.clip(cp.floor(ac * (float(n_b) / 360.0)).astype(cp.int64), 0, n_b - 1)
                        as_ = cp.mod(cp.degrees(cp.arctan2(d_qy[sel], d_qx[sel])), 360.0)
                        is_ = cp.clip(cp.floor(as_ * (float(n_b) / 360.0)).astype(cp.int64), 0, n_b - 1)
                    else:
                        edges = np.linspace(-np.pi, np.pi, n_b + 1, dtype=np.float64)
                        centers = 0.5 * (edges[:-1] + edges[1:])
                        d_edges = cp.asarray(edges)
                        ac = cp.mod(cp.arctan2(d_qy[cand], d_qx[cand]) + np.pi, 2.0 * np.pi) - np.pi
                        ic = cp.clip(cp.searchsorted(d_edges, ac, side="right") - 1, 0, n_b - 1)
                        as_ = cp.mod(cp.arctan2(d_qy[sel], d_qx[sel]) + np.pi, 2.0 * np.pi) - np.pi
                        is_ = cp.clip(cp.searchsorted(d_edges, as_, side="right") - 1, 0, n_b - 1)
                    vals_s = d_img[sel]
                    cand_counts = cp.asnumpy(cp.bincount(ic, minlength=n_b)).astype(np.int64)
                    counts = cp.asnumpy(cp.bincount(is_, minlength=n_b)).astype(np.int64)
                    sums = cp.asnumpy(cp.bincount(is_, weights=vals_s, minlength=n_b)).astype(np.float64)
                    qcode = (d_qx[sel] < 0.0).astype(cp.int64) | ((d_qy[sel] < 0.0).astype(cp.int64) << 1)
                    q_cnt = cp.asnumpy(cp.bincount(qcode, minlength=4)).astype(np.int64)
                    q_sum = cp.asnumpy(cp.bincount(qcode, weights=vals_s, minlength=4)).astype(np.float64)
                    masked_win = bool(cp.any(cand & ~d_u).item())
                    nonfin_win = bool(cp.any(cand & ~cp.isfinite(d_img)).item())
            else:
                import torch  # type: ignore[import-not-found]

                dev = torch.device(f"cuda:{policy.selected_device.device_index}")
                t_img = torch.as_tensor(img, dtype=torch.float64, device=dev)
                t_qx = torch.as_tensor(qx_arr, dtype=torch.float64, device=dev)
                t_qy = torch.as_tensor(qy_arr, dtype=torch.float64, device=dev)
                t_u = torch.as_tensor(usable, dtype=torch.bool, device=dev)
                t_q = torch.hypot(t_qx, t_qy)
                finite_g = torch.isfinite(t_qx) & torch.isfinite(t_qy) & torch.isfinite(t_q)
                has_fg = bool(finite_g.any().item())
                cand = finite_g & (t_q >= q_min) & (t_q <= q_max)
                if exclude_zero_q:
                    cand &= t_q > 0.0
                if require_finite_val_for_cand:
                    cand &= torch.isfinite(t_img)
                sel = cand & t_u & torch.isfinite(t_img)
                if angle_range == "zero_360":
                    centers = (np.arange(n_b, dtype=np.float64) + 0.5) * (360.0 / float(n_b))
                    ac = torch.remainder(torch.rad2deg(torch.atan2(t_qy[cand], t_qx[cand])), 360.0)
                    ic = torch.clamp(torch.floor(ac * (float(n_b) / 360.0)).to(torch.int64), 0, n_b - 1)
                    as_ = torch.remainder(torch.rad2deg(torch.atan2(t_qy[sel], t_qx[sel])), 360.0)
                    is_ = torch.clamp(torch.floor(as_ * (float(n_b) / 360.0)).to(torch.int64), 0, n_b - 1)
                else:
                    edges = np.linspace(-np.pi, np.pi, n_b + 1, dtype=np.float64)
                    centers = 0.5 * (edges[:-1] + edges[1:])
                    t_edges = torch.as_tensor(edges, dtype=torch.float64, device=dev)
                    ac = torch.remainder(torch.atan2(t_qy[cand], t_qx[cand]) + math.pi, 2.0 * math.pi) - math.pi
                    ic = torch.clamp(torch.searchsorted(t_edges, ac, right=True) - 1, 0, n_b - 1)
                    as_ = torch.remainder(torch.atan2(t_qy[sel], t_qx[sel]) + math.pi, 2.0 * math.pi) - math.pi
                    is_ = torch.clamp(torch.searchsorted(t_edges, as_, right=True) - 1, 0, n_b - 1)
                vals_s = t_img[sel]
                cand_counts = torch.bincount(ic, minlength=n_b).cpu().numpy().astype(np.int64)
                counts = torch.bincount(is_, minlength=n_b).cpu().numpy().astype(np.int64)
                sums = torch.bincount(is_, weights=vals_s, minlength=n_b).cpu().numpy().astype(np.float64)
                qcode = (t_qx[sel] < 0.0).to(torch.int64) | ((t_qy[sel] < 0.0).to(torch.int64) << 1)
                q_cnt = torch.bincount(qcode, minlength=4).cpu().numpy().astype(np.int64)
                q_sum = torch.bincount(qcode, weights=vals_s, minlength=4).cpu().numpy().astype(np.float64)
                masked_win = bool((cand & ~t_u).any().item())
                nonfin_win = bool((cand & ~torch.isfinite(t_img)).any().item())

            intensity = np.full(n_b, np.nan, dtype=np.float64)
            if statistic == "sum":
                intensity[counts > 0] = sums[counts > 0]
            else:
                np.divide(sums, counts, out=intensity, where=counts > 0)
            coverage = np.divide(
                counts, cand_counts, out=np.zeros(n_b, dtype=np.float64), where=cand_counts > 0
            )
            record_compute_execution(
                "bin_azimuthal_profile",
                actual_backend=policy.effective_backend,
                requested_backend=policy.requested_backend,
                device_name=policy.selected_device.name,
                n_pixels=int(img.size),
            )
            return {
                "centers": centers,
                "candidate_counts": cand_counts,
                "counts": counts,
                "sums": sums,
                "intensity": intensity,
                "coverage": coverage,
                "quadrant_counts": q_cnt,
                "quadrant_sums": q_sum,
                "has_finite_geometry": has_fg,
                "masked_in_window": masked_win,
                "nonfinite_in_window": nonfin_win,
                "backend_used": policy.effective_backend,
                "device_name": policy.selected_device.name,
                "fallback_reason": None,
            }
        except _NON_FALLBACK_ERRORS:
            raise
        except Exception as exc:
            if _should_propagate_gpu_error(policy, exc):
                raise
            runtime_fallback = f"{policy.effective_backend}_runtime_error"

    out = _cpu_bin_azimuthal_profile(
        img,
        qx_arr,
        qy_arr,
        usable,
        q_min=float(q_min),
        q_max=float(q_max),
        n_bins=n_b,
        angle_range=angle_range,
        statistic=statistic,
        exclude_zero_q=bool(exclude_zero_q),
        require_finite_val_for_cand=bool(require_finite_val_for_cand),
    )
    reason = runtime_fallback or "no_compatible_gpu"
    out["device_name"] = None
    out["fallback_reason"] = reason
    record_compute_execution(
        "bin_azimuthal_profile",
        actual_backend="cpu",
        requested_backend=policy.requested_backend,
        device_name=None,
        fallback_reason=reason,
        n_pixels=int(img.size),
    )
    return out


# ---------------------------------------------------------------------------
# Kernel 3: 2D Polar / Annular Binning (annular_trace & _azimuthal_peak_ridges)
# ---------------------------------------------------------------------------

def _cpu_polar_bin_2d(
    values: Any,
    q: Any,
    angle: Any,
    valid: Any,
    *,
    q_min: float,
    q_max: float,
    n_q: int,
    n_angle: int,
) -> dict[str, Any]:
    import numpy as np

    q_span = max(float(q_max) - float(q_min), float(np.finfo(float).eps))
    q_idx_f = (q - float(q_min)) / q_span * int(n_q)
    q_idx = np.clip(
        np.floor(np.where(np.isfinite(q_idx_f), q_idx_f, 0.0)).astype(np.int64),
        0,
        int(n_q) - 1,
    )
    a_idx_f = (angle + np.pi) / (2.0 * np.pi) * int(n_angle)
    a_idx = np.clip(
        np.floor(np.where(np.isfinite(a_idx_f), a_idx_f, 0.0)).astype(np.int64),
        0,
        int(n_angle) - 1,
    )
    candidate = np.isfinite(q) & np.isfinite(angle) & (q >= q_min) & (q <= q_max)
    selected = candidate & valid & np.isfinite(values)
    flat_c = q_idx[candidate] * int(n_angle) + a_idx[candidate]
    flat_s = q_idx[selected] * int(n_angle) + a_idx[selected]
    total = int(n_q) * int(n_angle)
    cand_counts = np.bincount(flat_c, minlength=total).astype(np.int64).reshape(int(n_q), int(n_angle))
    counts = np.bincount(flat_s, minlength=total).astype(np.int64).reshape(int(n_q), int(n_angle))
    sums = np.bincount(flat_s, weights=values[selected], minlength=total).astype(np.float64).reshape(
        int(n_q), int(n_angle)
    )
    profile = np.divide(
        sums,
        counts,
        out=np.full((int(n_q), int(n_angle)), np.nan, dtype=np.float64),
        where=counts > 0,
    )
    coverage = np.divide(
        counts,
        cand_counts,
        out=np.zeros_like(profile),
        where=cand_counts > 0,
    )
    return {
        "candidate_counts": cand_counts,
        "counts": counts,
        "sums": sums,
        "profile": profile,
        "coverage": coverage,
        "backend_used": "cpu",
    }


def gpu_polar_bin_2d(
    values: Any,
    q: Any,
    angle: Any,
    valid: Any,
    *,
    q_min: float,
    q_max: float,
    n_q: int,
    n_angle: int,
    backend: str | None = None,
    device: str | None = None,
    min_pixels: int | None = None,
    force_gpu: bool | None = None,
    geometry_fingerprint: str | None = None,
) -> dict[str, Any]:
    """Bin 2D detector pixels into an ``(n_q, n_angle)`` polar grid on GPU or CPU.

    Matches :func:`butterfly_saxs._observables_ridges._azimuthal_peak_ridges`
    binning semantics identically (``q`` in ``[q_min, q_max]``, ``angle`` in ``[-pi, pi]``).
    """

    import numpy as np

    q_lo, q_hi = _validate_q_bounds(q_min, q_max, allow_equal=True)
    nq = _validate_positive_int("n_q", n_q, min_value=1)
    na = _validate_positive_int("n_angle", n_angle, min_value=1)

    val_arr = np.ascontiguousarray(values, dtype=np.float64).ravel()
    q_arr = np.ascontiguousarray(q, dtype=np.float64).ravel()
    ang_arr = np.ascontiguousarray(angle, dtype=np.float64).ravel()
    valid_arr = np.ascontiguousarray(valid, dtype=bool).ravel()
    if not (val_arr.size == q_arr.size == ang_arr.size == valid_arr.size):
        raise ValueError(
            "values, q, angle, and valid must have identical element counts; "
            f"got {(val_arr.size, q_arr.size, ang_arr.size, valid_arr.size)}"
        )
    q_min = q_lo
    q_max = q_hi
    total = nq * na

    policy, use_gpu, dispatch_reason = _kernel_dispatch(
        val_arr.size, backend=backend, device=device, min_pixels=min_pixels, force_gpu=force_gpu,
    )
    if not use_gpu:
        out = _cpu_polar_bin_2d(
            val_arr, q_arr, ang_arr, valid_arr, q_min=float(q_min), q_max=float(q_max), n_q=nq, n_angle=na
        )
        out["device_name"] = None
        out["fallback_reason"] = dispatch_reason
        record_compute_execution(
            "polar_bin_2d",
            actual_backend="cpu",
            requested_backend=policy.requested_backend,
            device_name=None,
            fallback_reason=dispatch_reason,
            n_pixels=int(val_arr.size),
        )
        return out

    runtime_fallback: str | None = None
    if policy.effective_backend == "cupy" and policy.selected_device is not None:
        try:
            import cupy as cp  # type: ignore[import-not-found]

            with cp.cuda.Device(policy.selected_device.device_index):
                dv = cp.asarray(val_arr)
                dq = cp.asarray(q_arr)
                da = cp.asarray(ang_arr)
                dm = cp.asarray(valid_arr)
                q_span = max(float(q_max) - float(q_min), float(np.finfo(float).eps))
                cand = cp.isfinite(dq) & cp.isfinite(da) & (dq >= q_min) & (dq <= q_max)
                sel = cand & dm & cp.isfinite(dv)
                qc = cp.clip(cp.floor((dq[cand] - q_min) / q_span * nq).astype(cp.int64), 0, nq - 1)
                ac = cp.clip(cp.floor((da[cand] + np.pi) / (2.0 * np.pi) * na).astype(cp.int64), 0, na - 1)
                qs = cp.clip(cp.floor((dq[sel] - q_min) / q_span * nq).astype(cp.int64), 0, nq - 1)
                as_ = cp.clip(cp.floor((da[sel] + np.pi) / (2.0 * np.pi) * na).astype(cp.int64), 0, na - 1)
                cand_counts = cp.asnumpy(cp.bincount(qc * na + ac, minlength=total)).astype(np.int64).reshape(nq, na)
                counts = cp.asnumpy(cp.bincount(qs * na + as_, minlength=total)).astype(np.int64).reshape(nq, na)
                sums = cp.asnumpy(cp.bincount(qs * na + as_, weights=dv[sel], minlength=total)).astype(np.float64).reshape(nq, na)
            profile = np.divide(sums, counts, out=np.full((nq, na), np.nan, dtype=np.float64), where=counts > 0)
            coverage = np.divide(counts, cand_counts, out=np.zeros_like(profile), where=cand_counts > 0)
            record_compute_execution(
                "polar_bin_2d",
                actual_backend="cupy",
                requested_backend=policy.requested_backend,
                device_name=policy.selected_device.name,
                n_pixels=int(val_arr.size),
            )
            return {
                "candidate_counts": cand_counts,
                "counts": counts,
                "sums": sums,
                "profile": profile,
                "coverage": coverage,
                "backend_used": "cupy",
                "device_name": policy.selected_device.name,
                "fallback_reason": None,
            }
        except _NON_FALLBACK_ERRORS:
            raise
        except Exception as exc:
            if _should_propagate_gpu_error(policy, exc):
                raise
            runtime_fallback = "cupy_runtime_error"

    if policy.effective_backend == "torch_cuda" and policy.selected_device is not None:
        try:
            import torch  # type: ignore[import-not-found]

            dev = torch.device(f"cuda:{policy.selected_device.device_index}")
            tv = torch.as_tensor(val_arr, dtype=torch.float64, device=dev)
            tq = torch.as_tensor(q_arr, dtype=torch.float64, device=dev)
            ta = torch.as_tensor(ang_arr, dtype=torch.float64, device=dev)
            tm = torch.as_tensor(valid_arr, dtype=torch.bool, device=dev)
            q_span = max(float(q_max) - float(q_min), float(np.finfo(float).eps))
            cand = torch.isfinite(tq) & torch.isfinite(ta) & (tq >= q_min) & (tq <= q_max)
            sel = cand & tm & torch.isfinite(tv)
            qc = torch.clamp(torch.floor((tq[cand] - q_min) / q_span * nq).to(torch.int64), 0, nq - 1)
            ac = torch.clamp(torch.floor((ta[cand] + math.pi) / (2.0 * math.pi) * na).to(torch.int64), 0, na - 1)
            qs = torch.clamp(torch.floor((tq[sel] - q_min) / q_span * nq).to(torch.int64), 0, nq - 1)
            as_ = torch.clamp(torch.floor((ta[sel] + math.pi) / (2.0 * math.pi) * na).to(torch.int64), 0, na - 1)
            cand_counts = torch.bincount(qc * na + ac, minlength=total).cpu().numpy().astype(np.int64).reshape(nq, na)
            counts = torch.bincount(qs * na + as_, minlength=total).cpu().numpy().astype(np.int64).reshape(nq, na)
            sums = torch.bincount(qs * na + as_, weights=tv[sel], minlength=total).cpu().numpy().astype(np.float64).reshape(nq, na)
            profile = np.divide(sums, counts, out=np.full((nq, na), np.nan, dtype=np.float64), where=counts > 0)
            coverage = np.divide(counts, cand_counts, out=np.zeros_like(profile), where=cand_counts > 0)
            record_compute_execution(
                "polar_bin_2d",
                actual_backend="torch_cuda",
                requested_backend=policy.requested_backend,
                device_name=policy.selected_device.name,
                n_pixels=int(val_arr.size),
            )
            return {
                "candidate_counts": cand_counts,
                "counts": counts,
                "sums": sums,
                "profile": profile,
                "coverage": coverage,
                "backend_used": "torch_cuda",
                "device_name": policy.selected_device.name,
                "fallback_reason": None,
            }
        except _NON_FALLBACK_ERRORS:
            raise
        except Exception as exc:
            if _should_propagate_gpu_error(policy, exc):
                raise
            runtime_fallback = "torch_cuda_runtime_error"

    if policy.effective_backend == "opencl" and policy.selected_device is not None:
        try:
            rt = _get_opencl_runtime(policy.selected_device)
            cl = rt.cl
            mf = cl.mem_flags
            valid_u8 = np.ascontiguousarray(valid_arr, dtype=np.uint8)
            n_pixels = int(val_arr.size)
            with rt.lock:
                q_key = None if geometry_fingerprint is None else ("q", geometry_fingerprint, q_arr.shape)
                a_key = None if geometry_fingerprint is None else ("ang", geometry_fingerprint, ang_arr.shape)
                b_val = rt.get_or_upload_buffer(val_arr)
                b_q = rt.get_or_upload_buffer(q_arr, cache_key=q_key, allow_readonly_cache=True)
                b_ang = rt.get_or_upload_buffer(ang_arr, cache_key=a_key, allow_readonly_cache=True)
                b_v = rt.get_or_upload_buffer(valid_u8)
                b_cc = cl.Buffer(rt.ctx, mf.READ_WRITE | mf.COPY_HOST_PTR, hostbuf=np.zeros(total, dtype=np.uint64))
                b_cnt = cl.Buffer(rt.ctx, mf.READ_WRITE | mf.COPY_HOST_PTR, hostbuf=np.zeros(total, dtype=np.uint64))
                b_sum = cl.Buffer(rt.ctx, mf.READ_WRITE | mf.COPY_HOST_PTR, hostbuf=np.zeros(total, dtype=np.float64))
                wg = 256
                n_groups = max(1, min(256, (n_pixels + wg - 1) // wg))
                rt.kernels["bin_polar_2d_f64"](
                    rt.queue,
                    (n_groups * wg,),
                    (wg,),
                    b_val,
                    b_q,
                    b_ang,
                    b_v,
                    np.uint64(n_pixels),
                    np.float64(q_min),
                    np.float64(q_max),
                    np.int32(nq),
                    np.int32(na),
                    b_cc,
                    b_cnt,
                    b_sum,
                )
                out_cc = np.empty(total, dtype=np.uint64)
                out_c = np.empty(total, dtype=np.uint64)
                out_s = np.empty(total, dtype=np.float64)
                cl.enqueue_copy(rt.queue, out_cc, b_cc)
                cl.enqueue_copy(rt.queue, out_c, b_cnt)
                cl.enqueue_copy(rt.queue, out_s, b_sum)
                rt.queue.finish()

            cand_counts = out_cc.astype(np.int64).reshape(nq, na)
            counts = out_c.astype(np.int64).reshape(nq, na)
            sums = out_s.reshape(nq, na)
            profile = np.divide(sums, counts, out=np.full((nq, na), np.nan, dtype=np.float64), where=counts > 0)
            coverage = np.divide(counts, cand_counts, out=np.zeros_like(profile), where=cand_counts > 0)
            record_compute_execution(
                "polar_bin_2d",
                actual_backend="opencl",
                requested_backend=policy.requested_backend,
                device_name=policy.selected_device.name,
                n_pixels=n_pixels,
            )
            return {
                "candidate_counts": cand_counts,
                "counts": counts,
                "sums": sums,
                "profile": profile,
                "coverage": coverage,
                "backend_used": "opencl",
                "device_name": policy.selected_device.name,
                "fallback_reason": None,
            }
        except _NON_FALLBACK_ERRORS:
            raise
        except Exception as exc:
            if _should_propagate_gpu_error(policy, exc):
                raise
            runtime_fallback = "opencl_runtime_error"

    out = _cpu_polar_bin_2d(
        val_arr, q_arr, ang_arr, valid_arr, q_min=float(q_min), q_max=float(q_max), n_q=nq, n_angle=na
    )
    reason = runtime_fallback or "no_compatible_gpu"
    out["device_name"] = None
    out["fallback_reason"] = reason
    record_compute_execution(
        "polar_bin_2d",
        actual_backend="cpu",
        requested_backend=policy.requested_backend,
        device_name=None,
        fallback_reason=reason,
        n_pixels=int(val_arr.size),
    )
    return out


# ---------------------------------------------------------------------------
# Kernel 4: Multi-Sector Overlapping Radial Binning (sector_peaks.py)
# ---------------------------------------------------------------------------

def _cpu_bin_multi_sector_profiles(
    q_values: Any,
    angle_deg_values: Any,
    image_values: Any,
    finite_intensity: Any,
    q_edges: Any,
    sector_centers_deg: Any,
    half_width_tol: float,
) -> dict[str, Any]:
    import numpy as np

    n_q = int(q_edges.size - 1)
    n_s = int(sector_centers_deg.size)
    bin_values = np.clip(np.searchsorted(q_edges, q_values, side="right") - 1, 0, n_q - 1).astype(
        np.int64, copy=False
    )
    geom_counts = np.zeros((n_s, n_q), dtype=np.int64)
    raw_counts = np.zeros((n_s, n_q), dtype=np.int64)
    raw_sums = np.zeros((n_s, n_q), dtype=np.float64)
    for s_idx, centre in enumerate(sector_centers_deg):
        delta = np.abs((angle_deg_values - float(centre) + 180.0) % 360.0 - 180.0)
        geometric = delta <= half_width_tol
        geom_counts[s_idx] = np.bincount(bin_values[geometric], minlength=n_q).astype(np.int64)
        measured = geometric & finite_intensity
        mq = bin_values[measured]
        raw_counts[s_idx] = np.bincount(mq, minlength=n_q).astype(np.int64)
        raw_sums[s_idx] = np.bincount(mq, weights=image_values[measured], minlength=n_q).astype(np.float64)
    return {
        "geometry_counts": geom_counts,
        "raw_counts": raw_counts,
        "raw_sums": raw_sums,
        "backend_used": "cpu",
    }


def gpu_bin_multi_sector_profiles(
    q_values: Any,
    angle_deg_values: Any,
    image_values: Any,
    finite_intensity: Any,
    *,
    q_edges: Any,
    sector_centers_deg: Any,
    sector_width_deg: float,
    backend: str | None = None,
    device: str | None = None,
    min_pixels: int | None = None,
    force_gpu: bool | None = None,
) -> dict[str, Any]:
    """Compute all overlapping radial-sector histograms in a single GPU pass."""

    import numpy as np

    sec_width = _validate_finite_float("sector_width_deg", sector_width_deg, min_value=0.0)
    qv = np.ascontiguousarray(q_values, dtype=np.float64).ravel()
    av = np.ascontiguousarray(angle_deg_values, dtype=np.float64).ravel()
    iv = np.ascontiguousarray(image_values, dtype=np.float64).ravel()
    fv = np.ascontiguousarray(finite_intensity, dtype=bool).ravel()
    if not (qv.size == av.size == iv.size == fv.size):
        raise ValueError(
            "q_values, angle_deg_values, image_values, and finite_intensity must have identical "
            f"lengths; got {(qv.size, av.size, iv.size, fv.size)}"
        )
    edges = np.ascontiguousarray(q_edges, dtype=np.float64).ravel()
    centres = np.ascontiguousarray(sector_centers_deg, dtype=np.float64).ravel()
    if edges.size > 0 and not np.all(np.isfinite(edges)):
        raise ValueError("q_edges must contain only finite values")
    if edges.size >= 2 and np.any(np.diff(edges) <= 0.0):
        raise ValueError("q_edges must be strictly increasing")
    if centres.size > 0 and not np.all(np.isfinite(centres)):
        raise ValueError("sector_centers_deg must contain only finite values")
    n_q = int(edges.size - 1)
    n_s = int(centres.size)
    half_width_tol = 0.5 * sec_width + 1e-12

    if qv.size == 0 or n_q <= 0 or n_s <= 0:
        req = _current_requested_backend(backend)
        record_compute_execution(
            "bin_multi_sector_profiles",
            actual_backend="cpu",
            requested_backend=req,
            device_name=None,
            fallback_reason="empty_input",
            n_pixels=0,
        )
        return {
            "geometry_counts": np.zeros((max(n_s, 0), max(n_q, 0)), dtype=np.int64),
            "raw_counts": np.zeros((max(n_s, 0), max(n_q, 0)), dtype=np.int64),
            "raw_sums": np.zeros((max(n_s, 0), max(n_q, 0)), dtype=np.float64),
            "backend_used": "cpu",
            "device_name": None,
            "fallback_reason": "empty_input",
        }

    # Effective work scales with n_window * n_sectors; allow offload once total ops >= min_pixels.
    effective_work = int(qv.size) * max(1, n_s // 4)
    policy, use_gpu, dispatch_reason = _kernel_dispatch(
        effective_work, backend=backend, device=device, min_pixels=min_pixels, force_gpu=force_gpu,
    )
    if not use_gpu:
        out = _cpu_bin_multi_sector_profiles(qv, av, iv, fv, edges, centres, half_width_tol)
        out["device_name"] = None
        out["fallback_reason"] = dispatch_reason
        record_compute_execution(
            "bin_multi_sector_profiles",
            actual_backend="cpu",
            requested_backend=policy.requested_backend,
            device_name=None,
            fallback_reason=dispatch_reason,
            n_pixels=int(qv.size),
        )
        return out

    runtime_fallback: str | None = None
    if policy.effective_backend == "cupy" and policy.selected_device is not None:
        try:
            import cupy as cp  # type: ignore[import-not-found]

            with cp.cuda.Device(policy.selected_device.device_index):
                d_qv = cp.asarray(qv)
                d_av = cp.asarray(av)
                d_iv = cp.asarray(iv)
                d_fv = cp.asarray(fv)
                d_edges = cp.asarray(edges)
                bin_vals = cp.clip(cp.searchsorted(d_edges, d_qv, side="right") - 1, 0, n_q - 1).astype(cp.int64)
                # Chunk sectors dynamically to stay well inside 65% of available discrete VRAM
                sec_chunk = compute_vram_batch_size(
                    qv.size,
                    bytes_per_element=24,
                    min_batch=1,
                    max_batch=max(1, n_s),
                    policy=policy,
                )
                sec_chunk = max(1, min(sec_chunk, n_s))
                geom_counts = np.zeros((n_s, n_q), dtype=np.int64)
                raw_counts = np.zeros((n_s, n_q), dtype=np.int64)
                raw_sums = np.zeros((n_s, n_q), dtype=np.float64)
                s_idx = 0
                while s_idx < n_s:
                    s_end = min(n_s, s_idx + sec_chunk)
                    sc = s_end - s_idx
                    try:
                        d_centres = cp.asarray(centres[s_idx:s_end])[:, None]
                        delta = cp.abs(cp.mod(d_av[None, :] - d_centres + 180.0, 360.0) - 180.0)
                        geom = delta <= half_width_tol
                        s_rows, p_cols = cp.nonzero(geom)
                        tot_sc = sc * n_q
                        if s_rows.size > 0:
                            flat_g = s_rows * n_q + bin_vals[p_cols]
                            geom_counts[s_idx:s_end] = (
                                cp.asnumpy(cp.bincount(flat_g, minlength=tot_sc))
                                .astype(np.int64)
                                .reshape(sc, n_q)
                            )
                            meas = d_fv[p_cols]
                            if bool(cp.any(meas).item()):
                                flat_m = s_rows[meas] * n_q + bin_vals[p_cols[meas]]
                                vals_m = d_iv[p_cols[meas]]
                                # Deterministic zero-atomic per-segment FP64 reduction after stable sort
                                ord_m = cp.argsort(flat_m, kind="stable")
                                sorted_bins = flat_m[ord_m]
                                sorted_vals = cp.ascontiguousarray(vals_m[ord_m], dtype=cp.float64)
                                is_end = cp.empty(sorted_bins.size, dtype=cp.bool_)
                                is_end[:-1] = sorted_bins[:-1] != sorted_bins[1:]
                                is_end[-1] = True
                                end_idx = cp.ascontiguousarray(cp.flatnonzero(is_end), dtype=cp.int64)
                                n_segs = int(end_idx.size)
                                start_idx = cp.empty(n_segs, dtype=cp.int64)
                                start_idx[0] = 0
                                if n_segs > 1:
                                    start_idx[1:] = end_idx[:-1] + 1
                                seg_cnts = (end_idx - start_idx) + 1
                                seg_sums = cp.empty(n_segs, dtype=cp.float64)
                                seg_kernel = _get_cupy_segmented_sum_kernel(cp)
                                threads = 128
                                blocks = (n_segs + threads - 1) // threads
                                seg_kernel(
                                    (blocks,),
                                    (threads,),
                                    (sorted_vals, start_idx, end_idx, seg_sums, np.int64(n_segs)),
                                )
                                uniq_bins = cp.asnumpy(sorted_bins[end_idx]).astype(np.int64)
                                cnt_arr = np.zeros(tot_sc, dtype=np.int64)
                                sum_arr = np.zeros(tot_sc, dtype=np.float64)
                                cnt_arr[uniq_bins] = cp.asnumpy(seg_cnts)
                                sum_arr[uniq_bins] = cp.asnumpy(seg_sums)
                                raw_counts[s_idx:s_end] = cnt_arr.reshape(sc, n_q)
                                raw_sums[s_idx:s_end] = sum_arr.reshape(sc, n_q)
                        s_idx = s_end
                    except Exception as exc:
                        if _is_oom_error(exc) and sec_chunk > 1:
                            sec_chunk = max(1, sec_chunk // 2)
                            continue
                        raise
            record_compute_execution(
                "bin_multi_sector_profiles",
                actual_backend="cupy",
                requested_backend=policy.requested_backend,
                device_name=policy.selected_device.name,
                n_pixels=int(qv.size),
            )
            return {
                "geometry_counts": geom_counts,
                "raw_counts": raw_counts,
                "raw_sums": raw_sums,
                "backend_used": "cupy",
                "device_name": policy.selected_device.name,
                "fallback_reason": None,
            }
        except _NON_FALLBACK_ERRORS:
            raise
        except Exception as exc:
            if _should_propagate_gpu_error(policy, exc):
                raise
            runtime_fallback = "cupy_runtime_error"

    if policy.effective_backend == "torch_cuda" and policy.selected_device is not None:
        try:
            import torch  # type: ignore[import-not-found]

            dev = torch.device(f"cuda:{policy.selected_device.device_index}")
            t_qv = torch.as_tensor(qv, dtype=torch.float64, device=dev)
            t_av = torch.as_tensor(av, dtype=torch.float64, device=dev)
            t_iv = torch.as_tensor(iv, dtype=torch.float64, device=dev)
            t_fv = torch.as_tensor(fv, dtype=torch.bool, device=dev)
            t_edges = torch.as_tensor(edges, dtype=torch.float64, device=dev)
            bin_vals = torch.clamp(torch.searchsorted(t_edges, t_qv, right=True) - 1, 0, n_q - 1).to(torch.int64)
            geom_counts = np.zeros((n_s, n_q), dtype=np.int64)
            raw_counts = np.zeros((n_s, n_q), dtype=np.int64)
            raw_sums = np.zeros((n_s, n_q), dtype=np.float64)
            for s_idx in range(n_s):
                delta = torch.abs(torch.remainder(t_av - float(centres[s_idx]) + 180.0, 360.0) - 180.0)
                geom = delta <= half_width_tol
                geom_counts[s_idx] = torch.bincount(bin_vals[geom], minlength=n_q).cpu().numpy().astype(np.int64)
                meas = geom & t_fv
                raw_counts[s_idx] = torch.bincount(bin_vals[meas], minlength=n_q).cpu().numpy().astype(np.int64)
                raw_sums[s_idx] = (
                    torch.bincount(bin_vals[meas], weights=t_iv[meas], minlength=n_q)
                    .cpu()
                    .numpy()
                    .astype(np.float64)
                )
            record_compute_execution(
                "bin_multi_sector_profiles",
                actual_backend="torch_cuda",
                requested_backend=policy.requested_backend,
                device_name=policy.selected_device.name,
                n_pixels=int(qv.size),
            )
            return {
                "geometry_counts": geom_counts,
                "raw_counts": raw_counts,
                "raw_sums": raw_sums,
                "backend_used": "torch_cuda",
                "device_name": policy.selected_device.name,
                "fallback_reason": None,
            }
        except _NON_FALLBACK_ERRORS:
            raise
        except Exception as exc:
            if _should_propagate_gpu_error(policy, exc):
                raise
            runtime_fallback = "torch_cuda_runtime_error"

    ocl_target_dev = (
        policy.selected_device
        if policy.effective_backend == "opencl"
        else (
            select_gpu_device(
                detect_compute_capabilities().opencl_devices,
                policy.device_spec,
                allow_integrated_auto=False,
            )
            if policy.requested_backend in {"auto", "gpu"} and runtime_fallback is not None
            else None
        )
    )
    if ocl_target_dev is not None:
        try:
            rt = _get_opencl_runtime(ocl_target_dev)
            cl = rt.cl
            mf = cl.mem_flags
            total = n_s * n_q
            valid_u8 = np.ascontiguousarray(fv, dtype=np.uint8)
            with rt.lock:
                # Deterministic zero-atomic 2-pass chunk+reduce: scale scratch budget from device VRAM.
                vram_bytes = max(0, int(ocl_target_dev.memory_mb)) * 1024 * 1024
                scratch_budget = min(
                    64 * 1024 * 1024,
                    max(8 * 1024 * 1024, vram_bytes // 128 if vram_bytes > 0 else 32 * 1024 * 1024),
                )
                max_chunks_mem = max(1, scratch_budget // max(total * 24, 1))
                n_chunks = max(1, min(64, max_chunks_mem, max(1, int(qv.size) // 256)))
                part_total = total * n_chunks
                b_q = rt.get_or_upload_buffer(qv)
                b_a = rt.get_or_upload_buffer(av)
                b_i = rt.get_or_upload_buffer(iv)
                b_v = rt.get_or_upload_buffer(valid_u8)
                b_e = rt.get_or_upload_buffer(edges)
                b_c = rt.get_or_upload_buffer(centres)
                b_pgc = cl.Buffer(rt.ctx, mf.READ_WRITE, size=part_total * 8)
                b_prc = cl.Buffer(rt.ctx, mf.READ_WRITE, size=part_total * 8)
                b_prs = cl.Buffer(rt.ctx, mf.READ_WRITE, size=part_total * 8)
                b_gc = cl.Buffer(rt.ctx, mf.WRITE_ONLY, size=total * 8)
                b_rc = cl.Buffer(rt.ctx, mf.WRITE_ONLY, size=total * 8)
                b_rs = cl.Buffer(rt.ctx, mf.WRITE_ONLY, size=total * 8)
                rt.kernels["multi_sector_chunk_f64"](
                    rt.queue,
                    (n_s * n_chunks,),
                    None,
                    b_q,
                    b_a,
                    b_i,
                    b_v,
                    b_e,
                    b_c,
                    np.uint64(qv.size),
                    np.float64(edges[0]),
                    np.float64(edges[-1]),
                    np.float64(half_width_tol),
                    np.int32(n_q),
                    np.int32(n_s),
                    np.int32(n_chunks),
                    b_pgc,
                    b_prc,
                    b_prs,
                )
                rt.kernels["multi_sector_reduce_f64"](
                    rt.queue,
                    (total,),
                    None,
                    b_pgc,
                    b_prc,
                    b_prs,
                    np.int32(n_q),
                    np.int32(n_s),
                    np.int32(n_chunks),
                    b_gc,
                    b_rc,
                    b_rs,
                )
                out_gc = np.empty(total, dtype=np.uint64)
                out_rc = np.empty(total, dtype=np.uint64)
                out_rs = np.empty(total, dtype=np.float64)
                cl.enqueue_copy(rt.queue, out_gc, b_gc)
                cl.enqueue_copy(rt.queue, out_rc, b_rc)
                cl.enqueue_copy(rt.queue, out_rs, b_rs)
                rt.queue.finish()

            record_compute_execution(
                "bin_multi_sector_profiles",
                actual_backend="opencl",
                requested_backend=policy.requested_backend,
                device_name=ocl_target_dev.name,
                n_pixels=int(qv.size),
            )
            return {
                "geometry_counts": out_gc.astype(np.int64).reshape(n_s, n_q),
                "raw_counts": out_rc.astype(np.int64).reshape(n_s, n_q),
                "raw_sums": out_rs.reshape(n_s, n_q),
                "backend_used": "opencl",
                "device_name": ocl_target_dev.name,
                "fallback_reason": None,
            }
        except _NON_FALLBACK_ERRORS:
            raise
        except Exception as exc:
            if _should_propagate_gpu_error(policy, exc):
                raise
            runtime_fallback = "opencl_runtime_error"

    out = _cpu_bin_multi_sector_profiles(qv, av, iv, fv, edges, centres, half_width_tol)
    reason = runtime_fallback or "no_compatible_gpu"
    out["device_name"] = None
    out["fallback_reason"] = reason
    record_compute_execution(
        "bin_multi_sector_profiles",
        actual_backend="cpu",
        requested_backend=policy.requested_backend,
        device_name=None,
        fallback_reason=reason,
        n_pixels=int(qv.size),
    )
    return out


# ---------------------------------------------------------------------------
# Kernel 5: 2D Direct Azimuthal Harmonics Projection (m = 0, 2, 4, 6)
# ---------------------------------------------------------------------------

def gpu_azimuthal_harmonics(
    image: Any,
    qx: Any,
    qy: Any,
    *,
    q_min: float,
    q_max: float,
    valid_mask: Any = None,
    backend: str | None = None,
    device: str | None = None,
    min_pixels: int | None = None,
    force_gpu: bool | None = None,
    geometry_fingerprint: str | None = None,
) -> dict[str, Any]:
    """Compute direct 2D pixel azimuthal Fourier moments (m = 0, 2, 4, 6) over a q annulus."""

    import numpy as np

    q_lo, q_hi = _validate_q_bounds(q_min, q_max, allow_equal=True)
    q_min = q_lo
    q_max = q_hi
    img = np.ascontiguousarray(image, dtype=np.float64)
    qx_arr = np.ascontiguousarray(np.broadcast_to(np.asarray(qx, dtype=np.float64), img.shape))
    qy_arr = np.ascontiguousarray(np.broadcast_to(np.asarray(qy, dtype=np.float64), img.shape))
    usable = (
        np.ones(img.shape, dtype=bool)
        if valid_mask is None
        else np.ascontiguousarray(np.broadcast_to(np.asarray(valid_mask, dtype=bool), img.shape))
    )

    def _package(
        count: int,
        moments: np.ndarray,
        used_backend: str,
        *,
        device_name: str | None = None,
        fallback_reason: str | None = None,
    ) -> dict[str, Any]:
        eff_dev = device_name if used_backend in _GPU_BACKENDS else None
        record_compute_execution(
            "azimuthal_harmonics",
            actual_backend=used_backend,
            requested_backend=policy.requested_backend,
            device_name=eff_dev,
            fallback_reason=fallback_reason,
            n_pixels=int(img.size),
        )
        if count <= 0:
            return {
                "n_pixels": 0,
                "a0": None,
                "a2_cos": None,
                "b2_sin": None,
                "a4_cos": None,
                "b4_sin": None,
                "a6_cos": None,
                "b6_sin": None,
                "A2": None,
                "A4": None,
                "A6": None,
                "phi2_deg": None,
                "backend_used": used_backend,
                "device_name": eff_dev,
                "fallback_reason": fallback_reason,
            }
        a0 = float(moments[0] / count)
        a2 = float(2.0 * moments[1] / count)
        b2 = float(2.0 * moments[2] / count)
        a4 = float(2.0 * moments[3] / count)
        b4 = float(2.0 * moments[4] / count)
        a6 = float(2.0 * moments[5] / count)
        b6 = float(2.0 * moments[6] / count)
        def _fin(v: float) -> float | None:
            return float(v) if math.isfinite(v) else None

        denom = abs(a0) if (math.isfinite(a0) and abs(a0) > 1e-30) else float("nan")
        amp2 = math.hypot(a2, b2) if (math.isfinite(a2) and math.isfinite(b2)) else float("nan")
        amp4 = math.hypot(a4, b4) if (math.isfinite(a4) and math.isfinite(b4)) else float("nan")
        amp6 = math.hypot(a6, b6) if (math.isfinite(a6) and math.isfinite(b6)) else float("nan")
        phi2 = (
            (0.5 * math.degrees(math.atan2(b2, a2))) % 180.0
            if (math.isfinite(a2) and math.isfinite(b2))
            else float("nan")
        )
        return {
            "n_pixels": int(count),
            "a0": _fin(a0),
            "a2_cos": _fin(a2),
            "b2_sin": _fin(b2),
            "a4_cos": _fin(a4),
            "b4_sin": _fin(b4),
            "a6_cos": _fin(a6),
            "b6_sin": _fin(b6),
            "A2": _fin(amp2 / denom) if math.isfinite(denom) else None,
            "A4": _fin(amp4 / denom) if math.isfinite(denom) else None,
            "A6": _fin(amp6 / denom) if math.isfinite(denom) else None,
            "phi2_deg": _fin(phi2),
            "backend_used": used_backend,
            "device_name": eff_dev,
            "fallback_reason": fallback_reason,
        }

    policy, use_gpu, dispatch_reason = _kernel_dispatch(
        img.size, backend=backend, device=device, min_pixels=min_pixels, force_gpu=force_gpu,
    )
    runtime_fallback: str | None = None
    if use_gpu:
        if policy.effective_backend == "opencl" and policy.selected_device is not None:
            try:
                rt = _get_opencl_runtime(policy.selected_device)
                cl = rt.cl
                mf = cl.mem_flags
                usable_u8 = np.ascontiguousarray(usable, dtype=np.uint8)
                n_pixels = int(img.size)
                with rt.lock:
                    qx_key = None if geometry_fingerprint is None else ("qx", geometry_fingerprint, qx_arr.shape)
                    qy_key = None if geometry_fingerprint is None else ("qy", geometry_fingerprint, qy_arr.shape)
                    b_img = rt.get_or_upload_buffer(img)
                    b_qx = rt.get_or_upload_buffer(qx_arr, cache_key=qx_key, allow_readonly_cache=True)
                    b_qy = rt.get_or_upload_buffer(qy_arr, cache_key=qy_key, allow_readonly_cache=True)
                    b_u = rt.get_or_upload_buffer(usable_u8)
                    b_cnt = cl.Buffer(rt.ctx, mf.READ_WRITE | mf.COPY_HOST_PTR, hostbuf=np.zeros(1, dtype=np.uint64))
                    b_mom = cl.Buffer(rt.ctx, mf.READ_WRITE | mf.COPY_HOST_PTR, hostbuf=np.zeros(7, dtype=np.float64))
                    wg = 256
                    n_groups = max(1, min(256, (n_pixels + wg - 1) // wg))
                    rt.kernels["azimuthal_harmonics_f64"](
                        rt.queue,
                        (n_groups * wg,),
                        (wg,),
                        b_img,
                        b_qx,
                        b_qy,
                        b_u,
                        np.uint64(n_pixels),
                        np.float64(q_min),
                        np.float64(q_max),
                        b_cnt,
                        b_mom,
                    )
                    out_c = np.empty(1, dtype=np.uint64)
                    out_m = np.empty(7, dtype=np.float64)
                    cl.enqueue_copy(rt.queue, out_c, b_cnt)
                    cl.enqueue_copy(rt.queue, out_m, b_mom)
                    rt.queue.finish()
                return _package(int(out_c[0]), out_m, "opencl", device_name=policy.selected_device.name)
            except _NON_FALLBACK_ERRORS:
                raise
            except Exception as exc:
                if _should_propagate_gpu_error(policy, exc):
                    raise
                runtime_fallback = "opencl_runtime_error"
        elif policy.effective_backend == "cupy" and policy.selected_device is not None:
            try:
                import cupy as cp  # type: ignore[import-not-found]

                with cp.cuda.Device(policy.selected_device.device_index):
                    d_img = cp.asarray(img)
                    d_qx = cp.asarray(qx_arr)
                    d_qy = cp.asarray(qy_arr)
                    d_u = cp.asarray(usable)
                    d_q = cp.hypot(d_qx, d_qy)
                    sel = d_u & cp.isfinite(d_img) & cp.isfinite(d_q) & (d_q > 0.0) & (d_q >= q_min) & (d_q <= q_max)
                    cnt = int(cp.count_nonzero(sel).item())
                    if cnt == 0:
                        return _package(0, np.zeros(7, dtype=np.float64), "cupy", device_name=policy.selected_device.name)
                    vals = d_img[sel]
                    phi = cp.arctan2(d_qy[sel], d_qx[sel])
                    moments = np.array(
                        [
                            float(cp.sum(vals).item()),
                            float(cp.sum(vals * cp.cos(2.0 * phi)).item()),
                            float(cp.sum(vals * cp.sin(2.0 * phi)).item()),
                            float(cp.sum(vals * cp.cos(4.0 * phi)).item()),
                            float(cp.sum(vals * cp.sin(4.0 * phi)).item()),
                            float(cp.sum(vals * cp.cos(6.0 * phi)).item()),
                            float(cp.sum(vals * cp.sin(6.0 * phi)).item()),
                        ],
                        dtype=np.float64,
                    )
                return _package(cnt, moments, "cupy", device_name=policy.selected_device.name)
            except _NON_FALLBACK_ERRORS:
                raise
            except Exception as exc:
                if _should_propagate_gpu_error(policy, exc):
                    raise
                runtime_fallback = "cupy_runtime_error"
        elif policy.effective_backend == "torch_cuda" and policy.selected_device is not None:
            try:
                import torch  # type: ignore[import-not-found]

                dev = torch.device(f"cuda:{policy.selected_device.device_index}")
                t_img = torch.as_tensor(img, dtype=torch.float64, device=dev)
                t_qx = torch.as_tensor(qx_arr, dtype=torch.float64, device=dev)
                t_qy = torch.as_tensor(qy_arr, dtype=torch.float64, device=dev)
                t_u = torch.as_tensor(usable, dtype=torch.bool, device=dev)
                t_q = torch.hypot(t_qx, t_qy)
                sel = t_u & torch.isfinite(t_img) & torch.isfinite(t_q) & (t_q > 0.0) & (t_q >= q_min) & (t_q <= q_max)
                cnt = int(sel.sum().item())
                if cnt == 0:
                    return _package(0, np.zeros(7, dtype=np.float64), "torch_cuda", device_name=policy.selected_device.name)
                vals = t_img[sel]
                phi = torch.atan2(t_qy[sel], t_qx[sel])
                moments = np.array(
                    [
                        float(vals.sum().item()),
                        float((vals * torch.cos(2.0 * phi)).sum().item()),
                        float((vals * torch.sin(2.0 * phi)).sum().item()),
                        float((vals * torch.cos(4.0 * phi)).sum().item()),
                        float((vals * torch.sin(4.0 * phi)).sum().item()),
                        float((vals * torch.cos(6.0 * phi)).sum().item()),
                        float((vals * torch.sin(6.0 * phi)).sum().item()),
                    ],
                    dtype=np.float64,
                )
                return _package(cnt, moments, "torch_cuda", device_name=policy.selected_device.name)
            except _NON_FALLBACK_ERRORS:
                raise
            except Exception as exc:
                if _should_propagate_gpu_error(policy, exc):
                    raise
                runtime_fallback = "torch_cuda_runtime_error"

    cpu_reason = runtime_fallback if use_gpu else dispatch_reason
    q_r = np.hypot(qx_arr, qy_arr)
    sel = usable & np.isfinite(img) & np.isfinite(q_r) & (q_r > 0.0) & (q_r >= q_min) & (q_r <= q_max)
    cnt = int(np.count_nonzero(sel))
    if cnt == 0:
        return _package(0, np.zeros(7, dtype=np.float64), "cpu", fallback_reason=cpu_reason)
    vals = img[sel]
    phi = np.arctan2(qy_arr[sel], qx_arr[sel])
    moments = np.array(
        [
            float(np.sum(vals)),
            float(np.sum(vals * np.cos(2.0 * phi))),
            float(np.sum(vals * np.sin(2.0 * phi))),
            float(np.sum(vals * np.cos(4.0 * phi))),
            float(np.sum(vals * np.sin(4.0 * phi))),
            float(np.sum(vals * np.cos(6.0 * phi))),
            float(np.sum(vals * np.sin(6.0 * phi))),
        ],
        dtype=np.float64,
    )
    return _package(cnt, moments, "cpu", fallback_reason=cpu_reason)


# ---------------------------------------------------------------------------
# Kernel 6: Dual-Channel Separable Masked Gaussian Smooth (butterfly ridges)
# ---------------------------------------------------------------------------

def gpu_masked_gaussian_smooth_2d(
    image: Any,
    valid_mask: Any,
    *,
    sigma: float,
    backend: str | None = None,
    device: str | None = None,
    min_pixels: int | None = None,
    force_gpu: bool | None = None,
) -> dict[str, Any]:
    """Compute mask-normalized ``(support, numerator)`` 2D Gaussian fields in ``float64``.

    Matches ``scipy.ndimage.gaussian_filter(..., sigma=sigma, mode='nearest')``
    to ``< 1e-14`` across ``cupy`` -> ``opencl`` -> ``scipy`` CPU fallback.
    """

    import numpy as np
    from scipy.ndimage import gaussian_filter

    sig = _validate_finite_float("sigma", sigma, min_value=0.0)
    img = np.asarray(image, dtype=np.float64)
    if img.ndim != 2:
        raise ValueError(f"image must be a 2D array; got ndim={img.ndim}")
    val = np.asarray(valid_mask, dtype=bool)
    if val.shape != img.shape:
        raise ValueError(
            f"valid_mask shape {val.shape!r} does not match image shape {img.shape!r}"
        )
    eff_valid = val & np.isfinite(img)
    weights = np.ascontiguousarray(eff_valid, dtype=np.float64)
    weighted_img = np.ascontiguousarray(np.where(eff_valid, img, 0.0), dtype=np.float64)
    rows, cols = int(img.shape[0]), int(img.shape[1])
    n_pixels = rows * cols

    policy, use_gpu, dispatch_reason = _kernel_dispatch(
        n_pixels, backend=backend, device=device, min_pixels=min_pixels, force_gpu=False if sig == 0.0 else force_gpu,
    )
    if n_pixels == 0 or sig == 0.0:
        reason = "empty_input" if n_pixels == 0 else "zero_sigma_identity"
        record_compute_execution(
            "masked_gaussian_smooth_2d",
            actual_backend="cpu",
            requested_backend=policy.requested_backend,
            device_name=None,
            fallback_reason=reason,
            n_pixels=n_pixels,
        )
        return {
            "support": weights.copy(),
            "numerator": weighted_img.copy(),
            "backend_used": "cpu",
            "device_name": None,
            "fallback_reason": reason,
        }
    runtime_fallback: str | None = None

    if use_gpu:
        if policy.effective_backend == "cupy" and policy.selected_device is not None:
            try:
                import cupy as cp  # type: ignore[import-not-found]
                from cupyx.scipy.ndimage import gaussian_filter as cp_gaussian_filter  # type: ignore[import-not-found]

                with cp.cuda.Device(policy.selected_device.device_index):
                    d_w = cp.asarray(weights)
                    d_v = cp.asarray(weighted_img)
                    sup = cp.asnumpy(cp_gaussian_filter(d_w, sigma=sig, mode="nearest")).astype(np.float64)
                    num = cp.asnumpy(cp_gaussian_filter(d_v, sigma=sig, mode="nearest")).astype(np.float64)
                record_compute_execution(
                    "masked_gaussian_smooth_2d",
                    actual_backend="cupy",
                    requested_backend=policy.requested_backend,
                    device_name=policy.selected_device.name,
                    n_pixels=n_pixels,
                )
                return {
                    "support": sup,
                    "numerator": num,
                    "backend_used": "cupy",
                    "device_name": policy.selected_device.name,
                    "fallback_reason": None,
                }
            except _NON_FALLBACK_ERRORS:
                raise
            except Exception as exc:
                if _should_propagate_gpu_error(policy, exc):
                    raise
                runtime_fallback = "cupy_runtime_error"

        ocl_dev = (
            policy.selected_device
            if policy.effective_backend == "opencl"
            else (
                select_gpu_device(
                    detect_compute_capabilities().opencl_devices,
                    policy.device_spec,
                    allow_integrated_auto=False,
                )
                if policy.requested_backend in {"auto", "gpu"}
                and (runtime_fallback is not None or policy.effective_backend == "torch_cuda")
                else None
            )
        )
        if ocl_dev is not None:
            try:
                rt = _get_opencl_runtime(ocl_dev)
                cl = rt.cl
                mf = cl.mem_flags
                radius = max(1, int(4.0 * sig + 0.5))
                xk = np.arange(-radius, radius + 1, dtype=np.float64)
                k1d = np.exp(-0.5 * (xk / sig) ** 2)
                k1d = np.ascontiguousarray(k1d / np.sum(k1d), dtype=np.float64)
                nbytes = weights.nbytes
                with rt.lock:
                    b_sw = cl.Buffer(rt.ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=weights)
                    b_sv = cl.Buffer(rt.ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=weighted_img)
                    b_k = cl.Buffer(rt.ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=k1d)
                    b_tw = cl.Buffer(rt.ctx, mf.READ_WRITE, size=nbytes)
                    b_tv = cl.Buffer(rt.ctx, mf.READ_WRITE, size=nbytes)
                    b_ow = cl.Buffer(rt.ctx, mf.WRITE_ONLY, size=nbytes)
                    b_ov = cl.Buffer(rt.ctx, mf.WRITE_ONLY, size=nbytes)
                    rt.kernels["gaussian_dual_row_f64"](
                        rt.queue,
                        (cols, rows),
                        None,
                        b_sw,
                        b_sv,
                        b_k,
                        np.int32(rows),
                        np.int32(cols),
                        np.int32(radius),
                        b_tw,
                        b_tv,
                    )
                    rt.kernels["gaussian_dual_col_f64"](
                        rt.queue,
                        (cols, rows),
                        None,
                        b_tw,
                        b_tv,
                        b_k,
                        np.int32(rows),
                        np.int32(cols),
                        np.int32(radius),
                        b_ow,
                        b_ov,
                    )
                    sup = np.empty_like(weights)
                    num = np.empty_like(weighted_img)
                    cl.enqueue_copy(rt.queue, sup, b_ow)
                    cl.enqueue_copy(rt.queue, num, b_ov)
                    rt.queue.finish()
                record_compute_execution(
                    "masked_gaussian_smooth_2d",
                    actual_backend="opencl",
                    requested_backend=policy.requested_backend,
                    device_name=ocl_dev.name,
                    n_pixels=n_pixels,
                )
                return {
                    "support": sup,
                    "numerator": num,
                    "backend_used": "opencl",
                    "device_name": ocl_dev.name,
                    "fallback_reason": None,
                }
            except _NON_FALLBACK_ERRORS:
                raise
            except Exception as exc:
                if _should_propagate_gpu_error(policy, exc):
                    raise
                runtime_fallback = "opencl_runtime_error"

    sup_cpu = gaussian_filter(weights, sigma=sig, mode="nearest")
    num_cpu = gaussian_filter(weighted_img, sigma=sig, mode="nearest")
    reason = runtime_fallback if use_gpu else dispatch_reason
    record_compute_execution(
        "masked_gaussian_smooth_2d",
        actual_backend="cpu",
        requested_backend=policy.requested_backend,
        device_name=None,
        fallback_reason=reason,
        n_pixels=n_pixels,
    )
    return {
        "support": sup_cpu,
        "numerator": num_cpu,
        "backend_used": "cpu",
        "device_name": None,
        "fallback_reason": reason,
    }


# ---------------------------------------------------------------------------
# Kernel 7: Ring / Ellipse Contour Azimuthal Profile Evaluation
# ---------------------------------------------------------------------------

def _cpu_sample_ellipse_azimuthal_profile(
    img: Any,
    qx: Any,
    qy: Any,
    usable: Any,
    *,
    a_semi: float,
    b_semi: float,
    theta_rad: float,
    center_qx: float,
    center_qy: float,
    half_band_q: float,
    n_bins: int,
) -> dict[str, Any]:
    import numpy as np

    vx = qx - center_qx
    vy = qy - center_qy
    qr = np.hypot(vx, vy)
    finite_g = np.isfinite(vx) & np.isfinite(vy) & np.isfinite(qr) & (qr > 0.0)
    ct = math.cos(theta_rad)
    st = math.sin(theta_rad)
    safe_qr = np.where(finite_g, qr, 1.0)
    cp_rel = (vx * ct + vy * st) / safe_qr
    sp_rel = (-vx * st + vy * ct) / safe_qr
    den = np.hypot(b_semi * cp_rel, a_semi * sp_rel)
    q_ell = np.where(den > 1e-30, (a_semi * b_semi) / np.maximum(den, 1e-30), np.inf)
    cand = finite_g & (np.abs(qr - q_ell) <= half_band_q)
    sel = cand & usable & np.isfinite(img)

    phi_c = np.arctan2(vy[cand], vx[cand])
    phi_s = np.arctan2(vy[sel], vx[sel])
    ic = np.clip(np.floor((phi_c + np.pi) / (2.0 * np.pi) * n_bins).astype(np.int64), 0, n_bins - 1)
    is_ = np.clip(np.floor((phi_s + np.pi) / (2.0 * np.pi) * n_bins).astype(np.int64), 0, n_bins - 1)

    cand_counts = np.bincount(ic, minlength=n_bins).astype(np.int64)
    counts = np.bincount(is_, minlength=n_bins).astype(np.int64)
    sums = np.bincount(is_, weights=img[sel], minlength=n_bins).astype(np.float64)
    edges = np.linspace(-np.pi, np.pi, n_bins + 1, dtype=np.float64)
    centers = 0.5 * (edges[:-1] + edges[1:])
    intensity = np.divide(sums, counts, out=np.full(n_bins, np.nan, dtype=np.float64), where=counts > 0)
    coverage = np.divide(counts, cand_counts, out=np.zeros(n_bins, dtype=np.float64), where=cand_counts > 0)
    return {
        "angles_rad": centers,
        "candidate_counts": cand_counts,
        "counts": counts,
        "sums": sums,
        "intensity": intensity,
        "coverage": coverage,
        "backend_used": "cpu",
    }


def gpu_sample_ellipse_azimuthal_profile(
    image: Any,
    qx: Any,
    qy: Any,
    *,
    a_semi: float,
    b_semi: float | None = None,
    theta_rad: float = 0.0,
    center_qx: float = 0.0,
    center_qy: float = 0.0,
    half_band_q: float,
    n_bins: int = 180,
    valid_mask: Any = None,
    backend: str | None = None,
    device: str | None = None,
    min_pixels: int | None = None,
    force_gpu: bool | None = None,
) -> dict[str, Any]:
    """Evaluate azimuthal intensity profile along a ring (``b_semi=a_semi``) or tilted ellipse."""

    import numpy as np

    a_val = _validate_finite_float("a_semi", a_semi, min_value=0.0, strict_min=True)
    b_val = a_val if b_semi is None else _validate_finite_float(
        "b_semi", b_semi, min_value=0.0, strict_min=True
    )
    theta_val = _validate_finite_float("theta_rad", theta_rad)
    cx_val = _validate_finite_float("center_qx", center_qx)
    cy_val = _validate_finite_float("center_qy", center_qy)
    hb = _validate_finite_float("half_band_q", half_band_q, min_value=0.0, strict_min=True)
    nb = _validate_positive_int("n_bins", n_bins, min_value=4)
    theta_rad = theta_val
    center_qx = cx_val
    center_qy = cy_val

    img = np.ascontiguousarray(image, dtype=np.float64)
    qx_arr = np.ascontiguousarray(np.broadcast_to(np.asarray(qx, dtype=np.float64), img.shape))
    qy_arr = np.ascontiguousarray(np.broadcast_to(np.asarray(qy, dtype=np.float64), img.shape))
    usable = (
        np.ones(img.shape, dtype=bool)
        if valid_mask is None
        else np.ascontiguousarray(np.broadcast_to(np.asarray(valid_mask, dtype=bool), img.shape))
    )
    policy, use_gpu, dispatch_reason = _kernel_dispatch(
        img.size, backend=backend, device=device, min_pixels=min_pixels, force_gpu=force_gpu,
    )
    runtime_fallback: str | None = None

    if use_gpu:
        if policy.effective_backend == "cupy" and policy.selected_device is not None:
            try:
                import cupy as cp  # type: ignore[import-not-found]

                with cp.cuda.Device(policy.selected_device.device_index):
                    d_img = cp.asarray(img)
                    d_vx = cp.asarray(qx_arr) - float(center_qx)
                    d_vy = cp.asarray(qy_arr) - float(center_qy)
                    d_u = cp.asarray(usable)
                    qr = cp.hypot(d_vx, d_vy)
                    fg = cp.isfinite(d_vx) & cp.isfinite(d_vy) & cp.isfinite(qr) & (qr > 0.0)
                    ct = math.cos(float(theta_rad))
                    st = math.sin(float(theta_rad))
                    sqr = cp.where(fg, qr, 1.0)
                    cpr = (d_vx * ct + d_vy * st) / sqr
                    spr = (-d_vx * st + d_vy * ct) / sqr
                    den = cp.hypot(b_val * cpr, a_val * spr)
                    q_ell = cp.where(den > 1e-30, (a_val * b_val) / cp.maximum(den, 1e-30), cp.inf)
                    cand = fg & (cp.abs(qr - q_ell) <= hb)
                    sel = cand & d_u & cp.isfinite(d_img)
                    pc = cp.arctan2(d_vy[cand], d_vx[cand])
                    ps = cp.arctan2(d_vy[sel], d_vx[sel])
                    ic = cp.clip(cp.floor((pc + math.pi) / (2.0 * math.pi) * nb).astype(cp.int64), 0, nb - 1)
                    is_ = cp.clip(cp.floor((ps + math.pi) / (2.0 * math.pi) * nb).astype(cp.int64), 0, nb - 1)
                    cand_counts = cp.asnumpy(cp.bincount(ic, minlength=nb)).astype(np.int64)
                    counts = cp.asnumpy(cp.bincount(is_, minlength=nb)).astype(np.int64)
                    sums = cp.asnumpy(cp.bincount(is_, weights=d_img[sel], minlength=nb)).astype(np.float64)
                edges = np.linspace(-np.pi, np.pi, nb + 1, dtype=np.float64)
                centers = 0.5 * (edges[:-1] + edges[1:])
                intensity = np.divide(sums, counts, out=np.full(nb, np.nan, dtype=np.float64), where=counts > 0)
                coverage = np.divide(counts, cand_counts, out=np.zeros(nb, dtype=np.float64), where=cand_counts > 0)
                record_compute_execution(
                    "sample_ellipse_azimuthal_profile",
                    actual_backend="cupy",
                    requested_backend=policy.requested_backend,
                    device_name=policy.selected_device.name,
                    n_pixels=int(img.size),
                )
                return {
                    "angles_rad": centers,
                    "candidate_counts": cand_counts,
                    "counts": counts,
                    "sums": sums,
                    "intensity": intensity,
                    "coverage": coverage,
                    "backend_used": "cupy",
                    "device_name": policy.selected_device.name,
                    "fallback_reason": None,
                }
            except _NON_FALLBACK_ERRORS:
                raise
            except Exception as exc:
                if _should_propagate_gpu_error(policy, exc):
                    raise
                runtime_fallback = "cupy_runtime_error"

        ocl_dev = (
            policy.selected_device
            if policy.effective_backend == "opencl"
            else (
                select_gpu_device(
                    detect_compute_capabilities().opencl_devices,
                    policy.device_spec,
                    allow_integrated_auto=False,
                )
                if policy.requested_backend in {"auto", "gpu"}
                and (runtime_fallback is not None or policy.effective_backend == "torch_cuda")
                else None
            )
        )
        if ocl_dev is not None:
            try:
                rt = _get_opencl_runtime(ocl_dev)
                cl = rt.cl
                mf = cl.mem_flags
                n_pixels = int(img.size)
                usable_u8 = np.ascontiguousarray(usable, dtype=np.uint8)
                with rt.lock:
                    b_img = rt.get_or_upload_buffer(img.ravel())
                    b_qx = rt.get_or_upload_buffer(qx_arr.ravel())
                    b_qy = rt.get_or_upload_buffer(qy_arr.ravel())
                    b_u = rt.get_or_upload_buffer(usable_u8.ravel())
                    b_cc = cl.Buffer(rt.ctx, mf.READ_WRITE | mf.COPY_HOST_PTR, hostbuf=np.zeros(nb, dtype=np.uint64))
                    b_cnt = cl.Buffer(rt.ctx, mf.READ_WRITE | mf.COPY_HOST_PTR, hostbuf=np.zeros(nb, dtype=np.uint64))
                    b_sum = cl.Buffer(rt.ctx, mf.READ_WRITE | mf.COPY_HOST_PTR, hostbuf=np.zeros(nb, dtype=np.float64))
                    wg = 256
                    n_groups = max(1, min(256, (n_pixels + wg - 1) // wg))
                    rt.kernels["bin_ellipse_azimuthal_f64"](
                        rt.queue,
                        (n_groups * wg,),
                        (wg,),
                        b_img,
                        b_qx,
                        b_qy,
                        b_u,
                        np.uint64(n_pixels),
                        np.float64(a_val),
                        np.float64(b_val),
                        np.float64(theta_rad),
                        np.float64(center_qx),
                        np.float64(center_qy),
                        np.float64(hb),
                        np.int32(nb),
                        b_cc,
                        b_cnt,
                        b_sum,
                    )
                    out_cc = np.empty(nb, dtype=np.uint64)
                    out_c = np.empty(nb, dtype=np.uint64)
                    out_s = np.empty(nb, dtype=np.float64)
                    cl.enqueue_copy(rt.queue, out_cc, b_cc)
                    cl.enqueue_copy(rt.queue, out_c, b_cnt)
                    cl.enqueue_copy(rt.queue, out_s, b_sum)
                    rt.queue.finish()
                cand_counts = out_cc.astype(np.int64)
                counts = out_c.astype(np.int64)
                edges = np.linspace(-np.pi, np.pi, nb + 1, dtype=np.float64)
                centers = 0.5 * (edges[:-1] + edges[1:])
                intensity = np.divide(out_s, counts, out=np.full(nb, np.nan, dtype=np.float64), where=counts > 0)
                coverage = np.divide(counts, cand_counts, out=np.zeros(nb, dtype=np.float64), where=cand_counts > 0)
                record_compute_execution(
                    "sample_ellipse_azimuthal_profile",
                    actual_backend="opencl",
                    requested_backend=policy.requested_backend,
                    device_name=ocl_dev.name,
                    n_pixels=n_pixels,
                )
                return {
                    "angles_rad": centers,
                    "candidate_counts": cand_counts,
                    "counts": counts,
                    "sums": out_s,
                    "intensity": intensity,
                    "coverage": coverage,
                    "backend_used": "opencl",
                    "device_name": ocl_dev.name,
                    "fallback_reason": None,
                }
            except _NON_FALLBACK_ERRORS:
                raise
            except Exception as exc:
                if _should_propagate_gpu_error(policy, exc):
                    raise
                runtime_fallback = "opencl_runtime_error"

    out = _cpu_sample_ellipse_azimuthal_profile(
        img,
        qx_arr,
        qy_arr,
        usable,
        a_semi=a_val,
        b_semi=b_val,
        theta_rad=float(theta_rad),
        center_qx=float(center_qx),
        center_qy=float(center_qy),
        half_band_q=hb,
        n_bins=nb,
    )
    reason = runtime_fallback if use_gpu else dispatch_reason
    out["device_name"] = None
    out["fallback_reason"] = reason
    record_compute_execution(
        "sample_ellipse_azimuthal_profile",
        actual_backend="cpu",
        requested_backend=policy.requested_backend,
        device_name=None,
        fallback_reason=reason,
        n_pixels=int(img.size),
    )
    return out


# ---------------------------------------------------------------------------
# pyFAI OpenCL Integrator Helper
# ---------------------------------------------------------------------------

def resolve_pyfai_method(
    *,
    dim: int = 1,
    split: str = "bbox",
    algo: str = "csr",
    backend: str | None = None,
    device: str | None = None,
) -> tuple[Any, dict[str, Any]]:
    """Return ``(pyfai_method_spec, metadata)`` choosing discrete NVIDIA OpenCL or Cython CPU."""

    del dim
    policy = resolve_compute_policy(backend=backend, device=device)
    if policy.requested_backend != "cpu":
        caps = detect_compute_capabilities()
        if caps.pyopencl_available and caps.opencl_devices:
            chosen = select_gpu_device(caps.opencl_devices, policy.device_spec, allow_integrated_auto=False)
            if chosen is not None and caps.pyfai_opencl_available:
                target = (int(chosen.platform_index), int(chosen.device_index))
                return (str(split), str(algo), "opencl", target), {
                    "impl": "opencl",
                    "target": list(target),
                    "device_name": chosen.name,
                    "platform_name": chosen.platform_name,
                }
    return (str(split), str(algo), "cython"), {
        "impl": "cython",
        "target": None,
        "device_name": "CPU",
        "platform_name": "Cython",
    }


def pyfai_integrate1d(
    ai: Any,
    data: Any,
    npt: int,
    *,
    split: str = "bbox",
    algo: str = "csr",
    backend: str | None = None,
    device: str | None = None,
    **kwargs: Any,
) -> Any:
    """Run ``ai.integrate1d`` on discrete OpenCL GPU when available, else Cython CPU."""

    npt_int = _validate_positive_int("npt", npt, min_value=1)
    n_pixels = int(getattr(data, "size", 0) or 0)
    if hasattr(data, "size") and n_pixels == 0:
        raise ValueError("data must be non-empty for pyFAI 1D integration")
    policy = resolve_compute_policy(backend=backend, device=device)
    req_backend = policy.requested_backend
    method, info = resolve_pyfai_method(dim=1, split=split, algo=algo, backend=backend, device=device)
    ai_lock = _get_pyfai_integrator_lock(ai)
    fallback_reason: str | None = None
    if info["impl"] == "opencl":
        try:
            with ai_lock, warnings.catch_warnings():
                warnings.simplefilter("ignore")
                res = ai.integrate1d(data, npt_int, method=method, **kwargs)
            record_compute_execution(
                "pyfai_integrate1d",
                actual_backend="opencl",
                requested_backend=req_backend,
                device_name=info.get("device_name"),
                n_pixels=n_pixels,
            )
            return res
        except _NON_FALLBACK_ERRORS:
            raise
        except Exception as exc:
            if _should_propagate_gpu_error(policy, exc):
                raise
            fallback_reason = "pyfai_opencl_runtime_error"
    else:
        fallback_reason = "cpu_requested" if req_backend == "cpu" else "pyfai_opencl_unavailable"
    with ai_lock:
        res = ai.integrate1d(data, npt_int, method=(str(split), str(algo), "cython"), **kwargs)
    record_compute_execution(
        "pyfai_integrate1d",
        actual_backend="cpu",
        requested_backend=req_backend,
        device_name=None,
        fallback_reason=fallback_reason,
        n_pixels=n_pixels,
    )
    return res


def pyfai_integrate2d(
    ai: Any,
    data: Any,
    npt_rad: int,
    npt_azim: int = 360,
    *,
    split: str = "bbox",
    algo: str = "csr",
    backend: str | None = None,
    device: str | None = None,
    **kwargs: Any,
) -> Any:
    """Run ``ai.integrate2d`` on discrete OpenCL GPU when available, else Cython CPU."""

    npt_r = _validate_positive_int("npt_rad", npt_rad, min_value=1)
    npt_a = _validate_positive_int("npt_azim", npt_azim, min_value=1)
    n_pixels = int(getattr(data, "size", 0) or 0)
    if hasattr(data, "size") and n_pixels == 0:
        raise ValueError("data must be non-empty for pyFAI 2D integration")
    policy = resolve_compute_policy(backend=backend, device=device)
    req_backend = policy.requested_backend
    method, info = resolve_pyfai_method(dim=2, split=split, algo=algo, backend=backend, device=device)
    ai_lock = _get_pyfai_integrator_lock(ai)
    fallback_reason: str | None = None
    if info["impl"] == "opencl":
        try:
            with ai_lock, warnings.catch_warnings():
                warnings.simplefilter("ignore")
                res = ai.integrate2d(data, npt_r, npt_a, method=method, **kwargs)
            record_compute_execution(
                "pyfai_integrate2d",
                actual_backend="opencl",
                requested_backend=req_backend,
                device_name=info.get("device_name"),
                n_pixels=n_pixels,
            )
            return res
        except _NON_FALLBACK_ERRORS:
            raise
        except Exception as exc:
            if _should_propagate_gpu_error(policy, exc):
                raise
            fallback_reason = "pyfai_opencl_runtime_error"
    else:
        fallback_reason = "cpu_requested" if req_backend == "cpu" else "pyfai_opencl_unavailable"
    with ai_lock:
        res = ai.integrate2d(
            data, npt_r, npt_a, method=(str(split), str(algo), "cython"), **kwargs
        )
    record_compute_execution(
        "pyfai_integrate2d",
        actual_backend="cpu",
        requested_backend=req_backend,
        device_name=None,
        fallback_reason=fallback_reason,
        n_pixels=n_pixels,
    )
    return res


def pyfai_integrate2d_batch(
    ai: Any,
    frames: Sequence[Any] | Any,
    npt_rad: int,
    npt_azim: int = 360,
    *,
    split: str = "bbox",
    algo: str = "csr",
    backend: str | None = None,
    device: str | None = None,
    **kwargs: Any,
) -> list[Any]:
    """VRAM-batched multi-frame ``pyFAI`` 2D ``(q, chi)`` OpenCL polar integration.

    Reuses the compiled discrete NVIDIA OpenCL CSR lookup table across frames in
    VRAM-sized chunks (~65% of available discrete VRAM) with automatic OOM halving and clean
    Cython CPU fallback per frame.
    """

    npt_r = _validate_positive_int("npt_rad", npt_rad, min_value=1)
    npt_a = _validate_positive_int("npt_azim", npt_azim, min_value=1)
    frame_list = list(frames)
    if not frame_list:
        return []
    first_pixels = int(getattr(frame_list[0], "size", 0) or 1)
    policy = resolve_compute_policy(backend=backend, device=device)
    chunk_sz = compute_vram_batch_size(
        first_pixels,
        bytes_per_element=24,
        min_batch=1,
        max_batch=max(1, min(len(frame_list), 256)),
        policy=policy,
    )
    results: list[Any] = []
    idx = 0
    cur_backend = backend
    while idx < len(frame_list):
        end = min(len(frame_list), idx + chunk_sz)
        batch_results: list[Any] = []
        try:
            for f in frame_list[idx:end]:
                batch_results.append(
                    pyfai_integrate2d(
                        ai,
                        f,
                        npt_r,
                        npt_a,
                        split=split,
                        algo=algo,
                        backend=cur_backend,
                        device=device,
                        **kwargs,
                    )
                )
            results.extend(batch_results)
            idx = end
        except MemoryError:
            if chunk_sz > 1:
                chunk_sz = max(1, chunk_sz // 2)
                continue
            if cur_backend == "cpu":
                raise
            cur_backend = "cpu"
    return results


# ---------------------------------------------------------------------------
# Live GPU vs CPU Benchmark (used by bsaxs-doctor --benchmark)
# ---------------------------------------------------------------------------

def run_compute_benchmark(
    *,
    shape: tuple[int, int] = (1024, 1024),
    repeats: int = 3,
    backend: str | None = None,
    device: str | None = None,
) -> dict[str, Any]:
    """Run live GPU vs CPU 2D SAXS benchmarks and parity checks."""

    import numpy as np

    h, w = int(shape[0]), int(shape[1])
    n_rep = max(1, int(repeats))
    policy = resolve_compute_policy(backend=backend, device=device)

    rng = np.random.default_rng(2026)
    yy, xx = np.mgrid[-h // 2 : h - h // 2, -w // 2 : w - w // 2].astype(np.float64)
    qx = np.ascontiguousarray(xx * 0.004)
    qy = np.ascontiguousarray(yy * 0.004)
    q_arr = np.ascontiguousarray(np.hypot(qx, qy))
    ang_arr = np.ascontiguousarray(np.arctan2(qy, qx))
    img = np.ascontiguousarray(
        50.0
        + 120.0 * np.exp(-0.5 * ((q_arr - 0.8) / 0.12) ** 2) * (1.0 + 0.5 * np.cos(2.0 * ang_arr))
        + rng.normal(0.0, 0.5, size=(h, w)),
        dtype=np.float64,
    )
    usable = np.ones((h, w), dtype=bool)
    usable[h // 2 - 12 : h // 2 + 12, w // 2 - 12 : w // 2 + 12] = False
    fp = f"bench-{h}x{w}"

    def _time_fn(fn: Any) -> tuple[float, Any]:
        # Warmup once
        out = fn()
        times: list[float] = []
        for _ in range(n_rep):
            t0 = time.perf_counter()
            out = fn()
            times.append((time.perf_counter() - t0) * 1000.0)
        return float(min(times)), out

    def _safe_diff(a: np.ndarray, b: np.ndarray) -> float | None:
        both = np.isfinite(a) & np.isfinite(b)
        if not np.any(both):
            return 0.0
        val = float(np.max(np.abs(a[both] - b[both])))
        return val if math.isfinite(val) else None

    # 1. density2d sector radial binning
    cpu_sec_ms, cpu_sec = _time_fn(
        lambda: gpu_bin_sector_profile(
            img,
            qx,
            qy,
            q_min=0.1,
            q_max=1.8,
            azimuth_center_deg=25.0,
            azimuth_half_width_deg=18.0,
            n_q=120,
            valid_mask=usable,
            backend="cpu",
        )
    )
    gpu_sec_ms, gpu_sec = _time_fn(
        lambda: gpu_bin_sector_profile(
            img,
            qx,
            qy,
            q_min=0.1,
            q_max=1.8,
            azimuth_center_deg=25.0,
            azimuth_half_width_deg=18.0,
            n_q=120,
            valid_mask=usable,
            backend=policy.requested_backend,
            device=policy.device_spec,
            force_gpu=policy.uses_gpu,
            geometry_fingerprint=fp,
        )
    )

    # 2. 2D polar/annular binning (40 rings x 72 angles)
    cpu_pol_ms, cpu_pol = _time_fn(
        lambda: gpu_polar_bin_2d(
            img, q_arr, ang_arr, usable, q_min=0.1, q_max=1.8, n_q=40, n_angle=72, backend="cpu"
        )
    )
    gpu_pol_ms, gpu_pol = _time_fn(
        lambda: gpu_polar_bin_2d(
            img,
            q_arr,
            ang_arr,
            usable,
            q_min=0.1,
            q_max=1.8,
            n_q=40,
            n_angle=72,
            backend=policy.requested_backend,
            device=policy.device_spec,
            force_gpu=policy.uses_gpu,
            geometry_fingerprint=fp,
        )
    )

    # 3. Multi-sector 72 overlapping sectors x 120 radial bins
    in_win = (q_arr >= 0.1) & (q_arr <= 1.8)
    qv = q_arr[in_win]
    av_deg = np.mod(np.degrees(ang_arr[in_win]), 360.0)
    iv = img[in_win]
    fv = usable[in_win]
    q_edges = np.linspace(0.1, 1.8, 121, dtype=np.float64)
    centres = np.arange(0.0, 360.0, 5.0, dtype=np.float64)
    cpu_ms_ms, cpu_ms = _time_fn(
        lambda: gpu_bin_multi_sector_profiles(
            qv,
            av_deg,
            iv,
            fv,
            q_edges=q_edges,
            sector_centers_deg=centres,
            sector_width_deg=10.0,
            backend="cpu",
        )
    )
    gpu_ms_ms, gpu_ms = _time_fn(
        lambda: gpu_bin_multi_sector_profiles(
            qv,
            av_deg,
            iv,
            fv,
            q_edges=q_edges,
            sector_centers_deg=centres,
            sector_width_deg=10.0,
            backend=policy.requested_backend,
            device=policy.device_spec,
            force_gpu=policy.uses_gpu,
        )
    )

    benchmarks: dict[str, Any] = {
        "density2d_sector_binning": {
            "cpu_ms": round(cpu_sec_ms, 3),
            "gpu_ms": round(gpu_sec_ms, 3),
            "speedup": round(cpu_sec_ms / max(gpu_sec_ms, 1e-6), 2),
            "backend_used": gpu_sec["backend_used"],
            "max_abs_diff": _safe_diff(cpu_sec["intensity"], gpu_sec["intensity"]),
        },
        "polar_2d_annular_binning": {
            "cpu_ms": round(cpu_pol_ms, 3),
            "gpu_ms": round(gpu_pol_ms, 3),
            "speedup": round(cpu_pol_ms / max(gpu_pol_ms, 1e-6), 2),
            "backend_used": gpu_pol["backend_used"],
            "max_abs_diff": _safe_diff(cpu_pol["profile"], gpu_pol["profile"]),
        },
        "multi_sector_72x120_binning": {
            "cpu_ms": round(cpu_ms_ms, 3),
            "gpu_ms": round(gpu_ms_ms, 3),
            "speedup": round(cpu_ms_ms / max(gpu_ms_ms, 1e-6), 2),
            "backend_used": gpu_ms["backend_used"],
            "max_abs_diff": _safe_diff(
                np.divide(
                    cpu_ms["raw_sums"],
                    cpu_ms["raw_counts"],
                    out=np.full_like(cpu_ms["raw_sums"], np.nan),
                    where=cpu_ms["raw_counts"] > 0,
                ),
                np.divide(
                    gpu_ms["raw_sums"],
                    gpu_ms["raw_counts"],
                    out=np.full_like(gpu_ms["raw_sums"], np.nan),
                    where=gpu_ms["raw_counts"] > 0,
                ),
            ),
        },
    }

    # 4. Butterfly curvature ridge masked Gaussian smooth
    cpu_gs_ms, cpu_gs = _time_fn(
        lambda: gpu_masked_gaussian_smooth_2d(img, usable, sigma=2.5, backend="cpu")
    )
    gpu_gs_ms, gpu_gs = _time_fn(
        lambda: gpu_masked_gaussian_smooth_2d(
            img,
            usable,
            sigma=2.5,
            backend=policy.requested_backend,
            device=policy.device_spec,
            force_gpu=policy.uses_gpu,
        )
    )
    benchmarks["curvature_ridge_smooth_2d"] = {
        "cpu_ms": round(cpu_gs_ms, 3),
        "gpu_ms": round(gpu_gs_ms, 3),
        "speedup": round(cpu_gs_ms / max(gpu_gs_ms, 1e-6), 2),
        "backend_used": gpu_gs["backend_used"],
        "max_abs_diff": _safe_diff(cpu_gs["numerator"], gpu_gs["numerator"]),
    }

    # 5. Ring / ellipse contour azimuthal profile evaluation
    cpu_el_ms, cpu_el = _time_fn(
        lambda: gpu_sample_ellipse_azimuthal_profile(
            img, qx, qy, a_semi=0.85, b_semi=0.65, theta_rad=0.35, half_band_q=0.06, n_bins=180,
            valid_mask=usable, backend="cpu",
        )
    )
    gpu_el_ms, gpu_el = _time_fn(
        lambda: gpu_sample_ellipse_azimuthal_profile(
            img, qx, qy, a_semi=0.85, b_semi=0.65, theta_rad=0.35, half_band_q=0.06, n_bins=180,
            valid_mask=usable, backend=policy.requested_backend, device=policy.device_spec,
            force_gpu=policy.uses_gpu,
        )
    )
    benchmarks["ellipse_azimuthal_profile"] = {
        "cpu_ms": round(cpu_el_ms, 3),
        "gpu_ms": round(gpu_el_ms, 3),
        "speedup": round(cpu_el_ms / max(gpu_el_ms, 1e-6), 2),
        "backend_used": gpu_el["backend_used"],
        "max_abs_diff": _safe_diff(cpu_el["intensity"], gpu_el["intensity"]),
    }

    # 4. Optional pyFAI OpenCL vs Cython 2D integration benchmark
    try:
        from pyFAI.integrator.azimuthal import AzimuthalIntegrator  # type: ignore[import-not-found]

        ai = AzimuthalIntegrator(
            dist=1.0,
            poni1=h * 0.5 * 172e-6,
            poni2=w * 0.5 * 172e-6,
            pixel1=172e-6,
            pixel2=172e-6,
            wavelength=1.0e-10,
        )
        img_f32 = img.astype(np.float32)
        cpu_pf_ms, cpu_pf = _time_fn(lambda: pyfai_integrate2d(ai, img_f32, 256, 72, backend="cpu"))
        gpu_pf_ms, gpu_pf = _time_fn(
            lambda: pyfai_integrate2d(
                ai,
                img_f32,
                256,
                72,
                backend=policy.requested_backend,
                device=policy.device_spec,
            )
        )
        benchmarks["pyfai_integrate2d"] = {
            "cpu_ms": round(cpu_pf_ms, 3),
            "gpu_ms": round(gpu_pf_ms, 3),
            "speedup": round(cpu_pf_ms / max(gpu_pf_ms, 1e-6), 2),
            "backend_used": str(getattr(gpu_pf, "method", "unknown")),
            "max_abs_diff": _safe_diff(
                np.asarray(cpu_pf.intensity, dtype=np.float64),
                np.asarray(gpu_pf.intensity, dtype=np.float64),
            ),
        }
    except Exception:
        pass

    return {
        "shape": [h, w],
        "n_pixels": h * w,
        "repeats": n_rep,
        "policy": policy.to_dict(),
        "benchmarks": benchmarks,
    }


__all__ = [
    "ComputeCapabilities",
    "ComputeExecutionTracker",
    "ComputePolicy",
    "DEFAULT_GPU_MIN_PIXELS",
    "ENV_COMPUTE_BACKEND",
    "ENV_GPU_DEVICE",
    "ENV_GPU_MIN_PIXELS",
    "ENV_WORKERS",
    "GPUDeviceInfo",
    "VALID_COMPUTE_BACKENDS",
    "apply_worker_blas_guard",
    "classify_gpu_device",
    "compute_vram_batch_size",
    "detect_compute_capabilities",
    "detect_cpu_topology",
    "gpu_azimuthal_harmonics",
    "gpu_bin_azimuthal_profile",
    "gpu_bin_multi_sector_profiles",
    "gpu_bin_sector_profile",
    "gpu_masked_gaussian_smooth_2d",
    "gpu_polar_bin_2d",
    "gpu_sample_ellipse_azimuthal_profile",
    "normalize_compute_backend",
    "pyfai_integrate1d",
    "pyfai_integrate2d",
    "pyfai_integrate2d_batch",
    "query_gpu_vram_bytes",
    "rank_gpu_devices",
    "record_compute_execution",
    "reset_compute_cache",
    "resolve_compute_policy",
    "resolve_pyfai_method",
    "resolve_workers",
    "run_compute_benchmark",
    "score_gpu_device",
    "select_gpu_device",
    "track_compute_execution",
    "use_compute_policy",
    "worker_process_initializer",
]
