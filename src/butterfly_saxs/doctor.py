"""Environment diagnostics for first-run and support workflows.

The module intentionally depends only on the Python standard library so it can
explain a broken scientific/UI environment instead of failing while importing
the package's optional stacks.
"""

from __future__ import annotations

import argparse
import importlib
import importlib.metadata
import json
import os
import platform
import re
import sys
import tomllib
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

from . import __version__

SUPPORTED_MIN = (3, 11)
SUPPORTED_MAX_EXCLUSIVE = (3, 14)

_CORE_MODULES: tuple[tuple[str, str, str], ...] = (
    ("NumPy", "numpy", "numpy"),
    ("SciPy", "scipy", "scipy"),
    ("Matplotlib", "matplotlib", "matplotlib"),
    ("FabIO", "fabio", "fabio"),
    ("pyFAI", "pyFAI", "pyFAI"),
    ("tifffile", "tifffile", "tifffile"),
    ("PyYAML", "yaml", "PyYAML"),
)
_UI_MODULES: tuple[tuple[str, str, str], ...] = (
    ("PySide6", "PySide6.QtWidgets", "PySide6"),
    ("pyqtgraph", "pyqtgraph", "pyqtgraph"),
)
_OPTIONAL_MODULES: tuple[tuple[str, str, str], ...] = (
    ("h5py (HDF5)", "h5py", "h5py"),
    ("PyOpenCL (GPU)", "pyopencl", "pyopencl"),
)


@dataclass(frozen=True)
class DiagnosticCheck:
    """One machine-readable environment check."""

    name: str
    category: str
    required: bool
    ok: bool
    detail: str
    remediation: str = ""


def _version_text(
    distribution: str,
    *,
    version_getter: Callable[[str], str],
) -> str:
    try:
        return str(version_getter(distribution))
    except importlib.metadata.PackageNotFoundError:
        return "installed (version metadata unavailable)"
    except Exception as exc:  # pragma: no cover - unusual metadata backends
        return f"installed (version lookup failed: {type(exc).__name__})"


def _is_this_project(root: Path) -> bool:
    pyproject = root / "pyproject.toml"
    if not pyproject.is_file():
        return False
    try:
        with pyproject.open("rb") as handle:
            parsed = tomllib.load(handle)
    except (OSError, tomllib.TOMLDecodeError):
        return False
    project = parsed.get("project", {}) if isinstance(parsed, dict) else {}
    return isinstance(project, dict) and project.get("name") == "butterfly-saxs"


def _project_root(cwd: Path) -> Path:
    candidate = cwd.expanduser().resolve(strict=False)
    if candidate.is_file():
        candidate = candidate.parent
    for root in (candidate, *candidate.parents):
        if _is_this_project(root):
            return root
    module_file = Path(__file__).resolve()
    for root in (module_file.parent, *module_file.parents):
        if _is_this_project(root):
            return root
    return candidate


def _declared_specifiers(root: Path, *, require_ui: bool) -> dict[str, str]:
    """Read the project's real dependency declarations without importing it."""

    pyproject = root / "pyproject.toml"
    document: dict[str, Any] = {}
    if pyproject.is_file():
        try:
            with pyproject.open("rb") as handle:
                parsed = tomllib.load(handle)
            if isinstance(parsed, dict):
                document = parsed
        except (OSError, tomllib.TOMLDecodeError):
            document = {}
    project = document.get("project", {}) if isinstance(document, dict) else {}
    dependencies: list[Any] = []
    if isinstance(project, dict):
        raw = project.get("dependencies", [])
        if isinstance(raw, list):
            dependencies.extend(raw)
        optional = project.get("optional-dependencies", {})
        if require_ui and isinstance(optional, dict) and isinstance(optional.get("ui"), list):
            dependencies.extend(optional["ui"])
    specs: dict[str, str] = {}
    requirement_pattern = re.compile(
        r"^\s*([A-Za-z0-9_.-]+)(?:\[[^\]]+\])?\s*([^;]*)"
    )
    for raw in dependencies:
        if not isinstance(raw, str):
            continue
        match = requirement_pattern.match(raw)
        if match is None:
            continue
        name, specifier = match.groups()
        specs[name.casefold().replace("_", "-")] = specifier.strip()
    if not specs:
        try:
            installed_requirements = importlib.metadata.requires("butterfly-saxs") or []
        except importlib.metadata.PackageNotFoundError:
            installed_requirements = []
        extra_pattern = re.compile(r"""\bextra\s*==\s*['"]([^'"]+)['"]""")
        for raw in installed_requirements:
            if not isinstance(raw, str):
                continue
            base, _sep, marker = raw.partition(";")
            extra_match = extra_pattern.search(marker) if marker else None
            if extra_match is not None:
                # Ignore optional extras unless the caller explicitly requested
                # that extra (currently only ``ui``).
                if not (require_ui and extra_match.group(1).casefold() == "ui"):
                    continue
            match = requirement_pattern.match(base)
            if match is None:
                continue
            name, specifier = match.groups()
            key = name.casefold().replace("_", "-")
            if extra_match is None or key not in specs:
                specs[key] = specifier.strip()
    return specs


_PEP440_RE = re.compile(
    r"^\s*(?:(?P<epoch>\d+)!)?"
    r"(?P<release>\d+(?:\.\d+)*)"
    r"(?:[-_.]?(?P<pre_l>a|alpha|b|beta|rc|c|pre|preview)[-_.]?(?P<pre_n>\d*))?"
    r"(?:[-_.]?(?:post|rev|r)[-_.]?(?P<post_n>\d*))?"
    r"(?:[-_.]?dev[-_.]?(?P<dev_n>\d*))?"
    r"(?:\+[^\s]+)?\s*$",
    re.IGNORECASE,
)


def _parse_fallback_version(
    value: str,
) -> tuple[int, tuple[int, ...], int, int, int, int] | None:
    """Parse a PEP 440 version into a comparable tuple with pre/post/dev ordering."""

    match = _PEP440_RE.match(str(value))
    if match is None:
        return None
    epoch = int(match.group("epoch") or 0)
    release = tuple(int(part) for part in match.group("release").split("."))
    pre_label = (match.group("pre_l") or "").lower()
    post_raw = match.group("post_n")
    dev_raw = match.group("dev_n")
    has_post = re.search(r"(?:post|rev|r)\d*", str(value), re.IGNORECASE) is not None and post_raw is not None
    has_dev = re.search(r"dev\d*", str(value), re.IGNORECASE) is not None and dev_raw is not None
    pre_num = int(match.group("pre_n") or 0) if pre_label else 0
    post_num = int(post_raw or 0) if has_post else -1
    dev_num = int(dev_raw or 0) if has_dev else -1
    if pre_label in {"a", "alpha"}:
        stage = -3
    elif pre_label in {"b", "beta"}:
        stage = -2
    elif pre_label in {"rc", "c", "pre", "preview"}:
        stage = -1
    elif has_dev and not has_post:
        stage = -4
    elif has_post:
        stage = 1
    else:
        stage = 0
    return epoch, release, stage, pre_num, post_num, dev_num


def _compare_fallback_versions(
    left: tuple[int, tuple[int, ...], int, int, int, int],
    right: tuple[int, tuple[int, ...], int, int, int, int],
) -> int:
    if left[0] != right[0]:
        return -1 if left[0] < right[0] else 1
    width = max(len(left[1]), len(right[1]))
    l_rel = left[1] + (0,) * (width - len(left[1]))
    r_rel = right[1] + (0,) * (width - len(right[1]))
    if l_rel != r_rel:
        return -1 if l_rel < r_rel else 1
    l_tail = left[2:]
    r_tail = right[2:]
    if l_tail != r_tail:
        return -1 if l_tail < r_tail else 1
    return 0


def _version_key(value: str) -> tuple[int, ...] | None:
    parsed = _parse_fallback_version(value)
    if parsed is not None:
        return parsed[1]
    parts = re.findall(r"\d+", str(value))
    if not parts:
        return None
    return tuple(int(part) for part in parts[:4])


def _version_satisfies(version: str, specifier: str) -> bool:
    if not specifier:
        return True
    try:
        from packaging.specifiers import InvalidSpecifier, SpecifierSet
        from packaging.version import InvalidVersion, Version
    except ImportError:
        SpecifierSet = None  # type: ignore[assignment]
        Version = None  # type: ignore[assignment]
        InvalidSpecifier = ValueError  # type: ignore[assignment]
        InvalidVersion = ValueError  # type: ignore[assignment]

    if SpecifierSet is not None and Version is not None:
        try:
            parsed_version = Version(str(version))
            spec_set = SpecifierSet(str(specifier))
        except (InvalidVersion, InvalidSpecifier):
            pass
        else:
            return bool(spec_set.contains(parsed_version, prereleases=None))

    actual = _parse_fallback_version(version)
    if actual is None:
        return False
    for raw_clause in specifier.split(","):
        clause = raw_clause.strip()
        if not clause:
            continue
        match = re.match(r"^(~=|==|!=|>=|<=|>|<)\s*([0-9][^,\s]*)$", clause)
        if match is None:
            return False
        operator, target_text = match.groups()
        target = _parse_fallback_version(target_text)
        if target is None:
            return False
        cmp = _compare_fallback_versions(actual, target)
        if operator == "==" and cmp != 0:
            return False
        if operator == "!=" and cmp == 0:
            return False
        if operator == ">=" and cmp < 0:
            return False
        if operator == "<=" and cmp > 0:
            return False
        if operator == ">" and cmp <= 0:
            return False
        if operator == "<" and cmp >= 0:
            return False
        if operator == "~=":
            prefix_len = max(1, len(target[1]) - 1)
            padded_actual = actual[1] + (0,) * max(0, prefix_len - len(actual[1]))
            if cmp < 0 or actual[0] != target[0] or padded_actual[:prefix_len] != target[1][:prefix_len]:
                return False
    return True


def _dependency_check(
    display_name: str,
    module_name: str,
    distribution: str,
    *,
    category: str,
    required: bool,
    importer: Callable[[str], Any],
    version_getter: Callable[[str], str],
    specifier: str = "",
    cwd: Path | None = None,
) -> DiagnosticCheck:
    try:
        importer(module_name)
    except Exception as exc:  # noqa: BLE001 - diagnostics must report import/DLL errors
        return DiagnosticCheck(
            name=display_name,
            category=category,
            required=required,
            ok=False,
            detail=f"{type(exc).__name__}: {exc}",
            remediation=_repair_command(cwd),
        )
    try:
        version = str(version_getter(distribution))
    except Exception as exc:  # noqa: BLE001 - metadata failure is not readiness
        return DiagnosticCheck(
            name=display_name,
            category=category,
            required=required,
            ok=False,
            detail=f"version metadata unavailable: {type(exc).__name__}",
            remediation=_repair_command(cwd),
        )
    if specifier and not _version_satisfies(version, specifier):
        return DiagnosticCheck(
            name=display_name,
            category=category,
            required=required,
            ok=False,
            detail=f"{version} does not satisfy {specifier}",
            remediation=_repair_command(cwd),
        )
    return DiagnosticCheck(
        name=display_name,
        category=category,
        required=required,
        ok=True,
        detail=f"{version}{(' ' + specifier) if specifier else ''}",
    )


def _repair_command(cwd: Path | None = None) -> str:
    root = _project_root(Path.cwd() if cwd is None else Path(cwd))
    constraint = root / "constraints" / "validation-py311-313.txt"
    if (root / "pyproject.toml").exists():
        if constraint.exists():
            return (
                f'"{sys.executable}" -m pip install '
                '-c constraints/validation-py311-313.txt -e ".[all]"'
            )
        return f'"{sys.executable}" -m pip install -e ".[all]"'
    return (
        "Run from the WingSAXS project directory, then install "
        'with: python -m pip install -e ".[all]"'
    )


def _collect_compute_checks(
    *,
    compute_backend: str | None = None,
    gpu_device: str | None = None,
) -> tuple[list[DiagnosticCheck], dict[str, Any]]:
    """Build non-blocking CPU/RAM/GPU/OpenCL/CUDA readiness checks."""

    from .compute import detect_compute_capabilities, resolve_compute_policy

    caps = detect_compute_capabilities()
    policy = resolve_compute_policy(backend=compute_backend, device=gpu_device, capabilities=caps)
    ram_note = (
        f", {caps.total_ram_mb / 1024.0:.1f} GB RAM ({caps.available_ram_mb / 1024.0:.1f} GB avail)"
        if caps.total_ram_mb > 0
        else ""
    )
    checks: list[DiagnosticCheck] = [
        DiagnosticCheck(
            name="CPU Cores",
            category="compute",
            required=False,
            ok=caps.physical_cores >= 1,
            detail=(
                f"{caps.physical_cores} physical / {caps.logical_cores} logical cores"
                f"{ram_note} (auto workers={policy.workers}, model={caps.cpu_model})"
            ),
        ),
        DiagnosticCheck(
            name="Default Compute Acceleration",
            category="compute",
            required=False,
            ok=True,
            detail=(
                f"GPU default enabled ({policy.effective_backend} on "
                f"{policy.selected_device.name}, {policy.selected_device.memory_mb} MB VRAM, "
                f"discrete={policy.selected_device.is_discrete})"
                if policy.uses_gpu and policy.selected_device is not None
                else f"CPU mode active ({policy.fallback_reason or 'cpu requested'})"
            ),
        ),
    ]

    sel_ocl = caps.selected_opencl_device
    if sel_ocl is not None:
        ocl_detail = (
            f"{sel_ocl.name} [{sel_ocl.selector}] on {sel_ocl.platform_name} "
            f"({sel_ocl.compute_units} CU, {sel_ocl.memory_mb} MB, "
            f"FP64={sel_ocl.fp64}, driver={sel_ocl.driver_version or 'unknown'})"
        )
        checks.append(
            DiagnosticCheck(
                name="OpenCL Discrete GPU",
                category="compute",
                required=False,
                ok=True,
                detail=ocl_detail,
            )
        )
    else:
        checks.append(
            DiagnosticCheck(
                name="OpenCL Discrete GPU",
                category="compute",
                required=False,
                ok=False,
                detail=caps.pyopencl_error or "no discrete OpenCL GPU detected (CPU fallback active)",
                remediation='Install GPU extra: python -m pip install -e ".[gpu]"',
            )
        )

    if caps.rejected_igpu_devices:
        igpu_names = ", ".join(f"{d.name} [{d.selector}] ({d.compute_units} CU)" for d in caps.rejected_igpu_devices)
        if sel_ocl is not None and sel_ocl.is_discrete:
            priority_ok = True
            priority_detail = (
                f"discrete {sel_ocl.name} [{sel_ocl.selector}] strictly prioritized over "
                f"integrated GPU(s): {igpu_names}"
            )
        else:
            priority_ok = True
            priority_detail = (
                f"integrated GPU(s) excluded from auto-selection: {igpu_names} "
                "(CPU fallback used when no discrete GPU is present)"
            )
        checks.append(
            DiagnosticCheck(
                name="Multi-GPU Discrete Priority",
                category="compute",
                required=False,
                ok=priority_ok,
                detail=priority_detail,
            )
        )

    cuda_ok = bool(caps.cupy_usable or caps.torch_cuda_usable)
    cuda_parts: list[str] = []
    if caps.cupy_usable:
        names = ", ".join(d.name for d in caps.cupy_devices) or "CUDA"
        cuda_parts.append(f"CuPy {caps.cupy_version} usable ({names})")
    elif caps.cupy_available:
        cuda_parts.append(f"CuPy {caps.cupy_version} unavailable ({caps.cupy_error})")
    else:
        cuda_parts.append("CuPy not installed")
    if caps.torch_cuda_usable:
        names = ", ".join(d.name for d in caps.torch_devices) or "CUDA"
        cuda_parts.append(f"PyTorch {caps.torch_version} CUDA {caps.torch_cuda_version} usable ({names})")
    elif caps.torch_available:
        cuda_parts.append(f"PyTorch {caps.torch_version} ({caps.torch_error or 'CPU-only'})")
    else:
        cuda_parts.append("PyTorch not installed")
    checks.append(
        DiagnosticCheck(
            name="CUDA Runtime (CuPy / PyTorch)",
            category="compute",
            required=False,
            ok=cuda_ok,
            detail="; ".join(cuda_parts),
            remediation="Optional: install a CUDA-matched CuPy or PyTorch build for native CUDA acceleration (PyOpenCL GPU remains active).",
        )
    )

    checks.append(
        DiagnosticCheck(
            name="GPU Architecture Forward Readiness (e.g. Blackwell sm_120)",
            category="compute",
            required=False,
            ok=caps.blackwell_sm120_ready,
            detail=" | ".join(caps.blackwell_readiness_notes),
            remediation='Install pyopencl (pip install -e ".[gpu]") for driver-JIT OpenCL GPU support across NVIDIA architectures.',
        )
    )

    checks.append(
        DiagnosticCheck(
            name="pyFAI OpenCL Integration",
            category="compute",
            required=False,
            ok=caps.pyfai_opencl_available,
            detail=(
                f"pyFAI {caps.pyfai_version} OpenCL ready on {sel_ocl.name} [{sel_ocl.selector}]"
                if caps.pyfai_opencl_available and sel_ocl is not None
                else f"pyFAI {caps.pyfai_version or 'unavailable'} using Cython CPU fallback"
            ),
        )
    )

    return checks, {
        "gpu_default_enabled": bool(policy.uses_gpu),
        "effective_backend": policy.effective_backend,
        "active_gpu_device": policy.selected_device.name if policy.selected_device is not None else None,
        "active_gpu_vram_mb": (
            int(policy.selected_device.memory_mb) if policy.selected_device is not None else 0
        ),
        "capabilities": caps.to_dict(),
        "policy": policy.to_dict(),
    }


def collect_diagnostics(
    *,
    require_ui: bool = False,
    importer: Callable[[str], Any] = importlib.import_module,
    version_getter: Callable[[str], str] = importlib.metadata.version,
    version_info: Sequence[int] | None = None,
    cwd: str | os.PathLike[str] | None = None,
    include_compute: bool | None = None,
    benchmark: bool = False,
    benchmark_shape: tuple[int, int] = (1024, 1024),
    benchmark_repeats: int = 3,
    compute_backend: str | None = None,
    gpu_device: str | None = None,
) -> dict[str, Any]:
    """Collect deterministic environment checks without starting Qt."""

    root = _project_root(Path.cwd() if cwd is None else Path(cwd))
    declared = _declared_specifiers(root, require_ui=bool(require_ui))
    core_declared = {
        distribution.casefold().replace("_", "-")
        for _display, _module, distribution in _CORE_MODULES
    }
    ui_declared = {
        distribution.casefold().replace("_", "-")
        for _display, _module, distribution in _UI_MODULES
    }
    declarations_complete = core_declared <= set(declared)
    version = tuple(version_info or sys.version_info[:3])
    python_ok = SUPPORTED_MIN <= version[:2] < SUPPORTED_MAX_EXCLUSIVE
    checks: list[DiagnosticCheck] = [
        DiagnosticCheck(
            name="Python",
            category="runtime",
            required=True,
            ok=python_ok,
            detail=(
                f"{version[0]}.{version[1]}.{version[2]} "
                f"({sys.executable})"
            ),
            remediation=(
                ""
                if python_ok
                else "Use Python 3.11, 3.12, or 3.13; Python 3.14+ is unsupported."
            ),
        )
    ]
    for display_name, module_name, distribution in _CORE_MODULES:
        checks.append(
            _dependency_check(
                display_name,
                module_name,
                distribution,
                category="core",
                required=True,
                importer=importer,
                version_getter=version_getter,
                specifier=(
                    declared.get(distribution.casefold().replace("_", "-"), "")
                    if declarations_complete
                    else ""
                ),
                cwd=root,
            )
        )
    for display_name, module_name, distribution in _UI_MODULES:
        checks.append(
            _dependency_check(
                display_name,
                module_name,
                distribution,
                category="ui",
                required=bool(require_ui),
                importer=importer,
                version_getter=version_getter,
                specifier=(
                    declared.get(distribution.casefold().replace("_", "-"), "")
                    if declarations_complete and ui_declared <= set(declared)
                    else ""
                ),
                cwd=root,
            )
        )
    for display_name, module_name, distribution in _OPTIONAL_MODULES:
        checks.append(
            _dependency_check(
                display_name,
                module_name,
                distribution,
                category="optional",
                required=False,
                importer=importer,
                version_getter=version_getter,
                specifier=declared.get(distribution.casefold().replace("_", "-"), ""),
                cwd=root,
            )
        )

    probe_compute = (importer is importlib.import_module) if include_compute is None else bool(include_compute)
    compute_summary: dict[str, Any] | None = None
    if probe_compute:
        try:
            compute_checks, compute_summary = _collect_compute_checks(
                compute_backend=compute_backend,
                gpu_device=gpu_device,
            )
            checks.extend(compute_checks)
        except Exception as exc:  # noqa: BLE001 - compute diagnostics must never crash doctor
            checks.append(
                DiagnosticCheck(
                    name="Compute Probe",
                    category="compute",
                    required=False,
                    ok=False,
                    detail=f"{type(exc).__name__}: {exc}",
                )
            )

    benchmark_summary: dict[str, Any] | None = None
    if benchmark:
        from .compute import run_compute_benchmark

        benchmark_summary = run_compute_benchmark(
            shape=benchmark_shape,
            repeats=max(1, int(benchmark_repeats)),
            backend=compute_backend,
            device=gpu_device,
        )

    required_failures = [check for check in checks if check.required and not check.ok]
    report: dict[str, Any] = {
        "schema_version": 1,
        "ready": not required_failures,
        "require_ui": bool(require_ui),
        "application": "WingSAXS",
        "distribution": "butterfly-saxs",
        "version": str(__version__),
        "python": {
            "version": platform.python_version(),
            "executable": sys.executable,
            "supported": python_ok,
            "supported_range": ">=3.11,<3.14",
        },
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
        },
        "working_directory": str(root.resolve()),
        "declared_requirements": declared,
        "requirements_declaration_complete": bool(
            declarations_complete and (not require_ui or ui_declared <= set(declared))
        ),
        "checks": [asdict(check) for check in checks],
        "required_failures": [check.name for check in required_failures],
        "repair_command": _repair_command(root),
    }
    if compute_summary is not None:
        report["compute"] = compute_summary
    if benchmark_summary is not None:
        report["benchmark"] = benchmark_summary
    return report


def _format_text(report: dict[str, Any]) -> str:
    status = "READY" if report["ready"] else "NOT READY"
    lines = [
        "WingSAXS environment diagnostics / 环境诊断",
        f"Status / 状态: {status}",
        f"Python support: {report['python']['supported_range']}",
        "",
    ]
    for check in report["checks"]:
        if check["ok"]:
            marker = "OK"
        elif check["required"]:
            marker = "FAIL"
        else:
            marker = "OPTIONAL-MISSING"
        requirement = "required" if check["required"] else "optional"
        lines.append(
            f"[{marker}] {check['name']} ({check['category']}, {requirement}): "
            f"{check['detail']}"
        )
    bench = report.get("benchmark")
    if isinstance(bench, dict) and isinstance(bench.get("benchmarks"), dict):
        shape = bench.get("shape", [])
        policy = bench.get("policy", {})
        sel = policy.get("selected_device") if isinstance(policy, dict) else None
        dev_label = sel.get("name") if isinstance(sel, dict) else "CPU"
        lines.extend(
            [
                "",
                f"Live 2D SAXS Benchmark ({shape[0]}x{shape[1] if len(shape) > 1 else ''}, device={dev_label}):",
            ]
        )
        for name, metrics in bench["benchmarks"].items():
            lines.append(
                f"  - {name}: CPU={metrics['cpu_ms']:.2f} ms | "
                f"GPU={metrics['gpu_ms']:.2f} ms | "
                f"speedup={metrics['speedup']:.2f}x | "
                f"max_abs_diff={metrics['max_abs_diff']} | "
                f"backend={metrics['backend_used']}"
            )
    if not report["ready"]:
        lines.extend(
            [
                "",
                "Repair / 修复建议:",
                report["repair_command"],
            ]
        )
    return "\n".join(lines)


def _parse_benchmark_shape(value: str) -> tuple[int, int]:
    parts = [p for p in str(value).replace("×", "x").replace(",", "x").split("x") if p]
    if len(parts) != 2:
        raise argparse.ArgumentTypeError("benchmark shape must be HxW, e.g. 1024x1024")
    try:
        h, w = int(parts[0]), int(parts[1])
    except ValueError as exc:
        raise argparse.ArgumentTypeError("benchmark shape must be HxW integers") from exc
    if h < 16 or w < 16:
        raise argparse.ArgumentTypeError("benchmark shape dimensions must be >= 16")
    return (h, w)


def _parse_benchmark_repeats(value: str) -> int:
    try:
        rep = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("benchmark repeats must be a positive integer") from exc
    if rep < 1:
        raise argparse.ArgumentTypeError("benchmark repeats must be >= 1")
    return rep


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="bsaxs-doctor",
        description=(
            "Check the supported Python version, WingSAXS dependencies, "
            "and CPU/GPU compute readiness without opening the GUI."
        ),
    )
    parser.add_argument(
        "--require-ui",
        action="store_true",
        help="Treat PySide6 and pyqtgraph as required.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print a strict machine-readable JSON report.",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Print nothing; communicate readiness through the exit code.",
    )
    parser.add_argument(
        "--benchmark",
        action="store_true",
        help="Run live GPU vs CPU 2D SAXS compute benchmarks and parity checks.",
    )
    parser.add_argument(
        "--benchmark-shape",
        type=_parse_benchmark_shape,
        default=(1024, 1024),
        metavar="HxW",
        help="Synthetic detector shape for --benchmark (default 1024x1024).",
    )
    parser.add_argument(
        "--benchmark-repeats",
        "--repeats",
        dest="benchmark_repeats",
        type=_parse_benchmark_repeats,
        default=3,
        metavar="N",
        help="Number of timed repetitions per benchmark kernel (default 3).",
    )
    parser.add_argument(
        "--compute",
        choices=("auto", "gpu", "opencl", "cuda", "cpu"),
        default=None,
        help="Override compute backend for diagnostics/benchmark.",
    )
    parser.add_argument(
        "--gpu-device",
        default=None,
        metavar="SPEC",
        help="Override GPU device selector (auto, <plat>:<dev>, <idx>, or name substring).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    options = build_parser().parse_args(list(argv) if argv is not None else None)
    collect_kwargs: dict[str, Any] = {"require_ui": options.require_ui}
    if options.benchmark:
        collect_kwargs["benchmark"] = True
        collect_kwargs["benchmark_shape"] = options.benchmark_shape
        collect_kwargs["benchmark_repeats"] = options.benchmark_repeats
    if options.compute is not None:
        collect_kwargs["compute_backend"] = options.compute
    if options.gpu_device is not None:
        collect_kwargs["gpu_device"] = options.gpu_device
    report = collect_diagnostics(**collect_kwargs)
    if not options.quiet:
        if options.json:
            print(json.dumps(report, ensure_ascii=True, indent=2, allow_nan=False))
        else:
            print(_format_text(report))
    return 0 if report["ready"] else 1


if __name__ == "__main__":  # pragma: no cover - exercised through console script
    raise SystemExit(main())
