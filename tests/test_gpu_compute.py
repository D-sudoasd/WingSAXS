from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any

import numpy as np
import pytest

from butterfly_saxs import (
    azimuthal_analysis,
    compute,
    density2d,
    doctor,
    sector_peaks,
)
from butterfly_saxs.annular_trace import trace_butterfly_annuli
from butterfly_saxs.batch import FrameRef, run_batch
from butterfly_saxs.campaign import (
    init_campaign_config,
    load_campaign_config,
    run_campaign,
)
from butterfly_saxs.cli import build_parser, main as cli_main
from butterfly_saxs.compute import (
    ComputeCapabilities,
    ComputeExecutionTracker,
    GPUDeviceInfo,
    classify_gpu_device,
    detect_compute_capabilities,
    detect_cpu_topology,
    gpu_azimuthal_harmonics,
    gpu_bin_azimuthal_profile,
    gpu_bin_multi_sector_profiles,
    gpu_bin_sector_profile,
    gpu_polar_bin_2d,
    pyfai_integrate1d,
    pyfai_integrate2d,
    rank_gpu_devices,
    resolve_compute_policy,
    resolve_pyfai_method,
    resolve_workers,
    select_gpu_device,
    track_compute_execution,
    use_compute_policy,
)
from butterfly_saxs.physics.harmonics import compute_azimuthal_harmonics_and_order


def _spawn_safe_blas_probe_analyzer(frame: FrameRef, config: Any = None) -> dict[str, Any]:
    """Top-level Windows spawn-safe analyzer verifying worker BLAS guards & determinism."""

    del config
    arr = np.load(frame.path, allow_pickle=False)
    return {
        "status": "ok",
        "success": True,
        "parameters": {
            "mean": float(np.mean(arr)),
            "worker_pid": int(os.getpid()),
            "omp_threads": os.environ.get("OMP_NUM_THREADS"),
            "mkl_threads": os.environ.get("MKL_NUM_THREADS"),
            "openblas_threads": os.environ.get("OPENBLAS_NUM_THREADS"),
            "numexpr_threads": os.environ.get("NUMEXPR_NUM_THREADS"),
        },
        "metadata": {"frame_id": frame.id, "path": str(frame.path)},
    }


def _make_synthetic_2d_frame(
    shape: tuple[int, int] = (256, 256),
    seed: int = 123,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    h, w = shape
    yy, xx = np.mgrid[-h // 2 : h - h // 2, -w // 2 : w - w // 2].astype(np.float64)
    qx = np.ascontiguousarray(xx * 0.008)
    qy = np.ascontiguousarray(yy * 0.008)
    q = np.hypot(qx, qy)
    phi = np.arctan2(qy, qx)
    # Four-lobe butterfly pattern + isotropic background + mild noise
    lobe = np.exp(-0.5 * ((q - 0.55) / 0.08) ** 2) * (
        1.0 + 0.6 * np.cos(2.0 * (phi - np.deg2rad(20.0))) + 0.4 * np.cos(4.0 * phi)
    )
    image = np.ascontiguousarray(20.0 + 180.0 * lobe + rng.normal(0.0, 0.25, size=shape), dtype=np.float64)
    valid_mask = np.ones(shape, dtype=bool)
    # Beamstop mask around origin + detector gap strip
    valid_mask[q < 0.08] = False
    valid_mask[h // 2 - 2 : h // 2 + 2, :] = False
    # Inject a few NaN detector pixels to verify nonfinite flag parity
    image[10, 10] = np.nan
    image[h - 10, w - 10] = np.inf
    return image, qx, qy, valid_mask


def _has_live_discrete_gpu() -> bool:
    caps = detect_compute_capabilities()
    return caps.preferred_backend in {"cupy", "torch_cuda", "opencl"}


# ---------------------------------------------------------------------------
# 1. Lazy import & hardware ranking / RTX 5060 Ti forward compatibility
# ---------------------------------------------------------------------------

def test_compute_module_is_stdlib_only_at_import_time() -> None:
    repo_src = str(Path(__file__).resolve().parents[1] / "src")
    env = dict(os.environ)
    env["PYTHONPATH"] = repo_src
    heavy = ("numpy", "scipy", "pyopencl", "pyFAI", "torch", "cupy", "psutil")
    probe = (
        "import json, sys\n"
        "import butterfly_saxs.compute\n"
        f"loaded = [m for m in {heavy!r} if m in sys.modules]\n"
        "print(json.dumps(loaded))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(proc.stdout.strip()) == []


def test_discrete_nvidia_strictly_outranks_amd_gfx1036_igpu_and_supports_rtx_5060_ti() -> None:
    # Simulate Ryzen 9950X3D gfx1036 iGPU with 36 GB shared RAM + RTX 5060 Ti (sm_120) 16 GB.
    is_d_igpu, is_i_igpu, is_nv_igpu = classify_gpu_device(
        "gfx1036",
        vendor="Advanced Micro Devices, Inc.",
        platform_name="AMD Accelerated Parallel Processing",
        compute_units=1,
    )
    assert (is_d_igpu, is_i_igpu, is_nv_igpu) == (False, True, False)

    is_d_5060, is_i_5060, is_nv_5060 = classify_gpu_device(
        "NVIDIA GeForce RTX 5060 Ti",
        vendor="NVIDIA Corporation",
        platform_name="NVIDIA CUDA",
        compute_units=36,
    )
    assert (is_d_5060, is_i_5060, is_nv_5060) == (True, False, True)

    igpu = GPUDeviceInfo(
        backend="opencl",
        name="gfx1036",
        vendor="Advanced Micro Devices, Inc.",
        platform_name="AMD Accelerated Parallel Processing",
        platform_index=0,
        device_index=0,
        compute_units=1,
        memory_mb=36899,
        fp64=True,
        is_discrete=is_d_igpu,
        is_integrated=is_i_igpu,
        is_nvidia=is_nv_igpu,
    )
    intel_igpu = GPUDeviceInfo(
        backend="opencl",
        name="Intel(R) UHD Graphics 770",
        vendor="Intel(R) Corporation",
        platform_name="Intel(R) OpenCL Graphics",
        platform_index=1,
        device_index=0,
        compute_units=24,
        memory_mb=16384,
        fp64=False,
        is_discrete=False,
        is_integrated=True,
        is_nvidia=False,
    )
    rtx_5060_ti = GPUDeviceInfo(
        backend="opencl",
        name="NVIDIA GeForce RTX 5060 Ti",
        vendor="NVIDIA Corporation",
        platform_name="NVIDIA CUDA",
        platform_index=2,
        device_index=0,
        compute_units=36,
        memory_mb=16384,
        fp64=True,
        is_discrete=is_d_5060,
        is_integrated=is_i_5060,
        is_nvidia=is_nv_5060,
        compute_capability=(12, 0),
    )

    # Even when gfx1036 appears first and claims 36 GB shared memory, RTX 5060 Ti wins.
    ranked = rank_gpu_devices([igpu, intel_igpu, rtx_5060_ti])
    assert ranked[0].name == "NVIDIA GeForce RTX 5060 Ti"
    assert select_gpu_device([igpu, intel_igpu, rtx_5060_ti], "auto") == rtx_5060_ti
    assert select_gpu_device([igpu, rtx_5060_ti], "5060") == rtx_5060_ti
    assert select_gpu_device([igpu, rtx_5060_ti], "2:0") == rtx_5060_ti
    assert select_gpu_device([igpu, rtx_5060_ti], "NVIDIA CUDA:0") == rtx_5060_ti
    assert select_gpu_device([igpu, rtx_5060_ti], "1:0") is None
    assert select_gpu_device([igpu, rtx_5060_ti], "0:0") == igpu

    # Malformed colon selectors MUST return None rather than substring-matching ":"
    colon_named = GPUDeviceInfo(
        backend="opencl",
        name="PCI:0 Test Device",
        vendor="Test",
        platform_name="OpenCL:0",
        platform_index=0,
        device_index=0,
        compute_units=16,
        memory_mb=4096,
        fp64=True,
        is_discrete=True,
    )
    for bad_sel in (":", "0:", ":0", "0:bad", "a:b:0"):
        assert select_gpu_device([colon_named, rtx_5060_ti], bad_sel) is None

    # On an iGPU-only system, auto NEVER picks 1-CU gfx1036 (returns None -> CPU fallback),
    # while an explicit selector can still target it if requested.
    assert select_gpu_device([igpu, intel_igpu], "auto") is None
    assert select_gpu_device([igpu, intel_igpu], "0:0") == igpu
    assert select_gpu_device([igpu, intel_igpu], "gfx1036") == igpu

    # Positional integer "1" on 1-discrete + 1-igpu host (both device_index=0) must NOT
    # fall back positionally or substring-match "1" inside "gfx1036".
    ocl_rtx = GPUDeviceInfo(
        backend="opencl",
        name="NVIDIA GeForce RTX 5060 Ti",
        vendor="NVIDIA Corporation",
        platform_name="NVIDIA CUDA",
        platform_index=0,
        device_index=0,
        compute_units=36,
        memory_mb=16384,
        fp64=True,
        is_discrete=True,
        is_integrated=False,
        is_nvidia=True,
    )
    ocl_igpu = GPUDeviceInfo(
        backend="opencl",
        name="gfx1036",
        vendor="Advanced Micro Devices, Inc.",
        platform_name="AMD Accelerated Parallel Processing",
        platform_index=1,
        device_index=0,
        compute_units=1,
        memory_mb=36899,
        fp64=True,
        is_discrete=False,
        is_integrated=True,
        is_nvidia=False,
    )
    assert select_gpu_device([ocl_rtx, ocl_igpu], "1", allow_integrated_auto=False) is None
    assert select_gpu_device([ocl_rtx, ocl_igpu], "1", allow_integrated_auto=True) is None
    assert select_gpu_device([ocl_rtx, ocl_igpu], "0", allow_integrated_auto=False) == ocl_rtx
    assert select_gpu_device([ocl_rtx, ocl_igpu], "1:0", allow_integrated_auto=False) == ocl_igpu
    assert select_gpu_device([ocl_rtx, ocl_igpu], "1036", allow_integrated_auto=False) == ocl_igpu


def test_blackwell_sm120_arch_mismatch_falls_back_gracefully_to_opencl_and_cpu() -> None:
    rtx_5060_ocl = GPUDeviceInfo(
        backend="opencl",
        name="NVIDIA GeForce RTX 5060 Ti",
        vendor="NVIDIA Corporation",
        platform_name="NVIDIA CUDA",
        platform_index=0,
        device_index=0,
        compute_units=36,
        memory_mb=16384,
        fp64=True,
        is_discrete=True,
        is_integrated=False,
        is_nvidia=True,
        driver_version="582.78",
    )
    # Simulate PyTorch CUDA installed without sm_120 kernels (smoke-test failed),
    # while PyOpenCL driver JIT is healthy -> auto/gpu must cleanly select OpenCL.
    caps_ocl_only = ComputeCapabilities(
        physical_cores=16,
        logical_cores=32,
        cpu_model="Ryzen 9 9950X3D",
        recommended_workers=16,
        cupy_available=False,
        cupy_usable=False,
        cupy_version=None,
        cupy_error="ModuleNotFoundError",
        cupy_devices=(),
        torch_available=True,
        torch_cuda_available=True,
        torch_cuda_usable=False,
        torch_version="2.6.0+cu124",
        torch_cuda_version="12.4",
        torch_arch_list=("sm_80", "sm_86", "sm_89"),
        torch_error="no kernel image is available for execution on the device (sm_120)",
        torch_devices=(),
        pyopencl_available=True,
        pyopencl_version="2026.1.1",
        pyopencl_error=None,
        opencl_devices=(rtx_5060_ocl,),
        selected_opencl_device=rtx_5060_ocl,
        rejected_igpu_devices=(),
        pyfai_available=True,
        pyfai_version="2025.12.1",
        pyfai_opencl_available=True,
        preferred_backend="opencl",
        blackwell_sm120_ready=True,
        blackwell_readiness_notes=("PyOpenCL NVIDIA driver JIT active",),
    )

    pol_auto = resolve_compute_policy("auto", capabilities=caps_ocl_only)
    assert pol_auto.effective_backend == "opencl"
    assert pol_auto.selected_device == rtx_5060_ocl

    # Requesting cuda explicitly when CuPy/PyTorch fail smoke-test falls back cleanly to CPU.
    pol_cuda = resolve_compute_policy("cuda", capabilities=caps_ocl_only)
    assert pol_cuda.effective_backend == "cpu"
    assert pol_cuda.fallback_reason is not None

    # No GPU at all -> graceful CPU fallback without raising.
    caps_cpu_only = ComputeCapabilities(
        physical_cores=8,
        logical_cores=16,
        cpu_model="CPU",
        recommended_workers=8,
        cupy_available=False,
        cupy_usable=False,
        cupy_version=None,
        cupy_error=None,
        cupy_devices=(),
        torch_available=False,
        torch_cuda_available=False,
        torch_cuda_usable=False,
        torch_version=None,
        torch_cuda_version=None,
        torch_arch_list=(),
        torch_error=None,
        torch_devices=(),
        pyopencl_available=False,
        pyopencl_version=None,
        pyopencl_error="unavailable",
        opencl_devices=(),
        selected_opencl_device=None,
        rejected_igpu_devices=(),
        pyfai_available=False,
        pyfai_version=None,
        pyfai_opencl_available=False,
        preferred_backend="cpu",
        blackwell_sm120_ready=False,
        blackwell_readiness_notes=(),
    )
    for req in ("auto", "gpu", "cuda", "opencl", "cpu"):
        pol = resolve_compute_policy(req, capabilities=caps_cpu_only)
        assert pol.effective_backend == "cpu"
        assert pol.uses_gpu is False


def test_env_contract_and_pixel_threshold_fallback() -> None:
    image, qx, qy, valid = _make_synthetic_2d_frame((64, 64))
    # Below default 131072 pixel threshold, auto stays on CPU cleanly.
    res_small = gpu_bin_sector_profile(
        image, qx, qy, q_min=0.1, q_max=0.9, n_q=32, valid_mask=valid
    )
    assert res_small["backend_used"] == "cpu"

    # Non-existent GPU device selector falls back gracefully to CPU without raising.
    res_fallback = gpu_bin_sector_profile(
        image,
        qx,
        qy,
        q_min=0.1,
        q_max=0.9,
        n_q=32,
        valid_mask=valid,
        backend="opencl",
        device="nonexistent-gpu-xyz",
        force_gpu=True,
    )
    assert res_fallback["backend_used"] == "cpu"
    np.testing.assert_allclose(res_fallback["intensity"], res_small["intensity"], equal_nan=True)

    # Env var contract via resolve_compute_policy
    pol_env = resolve_compute_policy(
        env={
            compute.ENV_COMPUTE_BACKEND: "cpu",
            compute.ENV_GPU_DEVICE: "auto",
            compute.ENV_WORKERS: "4",
        }
    )
    assert pol_env.effective_backend == "cpu"
    assert pol_env.workers == 4


# ---------------------------------------------------------------------------
# 2. Live NVIDIA GPU vs CPU Parity Tests
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not _has_live_discrete_gpu(), reason="No live discrete GPU available")
def test_live_host_probe_selects_discrete_nvidia_over_igpu() -> None:
    caps = detect_compute_capabilities(force_refresh=True)
    assert caps.preferred_backend in {"cupy", "torch_cuda", "opencl"}
    if caps.selected_opencl_device is not None:
        assert caps.selected_opencl_device.is_discrete is True
        assert caps.selected_opencl_device.is_integrated is False
        assert "gfx1036" not in caps.selected_opencl_device.name.lower()
    if any("gfx1036" in d.name.lower() for d in caps.opencl_devices):
        assert caps.selected_opencl_device is not None
        assert caps.selected_opencl_device.is_nvidia is True


@pytest.mark.skipif(not _has_live_discrete_gpu(), reason="No live discrete GPU available")
def test_live_gpu_vs_cpu_parity_density2d_azimuthal_polar_multisector_harmonics() -> None:
    image, qx, qy, valid = _make_synthetic_2d_frame((256, 256), seed=7)
    q_arr = np.hypot(qx, qy)
    ang_arr = np.arctan2(qy, qx)

    # 1. density2d sector binning (direct kernel + high-level measure_density2d_profile)
    sec_cpu = gpu_bin_sector_profile(
        image, qx, qy, q_min=0.0, q_max=0.9, azimuth_center_deg=25.0,
        azimuth_half_width_deg=20.0, n_q=80, valid_mask=valid, backend="cpu",
    )
    sec_gpu = gpu_bin_sector_profile(
        image, qx, qy, q_min=0.0, q_max=0.9, azimuth_center_deg=25.0,
        azimuth_half_width_deg=20.0, n_q=80, valid_mask=valid,
        backend="gpu", force_gpu=True, geometry_fingerprint="test-256",
    )
    assert sec_gpu["backend_used"] in {"opencl", "cupy", "torch_cuda"}
    assert sec_gpu["flags"] == sec_cpu["flags"]
    np.testing.assert_array_equal(sec_gpu["geometry_counts"], sec_cpu["geometry_counts"])
    np.testing.assert_array_equal(sec_gpu["counts"], sec_cpu["counts"])
    np.testing.assert_allclose(sec_gpu["intensity"], sec_cpu["intensity"], rtol=1e-10, atol=1e-10, equal_nan=True)

    with use_compute_policy(backend="cpu"):
        d2d_cpu = density2d.measure_density2d_profile(
            image, qx=qx, qy=qy, q_window=(0.0, 0.9), azimuth_center_deg=25.0,
            azimuth_half_width_deg=20.0, n_q=80, valid_mask=valid, q_unit="nm^-1",
        )
    old_min = os.environ.get(compute.ENV_GPU_MIN_PIXELS)
    try:
        os.environ[compute.ENV_GPU_MIN_PIXELS] = "1"
        with use_compute_policy(backend="gpu"):
            d2d_gpu = density2d.measure_density2d_profile(
                image, qx=qx, qy=qy, q_window=(0.0, 0.9), azimuth_center_deg=25.0,
                azimuth_half_width_deg=20.0, n_q=80, valid_mask=valid, q_unit="nm^-1",
            )
    finally:
        if old_min is None:
            os.environ.pop(compute.ENV_GPU_MIN_PIXELS, None)
        else:
            os.environ[compute.ENV_GPU_MIN_PIXELS] = old_min
    assert d2d_gpu.flags == d2d_cpu.flags
    np.testing.assert_array_equal(d2d_gpu.counts, d2d_cpu.counts)
    np.testing.assert_allclose(d2d_gpu.intensity, d2d_cpu.intensity, rtol=1e-10, atol=1e-10, equal_nan=True)

    # 2. Azimuthal binning + measure_azimuthal_profile + physics harmonics
    az_cpu = gpu_bin_azimuthal_profile(
        image, qx, qy, q_min=0.3, q_max=0.8, n_bins=180, valid_mask=valid,
        angle_range="minus_pi_pi", backend="cpu",
    )
    az_gpu = gpu_bin_azimuthal_profile(
        image, qx, qy, q_min=0.3, q_max=0.8, n_bins=180, valid_mask=valid,
        angle_range="minus_pi_pi", backend="gpu", force_gpu=True,
    )
    assert az_gpu["backend_used"] in {"opencl", "cupy", "torch_cuda"}
    np.testing.assert_array_equal(az_gpu["candidate_counts"], az_cpu["candidate_counts"])
    np.testing.assert_array_equal(az_gpu["counts"], az_cpu["counts"])
    np.testing.assert_allclose(az_gpu["intensity"], az_cpu["intensity"], rtol=1e-10, atol=1e-10, equal_nan=True)

    with use_compute_policy(backend="cpu"):
        azp_cpu = azimuthal_analysis.measure_azimuthal_profile(
            image, qx=qx, qy=qy, q_window=(0.3, 0.8), valid_mask=valid, n_bins=180, q_unit="nm^-1",
        )
        harm_cpu = compute_azimuthal_harmonics_and_order(
            image, qx, qy, valid_mask=valid, q_window=(0.3, 0.8), n_bins=72, q_unit="nm^-1",
        )
    try:
        os.environ[compute.ENV_GPU_MIN_PIXELS] = "1"
        with use_compute_policy(backend="gpu"):
            azp_gpu = azimuthal_analysis.measure_azimuthal_profile(
                image, qx=qx, qy=qy, q_window=(0.3, 0.8), valid_mask=valid, n_bins=180, q_unit="nm^-1",
            )
            harm_gpu = compute_azimuthal_harmonics_and_order(
                image, qx, qy, valid_mask=valid, q_window=(0.3, 0.8), n_bins=72, q_unit="nm^-1",
            )
    finally:
        if old_min is None:
            os.environ.pop(compute.ENV_GPU_MIN_PIXELS, None)
        else:
            os.environ[compute.ENV_GPU_MIN_PIXELS] = old_min
    assert azp_gpu.flags == azp_cpu.flags
    np.testing.assert_allclose(azp_gpu.intensity, azp_cpu.intensity, rtol=1e-10, atol=1e-10, equal_nan=True)
    assert harm_gpu["A2"] == pytest.approx(harm_cpu["A2"], rel=1e-10)
    assert harm_gpu["A4"] == pytest.approx(harm_cpu["A4"], rel=1e-10)
    assert harm_gpu["quadrant_means"] == pytest.approx(harm_cpu["quadrant_means"], rel=1e-10)

    # 3. 2D polar binning + annular_trace
    pol_cpu = gpu_polar_bin_2d(
        image, q_arr, ang_arr, valid, q_min=0.2, q_max=0.9, n_q=32, n_angle=72, backend="cpu",
    )
    pol_gpu = gpu_polar_bin_2d(
        image, q_arr, ang_arr, valid, q_min=0.2, q_max=0.9, n_q=32, n_angle=72,
        backend="gpu", force_gpu=True,
    )
    assert pol_gpu["backend_used"] in {"opencl", "cupy", "torch_cuda"}
    np.testing.assert_array_equal(pol_gpu["candidate_counts"], pol_cpu["candidate_counts"])
    np.testing.assert_array_equal(pol_gpu["counts"], pol_cpu["counts"])
    np.testing.assert_allclose(pol_gpu["profile"], pol_cpu["profile"], rtol=1e-10, atol=1e-10, equal_nan=True)

    qmap = {"qx": qx, "qy": qy, "q": q_arr, "chi": ang_arr, "q_unit": "nm^-1"}
    with use_compute_policy(backend="cpu"):
        tr_cpu = trace_butterfly_annuli(image, qmap, (0.25, 0.85), mask=~valid, options={"annular_radial_bins": 20})
    try:
        os.environ[compute.ENV_GPU_MIN_PIXELS] = "1"
        with use_compute_policy(backend="gpu"):
            tr_gpu = trace_butterfly_annuli(image, qmap, (0.25, 0.85), mask=~valid, options={"annular_radial_bins": 20})
    finally:
        if old_min is None:
            os.environ.pop(compute.ENV_GPU_MIN_PIXELS, None)
        else:
            os.environ[compute.ENV_GPU_MIN_PIXELS] = old_min
    assert len(tr_gpu["points"]) == len(tr_cpu["points"])
    for p_g, p_c in zip(tr_gpu["points"], tr_cpu["points"], strict=True):
        assert p_g["qx"] == pytest.approx(p_c["qx"], rel=1e-10, abs=1e-10)
        assert p_g["qy"] == pytest.approx(p_c["qy"], rel=1e-10, abs=1e-10)

    # 4. Multi-sector 72-sector radial binning + bit-for-bit GPU determinism + measure_sector_peaks
    in_win = (q_arr >= 0.2) & (q_arr <= 0.9)
    qv = q_arr[in_win]
    av_deg = np.mod(np.degrees(ang_arr[in_win]), 360.0)
    iv = image[in_win]
    fv = valid[in_win] & np.isfinite(iv)
    q_edges = np.linspace(0.2, 0.9, 65, dtype=np.float64)
    centres = np.arange(0.0, 360.0, 10.0, dtype=np.float64)

    ms_cpu = gpu_bin_multi_sector_profiles(
        qv, av_deg, iv, fv, q_edges=q_edges, sector_centers_deg=centres, sector_width_deg=10.0, backend="cpu",
    )
    ms_gpu1 = gpu_bin_multi_sector_profiles(
        qv, av_deg, iv, fv, q_edges=q_edges, sector_centers_deg=centres, sector_width_deg=10.0,
        backend="gpu", force_gpu=True,
    )
    ms_gpu2 = gpu_bin_multi_sector_profiles(
        qv, av_deg, iv, fv, q_edges=q_edges, sector_centers_deg=centres, sector_width_deg=10.0,
        backend="gpu", force_gpu=True,
    )
    assert ms_gpu1["backend_used"] in {"opencl", "cupy", "torch_cuda"}
    np.testing.assert_array_equal(ms_gpu1["raw_sums"], ms_gpu2["raw_sums"])
    np.testing.assert_array_equal(ms_gpu1["geometry_counts"], ms_cpu["geometry_counts"])
    np.testing.assert_array_equal(ms_gpu1["raw_counts"], ms_cpu["raw_counts"])
    np.testing.assert_allclose(ms_gpu1["raw_sums"], ms_cpu["raw_sums"], rtol=1e-10, atol=1e-10)

    with use_compute_policy(backend="cpu"):
        sp_cpu = sector_peaks.measure_sector_peaks(image, qmap, (0.2, 0.9), mask=~valid, options={"sector_step_deg": 15.0})
    try:
        os.environ[compute.ENV_GPU_MIN_PIXELS] = "1"
        with use_compute_policy(backend="gpu"):
            sp_gpu = sector_peaks.measure_sector_peaks(image, qmap, (0.2, 0.9), mask=~valid, options={"sector_step_deg": 15.0})
    finally:
        if old_min is None:
            os.environ.pop(compute.ENV_GPU_MIN_PIXELS, None)
        else:
            os.environ[compute.ENV_GPU_MIN_PIXELS] = old_min
    assert len(sp_gpu["sectors"]) == len(sp_cpu["sectors"])
    for s_g, s_c in zip(sp_gpu["sectors"], sp_cpu["sectors"], strict=True):
        np.testing.assert_allclose(s_g["raw_mean"], s_c["raw_mean"], rtol=1e-10, atol=1e-10, equal_nan=True)

    # 5. Direct 2D azimuthal harmonics GPU vs CPU parity
    h_cpu = gpu_azimuthal_harmonics(image, qx, qy, q_min=0.3, q_max=0.8, valid_mask=valid, backend="cpu")
    h_gpu = gpu_azimuthal_harmonics(image, qx, qy, q_min=0.3, q_max=0.8, valid_mask=valid, backend="gpu", force_gpu=True)
    assert h_gpu["backend_used"] in {"opencl", "cupy", "torch_cuda"}
    assert h_gpu["n_pixels"] == h_cpu["n_pixels"]
    for key in ("a0", "A2", "A4", "A6", "phi2_deg"):
        assert h_gpu[key] == pytest.approx(h_cpu[key], rel=1e-10, abs=1e-10)


@pytest.mark.skipif(not _has_live_discrete_gpu(), reason="No live discrete GPU available")
def test_live_pyfai_opencl_vs_cython_cpu_parity() -> None:
    pyFAI = pytest.importorskip("pyFAI")
    del pyFAI
    from pyFAI.integrator.azimuthal import AzimuthalIntegrator

    method, info = resolve_pyfai_method(dim=1)
    assert info["impl"] == "opencl"
    assert isinstance(info["target"], list) and len(info["target"]) == 2
    assert "gfx1036" not in info["device_name"].lower()

    ai = AzimuthalIntegrator(
        dist=1.0, poni1=0.044, poni2=0.044, pixel1=172e-6, pixel2=172e-6, wavelength=1.0e-10
    )
    img = np.random.default_rng(11).random((512, 512), dtype=np.float32) + 5.0
    r1_cpu = pyfai_integrate1d(ai, img, 128, backend="cpu")
    r1_gpu = pyfai_integrate1d(ai, img, 128, backend="opencl")
    np.testing.assert_allclose(r1_gpu.intensity, r1_cpu.intensity, rtol=1e-4, atol=1e-4)

    r2_cpu = pyfai_integrate2d(ai, img, 128, 72, backend="cpu")
    r2_gpu = pyfai_integrate2d(ai, img, 128, 72, backend="opencl")
    np.testing.assert_allclose(r2_gpu.intensity, r2_cpu.intensity, rtol=1e-4, atol=1e-4)


# ---------------------------------------------------------------------------
# 3. Multi-Core Workers="auto", BLAS Guards, Warm-Start Prefetch & CLI
# ---------------------------------------------------------------------------

def test_resolve_workers_contract_and_env_override() -> None:
    assert resolve_workers(1) == 1
    assert resolve_workers(3) == 3
    auto_w = resolve_workers("auto")
    assert auto_w >= 1
    assert resolve_workers(0, allow_zero_auto=True) == auto_w
    assert resolve_workers("auto", n_tasks=2) == min(auto_w, 2)
    assert resolve_workers("auto", env={compute.ENV_WORKERS: "3"}) == 3
    assert resolve_workers(1, env={compute.ENV_WORKERS: "8"}) == 1
    with pytest.raises(ValueError):
        resolve_workers(-1)
    with pytest.raises(ValueError):
        resolve_workers("not_a_number")


def test_batch_workers_auto_blas_guard_and_warm_start_prefetch_determinism(tmp_path: Path) -> None:
    refs = []
    for idx in range(5):
        arr = np.full((8, 8), float(idx + 1 if idx != 3 else 1), dtype=np.float32)
        p = tmp_path / f"f_{idx:02d}.npy"
        np.save(p, arr)
        refs.append(FrameRef(p, frame_id=f"f_{idx:02d}"))

    # 1. independent mode with max_workers="auto": spawns worker pool with BLAS thread guard=1
    run_auto = run_batch(
        refs,
        _spawn_safe_blas_probe_analyzer,
        mode="independent",
        max_workers="auto",
        deduplicate_identical_frames=True,
    )
    assert [item.frame.id for item in run_auto.frame_results] == [f"f_{i:02d}" for i in range(5)]
    assert [item.parameters["mean"] for item in run_auto.frame_results] == [1.0, 2.0, 3.0, 1.0, 5.0]
    assert run_auto[3].is_duplicate_frame is True
    assert run_auto[3].duplicate_of_frame_id == "f_00"
    if resolve_workers("auto") > 1:
        assert run_auto[0].parameters["omp_threads"] == "1"
        assert run_auto[0].parameters["mkl_threads"] == "1"
        assert run_auto[0].parameters["openblas_threads"] == "1"
        assert run_auto[0].parameters["numexpr_threads"] == "1"

    # 2. warm_start mode with max_workers="auto": sequential seed propagation + I/O prefetch + dedup
    seen_seeds: list[Any] = []

    def warm_analyzer(frame: FrameRef, initial: Any = None) -> dict[str, Any]:
        seen_seeds.append(initial)
        arr = np.load(frame.path, allow_pickle=False)
        return {
            "status": "ok",
            "parameters": {"step": frame.id, "mean": float(np.mean(arr))},
            "metadata": {"frame_id": frame.id, "path": str(frame.path)},
        }

    run_warm = run_batch(
        refs,
        warm_analyzer,
        mode="warm_start",
        max_workers="auto",
        deduplicate_identical_frames=True,
    )
    assert [item.frame.id for item in run_warm.frame_results] == [f"f_{i:02d}" for i in range(5)]
    assert run_warm[3].is_duplicate_frame is True
    # f_03 is deduplicated from f_00, so f_04 receives f_03's seed (which came from f_00)
    assert seen_seeds[0] is None
    assert seen_seeds[1]["step"] == "f_00"
    assert seen_seeds[2]["step"] == "f_01"
    assert len(seen_seeds) == 4  # f_03 skipped via dedup


def test_campaign_workers_auto_roundtrip_and_cli_flags(tmp_path: Path) -> None:
    cfg_path = tmp_path / "auto_campaign.toml"
    init_campaign_config(
        [{"name": "s1", "input_dir": "in/s1"}],
        cfg_path,
        max_workers="auto",
    )
    loaded = load_campaign_config(cfg_path)
    assert loaded["max_workers"] == "auto"

    parser = build_parser()
    batch_parsed = parser.parse_args(["batch", "frame.npy"])
    assert batch_parsed.workers == "auto"
    batch_alias = parser.parse_args(["batch", "frame.npy", "--max-workers", "4", "--compute", "cpu", "--gpu-device", "0:0"])
    assert batch_alias.workers == 4
    assert batch_alias.compute == "cpu"
    assert batch_alias.gpu_device == "0:0"

    camp_parsed = parser.parse_args(["campaign", "camp.toml"])
    assert camp_parsed.workers == "auto"
    an_parsed = parser.parse_args(["analyze", "frame.npy", "--compute", "opencl", "--gpu-device", "auto"])
    assert an_parsed.compute == "opencl"
    assert an_parsed.gpu_device == "auto"


def test_campaign_run_with_max_workers_auto(tmp_path: Path) -> None:
    from butterfly_saxs.pipeline import synthetic_butterfly

    for sample_name in ("alpha", "beta"):
        sdir = tmp_path / "inputs" / sample_name
        sdir.mkdir(parents=True)
        arr, qmap = synthetic_butterfly((32, 32), return_qmap=True, seed=3)
        np.savez_compressed(
            sdir / f"{sample_name}_00.npz",
            data=arr,
            qx=qmap["qx"],
            qy=qmap["qy"],
            q=qmap["q"],
            q_unit=np.asarray("pixel-q"),
        )
    cfg = tmp_path / "camp.toml"
    init_campaign_config(
        [
            {"name": "alpha", "input_dir": "inputs/alpha"},
            {"name": "beta", "input_dir": "inputs/beta"},
        ],
        cfg,
        preset="curvature",
        max_workers="auto",
    )
    summary = run_campaign(cfg, tmp_path / "out", max_workers="auto")
    assert [s["name"] for s in summary["samples"]] == ["alpha", "beta"]
    assert summary["max_workers"] >= 1
    assert summary["n_failed"] == 0


# ---------------------------------------------------------------------------
# 4. bsaxs-doctor GPU Checks & Live Benchmark
# ---------------------------------------------------------------------------

def test_doctor_compute_checks_and_benchmark_json_contract(capsys: pytest.CaptureFixture[str]) -> None:
    code = doctor.main(["--json", "--benchmark", "--benchmark-shape", "256x256"])
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    json.dumps(payload, allow_nan=False)
    assert payload["ready"] is True
    assert "compute" in payload
    assert "capabilities" in payload["compute"]
    assert "policy" in payload["compute"]
    assert payload["compute"]["capabilities"]["cpu"]["physical_cores"] >= 1
    assert "benchmark" in payload
    benchmarks = payload["benchmark"]["benchmarks"]
    assert "density2d_sector_binning" in benchmarks
    assert "polar_2d_annular_binning" in benchmarks
    assert "multi_sector_72x120_binning" in benchmarks
    for metrics in benchmarks.values():
        assert metrics["cpu_ms"] > 0.0
        assert metrics["gpu_ms"] > 0.0
        assert metrics["speedup"] > 0.0
        assert metrics["max_abs_diff"] is not None
        assert metrics["max_abs_diff"] < 1e-3

    # Also verify `bsaxs doctor --benchmark` CLI route & --repeats 5 support
    assert (
        cli_main(
            ["doctor", "--benchmark", "--benchmark-shape", "128x128", "--compute", "cpu"]
        )
        == 0
    )
    text_out = capsys.readouterr().out
    assert "Live 2D SAXS Benchmark" in text_out
    assert "CPU Cores" in text_out

    assert (
        cli_main(
            [
                "doctor",
                "--json",
                "--benchmark",
                "--benchmark-shape",
                "128x128",
                "--repeats",
                "5",
                "--compute",
                "cpu",
            ]
        )
        == 0
    )
    rep_payload = json.loads(capsys.readouterr().out)
    assert rep_payload["benchmark"]["repeats"] == 5


# ---------------------------------------------------------------------------
# 5. Honest Actual-Execution GPU Telemetry & Hardening Regressions
# ---------------------------------------------------------------------------

def test_small_image_below_min_pixels_honestly_reports_cpu_telemetry(tmp_path: Path) -> None:
    """Small images (< min_pixels) MUST report actual_backend='cpu', gpu_device=None,
    gpu_ops_executed=0, and fallback_reason='below_pixel_threshold' (never claiming GPU)."""

    from butterfly_saxs import pipeline

    image, qx, qy, valid = _make_synthetic_2d_frame((64, 64), seed=41)
    assert image.size < compute.DEFAULT_GPU_MIN_PIXELS

    # Use a synthetic OpenCL-capable capability snapshot so this test validates the
    # threshold invariant deterministically on both GPU and CPU-only hosts.
    fake_gpu = GPUDeviceInfo(
        backend="opencl",
        name="NVIDIA GeForce Test GPU",
        vendor="NVIDIA Corporation",
        platform_name="NVIDIA CUDA",
        platform_index=0,
        device_index=0,
        compute_units=16,
        memory_mb=8192,
        fp64=True,
        is_discrete=True,
        is_integrated=False,
        is_nvidia=True,
    )
    fake_caps = ComputeCapabilities(
        physical_cores=8,
        logical_cores=16,
        cpu_model="CPU",
        recommended_workers=8,
        cupy_available=False,
        cupy_usable=False,
        cupy_version=None,
        cupy_error=None,
        cupy_devices=(),
        torch_available=False,
        torch_cuda_available=False,
        torch_cuda_usable=False,
        torch_version=None,
        torch_cuda_version=None,
        torch_arch_list=(),
        torch_error=None,
        torch_devices=(),
        pyopencl_available=True,
        pyopencl_version="2026.1.1",
        pyopencl_error=None,
        opencl_devices=(fake_gpu,),
        selected_opencl_device=fake_gpu,
        rejected_igpu_devices=(),
        pyfai_available=True,
        pyfai_version="2025.12.1",
        pyfai_opencl_available=True,
        preferred_backend="opencl",
        blackwell_sm120_ready=True,
        blackwell_readiness_notes=(),
    )

    orig_detect = compute.detect_compute_capabilities
    compute.detect_compute_capabilities = lambda *, force_refresh=False: fake_caps  # type: ignore[assignment]
    try:
        with use_compute_policy(backend="auto"):
            with track_compute_execution() as tr:
                sec = gpu_bin_sector_profile(image, qx, qy, q_min=0.1, q_max=0.9, n_q=32, valid_mask=valid)
                az = gpu_bin_azimuthal_profile(image, qx, qy, q_min=0.2, q_max=0.8, n_bins=72, valid_mask=valid)
                pol = gpu_polar_bin_2d(
                    image, np.hypot(qx, qy), np.arctan2(qy, qx), valid, q_min=0.2, q_max=0.8, n_q=8, n_angle=36
                )
                harm = gpu_azimuthal_harmonics(image, qx, qy, q_min=0.2, q_max=0.8, valid_mask=valid)

            for out in (sec, az, pol, harm):
                assert out["backend_used"] == "cpu"
                assert out["device_name"] is None
                assert out["fallback_reason"] == "below_pixel_threshold"

            summary = tr.summary()
            assert summary["actual_backend"] == "cpu"
            assert summary["gpu_device"] is None
            assert summary["gpu_ops_executed"] == 0
            assert summary["cpu_ops_executed"] == 4
            assert "below_pixel_threshold" in summary["fallback_reasons"]

            # High-level density2d & azimuthal_analysis entrypoints
            d_prof = density2d.measure_density2d_profile(
                image, qx=qx, qy=qy, q_window=(0.1, 0.9), n_q=32, valid_mask=valid, q_unit="nm^-1"
            )
            assert d_prof.compute_runtime is not None
            assert d_prof.compute_runtime["actual_backend"] == "cpu"
            assert d_prof.compute_runtime["gpu_device"] is None
            assert d_prof.compute_runtime["gpu_ops_executed"] == 0
            assert d_prof.compute_runtime["cpu_ops_executed"] == 1
            assert "below_pixel_threshold" in d_prof.compute_runtime["fallback_reasons"]

            az_prof = azimuthal_analysis.measure_azimuthal_profile(
                image, qx=qx, qy=qy, q_window=(0.2, 0.8), valid_mask=valid, n_bins=72, q_unit="nm^-1"
            )
            assert az_prof.compute_runtime is not None
            assert az_prof.compute_runtime["actual_backend"] == "cpu"
            assert az_prof.compute_runtime["gpu_device"] is None
            assert az_prof.compute_runtime["gpu_ops_executed"] == 0
            assert az_prof.compute_runtime["cpu_ops_executed"] == 1
            assert "below_pixel_threshold" in az_prof.compute_runtime["fallback_reasons"]

            # Full analyze_frame + run_batch on small synthetic frame
            arr, qmap = pipeline.synthetic_butterfly((48, 48), return_qmap=True, seed=5)
            npz_path = tmp_path / "small_00.npz"
            np.savez(
                npz_path,
                data=arr,
                qx=qmap["qx"],
                qy=qmap["qy"],
                q=qmap["q"],
                q_unit=np.asarray("nm^-1"),
            )
            res = pipeline.analyze_frame(npz_path, include_physics=True)
            assert res.compute_runtime is not None
            assert res.compute_runtime["actual_backend"] == "cpu"
            assert res.compute_runtime["gpu_device"] is None
            assert res.compute_runtime["gpu_ops_executed"] == 0
            assert res.compute_runtime["cpu_ops_executed"] >= 1
            assert "below_pixel_threshold" in res.compute_runtime["fallback_reasons"]

            batch_run = pipeline.batch_analyze([npz_path], bounded=True, max_workers=1, include_physics=True)
            assert batch_run.compute_runtime is not None
            assert batch_run.compute_runtime["actual_backend"] == "cpu"
            assert batch_run.compute_runtime["gpu_device"] is None
            assert batch_run.compute_runtime["gpu_ops_executed"] == 0
            assert batch_run.compute_runtime["cpu_ops_executed"] >= 1
            assert "below_pixel_threshold" in batch_run.compute_runtime["fallback_reasons"]
            assert batch_run.compute_runtime["workers_used"] == 1
    finally:
        compute.detect_compute_capabilities = orig_detect  # type: ignore[assignment]


def test_simulated_opencl_runtime_error_honestly_reports_cpu_and_fallback_reason(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """If OpenCL fails at runtime inside a kernel, execution MUST fall back cleanly to CPU
    and honestly report actual_backend='cpu', gpu_device=None, and 'opencl_runtime_error'."""

    image, qx, qy, valid = _make_synthetic_2d_frame((96, 96), seed=19)
    q_arr = np.hypot(qx, qy)
    ang_arr = np.arctan2(qy, qx)

    fake_gpu = GPUDeviceInfo(
        backend="opencl",
        name="NVIDIA GeForce Simulated OpenCL GPU",
        vendor="NVIDIA Corporation",
        platform_name="NVIDIA CUDA",
        platform_index=0,
        device_index=0,
        compute_units=16,
        memory_mb=8192,
        fp64=True,
        is_discrete=True,
        is_integrated=False,
        is_nvidia=True,
    )
    fake_caps = ComputeCapabilities(
        physical_cores=8,
        logical_cores=16,
        cpu_model="CPU",
        recommended_workers=8,
        cupy_available=False,
        cupy_usable=False,
        cupy_version=None,
        cupy_error=None,
        cupy_devices=(),
        torch_available=False,
        torch_cuda_available=False,
        torch_cuda_usable=False,
        torch_version=None,
        torch_cuda_version=None,
        torch_arch_list=(),
        torch_error=None,
        torch_devices=(),
        pyopencl_available=True,
        pyopencl_version="2026.1.1",
        pyopencl_error=None,
        opencl_devices=(fake_gpu,),
        selected_opencl_device=fake_gpu,
        rejected_igpu_devices=(),
        pyfai_available=True,
        pyfai_version="2025.12.1",
        pyfai_opencl_available=True,
        preferred_backend="opencl",
        blackwell_sm120_ready=True,
        blackwell_readiness_notes=(),
    )

    # Compute CPU ground truth first
    with use_compute_policy(backend="cpu"):
        ref_sec = gpu_bin_sector_profile(image, qx, qy, q_min=0.1, q_max=0.9, n_q=40, valid_mask=valid)
        ref_az = gpu_bin_azimuthal_profile(image, qx, qy, q_min=0.2, q_max=0.8, n_bins=72, valid_mask=valid)

    def _boom(_device_info: GPUDeviceInfo) -> Any:
        raise RuntimeError("simulated CL_OUT_OF_RESOURCES runtime error")

    monkeypatch.setattr(compute, "detect_compute_capabilities", lambda *, force_refresh=False: fake_caps)
    monkeypatch.setattr(compute, "_get_opencl_runtime", _boom)
    monkeypatch.setenv(compute.ENV_GPU_MIN_PIXELS, "1")

    with use_compute_policy(backend="opencl"):
        with track_compute_execution() as tr:
            sec = gpu_bin_sector_profile(
                image, qx, qy, q_min=0.1, q_max=0.9, n_q=40, valid_mask=valid, force_gpu=True
            )
            az = gpu_bin_azimuthal_profile(
                image, qx, qy, q_min=0.2, q_max=0.8, n_bins=72, valid_mask=valid, force_gpu=True
            )
            pol = gpu_polar_bin_2d(
                image, q_arr, ang_arr, valid, q_min=0.2, q_max=0.8, n_q=10, n_angle=36, force_gpu=True
            )
            in_win = (q_arr >= 0.2) & (q_arr <= 0.8)
            ms = gpu_bin_multi_sector_profiles(
                q_arr[in_win],
                np.mod(np.degrees(ang_arr[in_win]), 360.0),
                image[in_win],
                valid[in_win] & np.isfinite(image[in_win]),
                q_edges=np.linspace(0.2, 0.8, 25),
                sector_centers_deg=np.arange(0.0, 360.0, 30.0),
                sector_width_deg=15.0,
                force_gpu=True,
            )
            harm = gpu_azimuthal_harmonics(
                image, qx, qy, q_min=0.2, q_max=0.8, valid_mask=valid, force_gpu=True
            )

        for out in (sec, az, pol, ms, harm):
            assert out["backend_used"] == "cpu"
            assert out["device_name"] is None
            assert out["fallback_reason"] == "opencl_runtime_error"

        np.testing.assert_allclose(sec["intensity"], ref_sec["intensity"], rtol=1e-12, atol=1e-12, equal_nan=True)
        np.testing.assert_allclose(az["intensity"], ref_az["intensity"], rtol=1e-12, atol=1e-12, equal_nan=True)

        summary = tr.summary()
        assert summary["requested_backend"] == "opencl"
        assert summary["actual_backend"] == "cpu"
        assert summary["gpu_device"] is None
        assert summary["gpu_ops_executed"] == 0
        assert summary["cpu_ops_executed"] == 5
        assert summary["fallback_reasons"] == ["opencl_runtime_error"]

        # High-level density2d & azimuthal_analysis also report honest CPU fallback
        d_prof = density2d.measure_density2d_profile(
            image, qx=qx, qy=qy, q_window=(0.1, 0.9), n_q=40, valid_mask=valid, q_unit="nm^-1"
        )
        assert d_prof.compute_runtime is not None
        assert d_prof.compute_runtime["actual_backend"] == "cpu"
        assert d_prof.compute_runtime["gpu_device"] is None
        assert d_prof.compute_runtime["gpu_ops_executed"] == 0
        assert "opencl_runtime_error" in d_prof.compute_runtime["fallback_reasons"]

        az_prof = azimuthal_analysis.measure_azimuthal_profile(
            image, qx=qx, qy=qy, q_window=(0.2, 0.8), valid_mask=valid, n_bins=72, q_unit="nm^-1"
        )
        assert az_prof.compute_runtime is not None
        assert az_prof.compute_runtime["actual_backend"] == "cpu"
        assert az_prof.compute_runtime["gpu_device"] is None
        assert az_prof.compute_runtime["gpu_ops_executed"] == 0
        assert "opencl_runtime_error" in az_prof.compute_runtime["fallback_reasons"]


@pytest.mark.skipif(not _has_live_discrete_gpu(), reason="No live discrete GPU available")
def test_live_large_image_gpu_telemetry_end_to_end_pipeline_and_batch(tmp_path: Path) -> None:
    """Real large-image (>= min_pixels) paths report actual_backend='opencl' + gpu_ops_executed > 0,
    aggregate telemetry across batch worker processes, and preserve export provenance."""

    from butterfly_saxs import export, pipeline

    # 512x512 = 262,144 pixels >= DEFAULT_GPU_MIN_PIXELS (131,072) without overriding threshold
    image, qx, qy, valid = _make_synthetic_2d_frame((512, 512), seed=31)
    assert image.size >= compute.DEFAULT_GPU_MIN_PIXELS

    with use_compute_policy(backend="auto"):
        d_prof = density2d.measure_density2d_profile(
            image, qx=qx, qy=qy, q_window=(0.1, 0.9), n_q=80, valid_mask=valid, q_unit="nm^-1"
        )
        assert d_prof.compute_runtime is not None
        assert d_prof.compute_runtime["actual_backend"] in {"opencl", "cupy", "torch_cuda"}
        assert d_prof.compute_runtime["gpu_ops_executed"] == 1
        assert d_prof.compute_runtime["cpu_ops_executed"] == 0
        assert d_prof.compute_runtime["gpu_device"] is not None
        assert d_prof.compute_runtime["fallback_reasons"] == []

        az_prof = azimuthal_analysis.measure_azimuthal_profile(
            image, qx=qx, qy=qy, q_window=(0.25, 0.8), valid_mask=valid, n_bins=180, q_unit="nm^-1"
        )
        assert az_prof.compute_runtime is not None
        assert az_prof.compute_runtime["actual_backend"] in {"opencl", "cupy", "torch_cuda"}
        assert az_prof.compute_runtime["gpu_ops_executed"] == 1
        assert az_prof.compute_runtime["gpu_device"] is not None

        # Multi-frame parallel batch with real large frames aggregates worker-process GPU ops
        frame_paths = []
        for idx in range(2):
            arr, qmap = pipeline.synthetic_butterfly((400, 400), return_qmap=True, seed=100 + idx)
            p = tmp_path / f"large_{idx:02d}.npz"
            np.savez(
                p,
                data=arr,
                qx=qmap["qx"],
                qy=qmap["qy"],
                q=qmap["q"],
                q_unit=np.asarray("nm^-1"),
            )
            frame_paths.append(p)

        cfg = {"analysis": {"q_window": [0.15, 0.85], "ridge_method": "azimuthal_peak"}}
        with track_compute_execution() as outer_tr:
            batch_run = pipeline.batch_analyze(
                frame_paths,
                config=cfg,
                max_workers="auto",
                bounded=True,
                include_physics=True,
            )
        assert batch_run.compute_runtime is not None
        assert batch_run.compute_runtime["actual_backend"] in {"opencl", "cupy", "torch_cuda"}
        assert batch_run.compute_runtime["gpu_ops_executed"] >= 2
        assert batch_run.compute_runtime["gpu_device"] is not None
        assert batch_run.compute_runtime["workers_used"] == (2 if resolve_workers("auto") > 1 else 1)
        assert outer_tr.summary()["gpu_ops_executed"] == batch_run.compute_runtime["gpu_ops_executed"]

        # Export provenance includes honest compute_runtime without breaking schema
        exported = export.export_batch(batch_run, tmp_path / "exported")
        prov = json.loads(exported["provenance"].read_text(encoding="utf-8"))
        assert prov["compute_runtime"] == batch_run.compute_runtime

    # Same large image under explicit CPU backend reports cpu honestly
    with use_compute_policy(backend="cpu"):
        d_cpu = density2d.measure_density2d_profile(
            image, qx=qx, qy=qy, q_window=(0.1, 0.9), n_q=80, valid_mask=valid, q_unit="nm^-1"
        )
        assert d_cpu.compute_runtime is not None
        assert d_cpu.compute_runtime["actual_backend"] == "cpu"
        assert d_cpu.compute_runtime["gpu_device"] is None
        assert d_cpu.compute_runtime["gpu_ops_executed"] == 0
        assert d_cpu.compute_runtime["cpu_ops_executed"] == 1
        assert "cpu_requested" in d_cpu.compute_runtime["fallback_reasons"]


def test_dynamic_ram_vram_worker_sizing_and_tracker_merge_invariants() -> None:
    topo = detect_cpu_topology()
    assert topo["physical_cores"] >= 1
    assert topo["total_ram_mb"] >= 0
    assert topo["available_ram_mb"] >= 0

    # Dynamic VRAM-derived worker cap (2048 MB * 0.8 // 512 = 3 workers; never hardcoded SKU)
    assert resolve_workers("auto", gpu_memory_mb=2048, per_worker_vram_mb=512) <= 3
    assert resolve_workers("auto", gpu_memory_mb=512, per_worker_vram_mb=512) == 1
    # Explicit integer or SAXS_WORKERS env override still takes precedence over VRAM heuristic
    assert resolve_workers(4, gpu_memory_mb=512) == 4
    assert resolve_workers("auto", env={compute.ENV_WORKERS: "5"}, gpu_memory_mb=512) == 5

    # ComputeExecutionTracker strict invariant: 0 GPU ops -> actual_backend='cpu', gpu_device=None
    t = ComputeExecutionTracker(requested_backend="auto")
    t.record("op1", actual_backend="cpu", device_name="SHOULD_BE_IGNORED", fallback_reason="below_pixel_threshold")
    s = t.summary()
    assert s["actual_backend"] == "cpu"
    assert s["gpu_device"] is None
    assert s["gpu_ops_executed"] == 0
    assert s["cpu_ops_executed"] == 1
    assert s["fallback_reasons"] == ["below_pixel_threshold"]

    # Merging a GPU worker summary promotes actual_backend & gpu_device honestly
    t.merge(
        {
            "actual_backend": "opencl",
            "gpu_device": "Test Discrete GPU",
            "gpu_ops_executed": 2,
            "cpu_ops_executed": 0,
            "fallback_reasons": [],
        }
    )
    s2 = t.summary(workers_used=2)
    assert s2["actual_backend"] == "opencl"
    assert s2["gpu_device"] == "Test Discrete GPU"
    assert s2["gpu_ops_executed"] == 2
    assert s2["cpu_ops_executed"] == 1
    assert s2["workers_used"] == 2


def test_gui_measurement_entrypoints_flow_through_auto_compute_headless() -> None:
    """UI measurement worker callables flow naturally through default auto compute without requiring Qt."""

    from butterfly_saxs.ui import azimuthal_page, density2d_page

    image, qx, qy, valid = _make_synthetic_2d_frame((64, 64), seed=77)
    with use_compute_policy(backend="auto"), track_compute_execution() as tr:
        d_res = density2d_page._analyze_frame(
            {
                "data": image,
                "qx": qx,
                "qy": qy,
                "valid_mask": valid,
                "q_window": (0.1, 0.9),
                "azimuth_center_deg": 0.0,
                "azimuth_half_width_deg": 18.0,
                "n_q": 32,
                "q_unit": "nm^-1",
                "source": "gui-test",
                "models": ("power_law",),
            }
        )
        az_prof, _az_fit = azimuthal_page._analyze_frame(
            {
                "profile": {"q_window": (0.2, 0.8), "n_bins": 72, "statistic": "mean"},
                "fit": {"model": "gaussian", "max_peaks": 2},
            },
            {
                "data": image,
                "qx": qx,
                "qy": qy,
                "valid_mask": valid,
                "q_unit": "nm^-1",
                "source": "gui-test",
            },
        )

    assert d_res.profile.compute_runtime is not None
    assert az_prof.compute_runtime is not None
    assert tr.summary()["cpu_ops_executed"] == 2
    assert tr.summary()["actual_backend"] == "cpu"
    assert tr.summary()["gpu_device"] is None
    assert "below_pixel_threshold" in tr.summary()["fallback_reasons"]


def test_pci_vendor_id_unified_memory_and_vram_batch_sizing() -> None:
    is_disc_nv, is_igpu_nv, is_nv = compute.classify_gpu_device(
        "Device 120",
        vendor="PCI",
        platform_name="OpenCL",
        compute_units=36,
        vendor_id=0x10DE,
        host_unified_memory=False,
    )
    assert (is_disc_nv, is_igpu_nv, is_nv) == (True, False, True)

    is_disc_apu, is_igpu_apu, is_nv_apu = compute.classify_gpu_device(
        "Unknown APU",
        vendor="AMD",
        platform_name="OpenCL",
        compute_units=12,
        vendor_id=0x1002,
        host_unified_memory=True,
    )
    assert (is_disc_apu, is_igpu_apu, is_nv_apu) == (False, True, False)

    bsz = compute.compute_vram_batch_size(512 * 512, bytes_per_element=32)
    assert bsz >= 1


@pytest.mark.skipif(not _has_live_discrete_gpu(), reason="No live discrete GPU available")
def test_live_gpu_ridge_smooth_ellipse_profile_batch_pyfai_and_doctor(
    capsys: pytest.CaptureFixture[str],
) -> None:
    from butterfly_saxs.butterfly_ridge import trace_butterfly_ridges
    from pyFAI.integrator.azimuthal import AzimuthalIntegrator

    image, qx, qy, valid = _make_synthetic_2d_frame((384, 384), seed=55)
    q_arr = np.hypot(qx, qy)

    # 1. Masked Gaussian smooth parity (CuPy / OpenCL vs SciPy CPU)
    gs_cpu = compute.gpu_masked_gaussian_smooth_2d(image, valid, sigma=2.2, backend="cpu")
    gs_gpu = compute.gpu_masked_gaussian_smooth_2d(
        image, valid, sigma=2.2, backend="gpu", force_gpu=True
    )
    assert gs_gpu["backend_used"] in {"cupy", "opencl"}
    assert "NVIDIA" in str(gs_gpu["device_name"])
    np.testing.assert_allclose(gs_gpu["support"], gs_cpu["support"], rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(gs_gpu["numerator"], gs_cpu["numerator"], rtol=1e-11, atol=1e-11)

    gs_ocl = compute.gpu_masked_gaussian_smooth_2d(
        image, valid, sigma=2.2, backend="opencl", force_gpu=True
    )
    assert gs_ocl["backend_used"] == "opencl"
    np.testing.assert_allclose(gs_ocl["numerator"], gs_cpu["numerator"], rtol=1e-11, atol=1e-11)

    # 2. Butterfly curvature ridge tracing default GPU vs CPU parity
    qmap = {"qx": qx, "qy": qy, "q": q_arr, "q_unit": "nm^-1"}
    with use_compute_policy(backend="cpu"):
        ridges_cpu = trace_butterfly_ridges(image, qmap, (0.2, 0.85), mask=~valid)
    old_min = os.environ.get(compute.ENV_GPU_MIN_PIXELS)
    try:
        os.environ[compute.ENV_GPU_MIN_PIXELS] = "1"
        with use_compute_policy(backend="auto"), track_compute_execution() as r_tr:
            ridges_gpu = trace_butterfly_ridges(image, qmap, (0.2, 0.85), mask=~valid)
    finally:
        if old_min is None:
            os.environ.pop(compute.ENV_GPU_MIN_PIXELS, None)
        else:
            os.environ[compute.ENV_GPU_MIN_PIXELS] = old_min
    assert r_tr.summary()["gpu_ops_executed"] >= 1
    assert len(ridges_gpu["points"]) == len(ridges_cpu["points"])
    for pg, pc in zip(ridges_gpu["points"], ridges_cpu["points"], strict=True):
        assert pg["qx"] == pytest.approx(pc["qx"], rel=1e-6, abs=1e-6)
        assert pg["qy"] == pytest.approx(pc["qy"], rel=1e-6, abs=1e-6)

    # 3. Ring / tilted ellipse azimuthal profile parity
    el_cpu = compute.gpu_sample_ellipse_azimuthal_profile(
        image, qx, qy, a_semi=0.55, b_semi=0.42, theta_rad=0.4, half_band_q=0.05,
        n_bins=120, valid_mask=valid, backend="cpu",
    )
    el_gpu = compute.gpu_sample_ellipse_azimuthal_profile(
        image, qx, qy, a_semi=0.55, b_semi=0.42, theta_rad=0.4, half_band_q=0.05,
        n_bins=120, valid_mask=valid, backend="gpu", force_gpu=True,
    )
    el_ocl = compute.gpu_sample_ellipse_azimuthal_profile(
        image, qx, qy, a_semi=0.55, b_semi=0.42, theta_rad=0.4, half_band_q=0.05,
        n_bins=120, valid_mask=valid, backend="opencl", force_gpu=True,
    )
    assert el_gpu["backend_used"] in {"cupy", "opencl"}
    assert el_ocl["backend_used"] == "opencl"
    np.testing.assert_array_equal(el_gpu["counts"], el_cpu["counts"])
    np.testing.assert_array_equal(el_ocl["counts"], el_cpu["counts"])
    np.testing.assert_allclose(el_gpu["intensity"], el_cpu["intensity"], rtol=1e-11, atol=1e-11, equal_nan=True)
    np.testing.assert_allclose(el_ocl["intensity"], el_cpu["intensity"], rtol=1e-11, atol=1e-11, equal_nan=True)

    # 4. Batched pyFAI 2D OpenCL polar integration
    ai = AzimuthalIntegrator(
        dist=1.0, poni1=192 * 172e-6, poni2=192 * 172e-6,
        pixel1=172e-6, pixel2=172e-6, wavelength=1.0e-10,
    )
    frames_f32 = [image.astype(np.float32), (image * 1.1).astype(np.float32)]
    b_cpu = compute.pyfai_integrate2d_batch(ai, frames_f32, 128, 72, backend="cpu")
    b_gpu = compute.pyfai_integrate2d_batch(ai, frames_f32, 128, 72, backend="auto")
    assert len(b_gpu) == 2
    for rg, rc in zip(b_gpu, b_cpu, strict=True):
        np.testing.assert_allclose(rg.intensity, rc.intensity, rtol=1e-4, atol=1e-4)

    # 5. bsaxs doctor --json discrete GPU default status
    assert doctor.main(["--json"]) == 0
    doc_payload = json.loads(capsys.readouterr().out)
    json.dumps(doc_payload, allow_nan=False)
    assert doc_payload["compute"]["gpu_default_enabled"] is True
    assert "NVIDIA" in str(doc_payload["compute"]["active_gpu_device"])
    assert doc_payload["compute"]["active_gpu_vram_mb"] > 0


def test_gpu_adversarial_edge_cases_and_value_error_preservation() -> None:
    """Empty, 1x1, all-masked, all-NaN, non-contiguous/read-only/int frames and ValueError preservation."""

    img_empty = np.empty((0, 0), dtype=np.float64)
    mask_empty = np.empty((0, 0), dtype=bool)
    img_1x1 = np.array([[42.0]], dtype=np.float64)
    qx_1x1 = np.array([[0.4]], dtype=np.float64)
    qy_1x1 = np.array([[0.3]], dtype=np.float64)
    q_1x1 = np.hypot(qx_1x1, qy_1x1)
    ang_1x1 = np.arctan2(qy_1x1, qx_1x1)
    mask_1x1 = np.array([[True]], dtype=bool)

    # 1. Empty frames never crash OpenCL/CuPy even with force_gpu=True
    for bk in ("cpu", "gpu", "opencl"):
        sec_e = gpu_bin_sector_profile(
            img_empty, img_empty, img_empty, q_min=0.1, q_max=1.0, n_q=8,
            valid_mask=mask_empty, backend=bk, force_gpu=(bk != "cpu"),
        )
        assert sec_e["counts"].shape == (8,) and int(sec_e["counts"].sum()) == 0
        az_e = gpu_bin_azimuthal_profile(
            img_empty, img_empty, img_empty, q_min=0.1, q_max=1.0, n_bins=8,
            valid_mask=mask_empty, backend=bk, force_gpu=(bk != "cpu"),
        )
        assert az_e["counts"].shape == (8,) and int(az_e["counts"].sum()) == 0
        pol_e = gpu_polar_bin_2d(
            img_empty, img_empty, img_empty, mask_empty,
            q_min=0.1, q_max=1.0, n_q=4, n_angle=8, backend=bk, force_gpu=(bk != "cpu"),
        )
        assert pol_e["counts"].shape == (4, 8) and int(pol_e["counts"].sum()) == 0
        harm_e = gpu_azimuthal_harmonics(
            img_empty, img_empty, img_empty, q_min=0.1, q_max=1.0,
            valid_mask=mask_empty, backend=bk, force_gpu=(bk != "cpu"),
        )
        assert harm_e["n_pixels"] == 0 and harm_e["a0"] is None
        json.dumps(harm_e, allow_nan=False)
        gs_e = compute.gpu_masked_gaussian_smooth_2d(
            img_empty, mask_empty, sigma=1.5, backend=bk, force_gpu=(bk != "cpu"),
        )
        assert gs_e["support"].shape == (0, 0) and gs_e["numerator"].shape == (0, 0)
        el_e = compute.gpu_sample_ellipse_azimuthal_profile(
            img_empty, img_empty, img_empty, a_semi=0.5, half_band_q=0.1,
            n_bins=8, valid_mask=mask_empty, backend=bk, force_gpu=(bk != "cpu"),
        )
        assert el_e["counts"].shape == (8,) and int(el_e["counts"].sum()) == 0

    # 2. 1x1, all-masked, all-NaN, sigma=0, non-contiguous negative-stride read-only & uint16 frames
    pol_1_cpu = gpu_polar_bin_2d(img_1x1, q_1x1, ang_1x1, mask_1x1, q_min=0.1, q_max=1.0, n_q=4, n_angle=8, backend="cpu")
    pol_1_gpu = gpu_polar_bin_2d(img_1x1, q_1x1, ang_1x1, mask_1x1, q_min=0.1, q_max=1.0, n_q=4, n_angle=8, backend="gpu", force_gpu=True)
    np.testing.assert_array_equal(pol_1_gpu["counts"], pol_1_cpu["counts"])
    np.testing.assert_allclose(pol_1_gpu["profile"], pol_1_cpu["profile"], rtol=1e-12, atol=1e-12, equal_nan=True)

    gs_1_cpu = compute.gpu_masked_gaussian_smooth_2d(img_1x1, mask_1x1, sigma=1.2, backend="cpu")
    gs_1_gpu = compute.gpu_masked_gaussian_smooth_2d(img_1x1, mask_1x1, sigma=1.2, backend="gpu", force_gpu=True)
    np.testing.assert_allclose(gs_1_gpu["support"], gs_1_cpu["support"], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(gs_1_gpu["numerator"], gs_1_cpu["numerator"], rtol=1e-12, atol=1e-12)

    gs_zero_sig = compute.gpu_masked_gaussian_smooth_2d(img_1x1, mask_1x1, sigma=0.0, backend="opencl", force_gpu=True)
    np.testing.assert_allclose(gs_zero_sig["numerator"], img_1x1)

    img_nan = np.full((32, 32), np.nan, dtype=np.float64)
    qx_s, qy_s = np.meshgrid(np.linspace(-1.0, 1.0, 32), np.linspace(-1.0, 1.0, 32))
    all_true = np.ones((32, 32), dtype=bool)
    all_false = np.zeros((32, 32), dtype=bool)
    gs_nan = compute.gpu_masked_gaussian_smooth_2d(img_nan, all_true, sigma=1.5, backend="gpu", force_gpu=True)
    assert np.all(gs_nan["support"] == 0.0) and np.all(gs_nan["numerator"] == 0.0)
    harm_nan = gpu_azimuthal_harmonics(img_nan, qx_s, qy_s, q_min=0.1, q_max=0.9, valid_mask=all_true, backend="gpu", force_gpu=True)
    assert harm_nan["n_pixels"] == 0
    json.dumps(harm_nan, allow_nan=False)
    harm_masked = gpu_azimuthal_harmonics(
        np.ones((32, 32)), qx_s, qy_s, q_min=0.1, q_max=0.9, valid_mask=all_false, backend="gpu", force_gpu=True
    )
    assert harm_masked["n_pixels"] == 0
    json.dumps(harm_masked, allow_nan=False)

    # Non-contiguous negative-stride read-only uint16 view
    base_u16 = np.arange(32 * 32, dtype=np.uint16).reshape(32, 32)
    view_ro = base_u16[::-1, ::-1]
    view_ro.flags.writeable = False
    qx_ro = qx_s[::-1, ::-1].copy()
    qy_ro = qy_s[::-1, ::-1].copy()
    qx_ro.flags.writeable = False
    qy_ro.flags.writeable = False
    for bk in ("gpu", "opencl"):
        sec_c = gpu_bin_sector_profile(view_ro, qx_ro, qy_ro, q_min=0.1, q_max=0.9, n_q=16, backend="cpu")
        sec_g = gpu_bin_sector_profile(view_ro, qx_ro, qy_ro, q_min=0.1, q_max=0.9, n_q=16, backend=bk, force_gpu=True)
        np.testing.assert_array_equal(sec_g["counts"], sec_c["counts"])
        np.testing.assert_allclose(sec_g["intensity"], sec_c["intensity"], rtol=1e-11, atol=1e-11, equal_nan=True)
        pol_c = gpu_polar_bin_2d(view_ro, np.hypot(qx_ro, qy_ro), np.arctan2(qy_ro, qx_ro), all_true, q_min=0.1, q_max=0.9, n_q=8, n_angle=16, backend="cpu")
        pol_g = gpu_polar_bin_2d(view_ro, np.hypot(qx_ro, qy_ro), np.arctan2(qy_ro, qx_ro), all_true, q_min=0.1, q_max=0.9, n_q=8, n_angle=16, backend=bk, force_gpu=True)
        np.testing.assert_array_equal(pol_g["counts"], pol_c["counts"])
        np.testing.assert_allclose(pol_g["profile"], pol_c["profile"], rtol=1e-11, atol=1e-11, equal_nan=True)

    # 3. Domain ValueError MUST propagate (never swallowed by GPU fallback)
    with pytest.raises(ValueError):
        gpu_bin_sector_profile(img_1x1, qx_1x1, qy_1x1, q_min=float("nan"), q_max=1.0, n_q=8, backend="gpu", force_gpu=True)
    with pytest.raises(ValueError):
        gpu_bin_sector_profile(img_1x1, qx_1x1, qy_1x1, q_min=1.0, q_max=0.5, n_q=8, backend="gpu", force_gpu=True)
    with pytest.raises(ValueError):
        gpu_bin_sector_profile(img_1x1, qx_1x1, qy_1x1, q_min=0.1, q_max=1.0, n_q=0, backend="gpu", force_gpu=True)
    with pytest.raises(ValueError):
        gpu_bin_azimuthal_profile(img_1x1, qx_1x1, qy_1x1, q_min=0.1, q_max=1.0, n_bins=8, angle_range="bad", backend="gpu", force_gpu=True)
    with pytest.raises(ValueError):
        gpu_polar_bin_2d(np.ones(4), np.ones(3), np.ones(4), np.ones(4, dtype=bool), q_min=0.1, q_max=1.0, n_q=4, n_angle=4, backend="gpu", force_gpu=True)
    with pytest.raises(ValueError):
        gpu_bin_multi_sector_profiles(
            np.ones(4), np.ones(3), np.ones(4), np.ones(4, dtype=bool),
            q_edges=np.linspace(0.1, 1.0, 5), sector_centers_deg=np.array([0.0]), sector_width_deg=10.0, backend="gpu", force_gpu=True,
        )
    with pytest.raises(ValueError):
        gpu_azimuthal_harmonics(img_1x1, qx_1x1, qy_1x1, q_min=float("nan"), q_max=1.0, backend="gpu", force_gpu=True)
    with pytest.raises(ValueError):
        compute.gpu_masked_gaussian_smooth_2d(np.ones(4), np.ones(4, dtype=bool), sigma=1.0, backend="gpu", force_gpu=True)
    with pytest.raises(ValueError):
        compute.gpu_masked_gaussian_smooth_2d(img_1x1, mask_1x1, sigma=-0.5, backend="gpu", force_gpu=True)
    with pytest.raises(ValueError):
        compute.gpu_masked_gaussian_smooth_2d(img_1x1, mask_1x1, sigma=float("nan"), backend="gpu", force_gpu=True)
    with pytest.raises(ValueError):
        compute.gpu_sample_ellipse_azimuthal_profile(
            img_1x1, qx_1x1, qy_1x1, a_semi=float("nan"), half_band_q=0.1, n_bins=8, backend="gpu", force_gpu=True
        )
    with pytest.raises(ValueError):
        compute.gpu_sample_ellipse_azimuthal_profile(
            img_1x1, qx_1x1, qy_1x1, a_semi=0.5, theta_rad=float("nan"), half_band_q=0.1, n_bins=8, backend="gpu", force_gpu=True
        )

    # 4. pyFAI validation & MemoryError non-duplication / non-infinite-loop check
    class _FakeAI:
        def __init__(self, fail_cpu_oom: bool = False) -> None:
            self.fail_cpu_oom = fail_cpu_oom
            self.calls = 0

        def integrate1d(self, data: Any, npt: int, **kwargs: Any) -> Any:
            return (data.shape, npt)

        def integrate2d(self, data: Any, npt_rad: int, npt_azim: int, **kwargs: Any) -> Any:
            self.calls += 1
            method = kwargs.get("method")
            if self.fail_cpu_oom:
                raise MemoryError("simulated host OOM")
            if isinstance(method, tuple) and len(method) >= 3 and method[2] == "opencl":
                raise MemoryError("simulated gpu OOM")
            return {"sum": float(np.sum(data)), "npt": (npt_rad, npt_azim)}

    fake_ai = _FakeAI()
    with pytest.raises(ValueError):
        compute.pyfai_integrate1d(fake_ai, img_empty, 16, backend="cpu")
    with pytest.raises(ValueError):
        compute.pyfai_integrate1d(fake_ai, img_1x1, 0, backend="cpu")
    with pytest.raises(ValueError):
        compute.pyfai_integrate2d(fake_ai, img_empty, 16, 16, backend="cpu")
    with pytest.raises(ValueError):
        compute.pyfai_integrate2d(fake_ai, img_1x1, 0, 16, backend="cpu")

    batch_out = compute.pyfai_integrate2d_batch(
        fake_ai, [np.ones((4, 4)), np.full((4, 4), 2.0)], 8, 8, backend="auto"
    )
    assert [item["sum"] for item in batch_out] == [16.0, 32.0]

    oom_ai = _FakeAI(fail_cpu_oom=True)
    with pytest.raises(MemoryError):
        compute.pyfai_integrate2d_batch(oom_ai, [np.ones((4, 4))], 8, 8, backend="cpu")


@pytest.mark.skipif(not _has_live_discrete_gpu(), reason="No live discrete GPU available")
def test_multithreaded_opencl_cupy_and_pyfai_concurrency() -> None:
    """Concurrent ThreadPoolExecutor stress test across OpenCL, CuPy, and shared pyFAI integrators."""

    from concurrent.futures import ThreadPoolExecutor
    from pyFAI.integrator.azimuthal import AzimuthalIntegrator

    image, qx, qy, valid = _make_synthetic_2d_frame((192, 192), seed=88)
    q_arr = np.hypot(qx, qy)
    ang_arr = np.arctan2(qy, qx)
    in_win = (q_arr >= 0.15) & (q_arr <= 0.85)
    qv = q_arr[in_win]
    av_deg = np.mod(np.degrees(ang_arr[in_win]), 360.0)
    iv = image[in_win]
    fv = valid[in_win]
    q_edges = np.linspace(0.15, 0.85, 33, dtype=np.float64)
    centres = np.arange(0.0, 360.0, 30.0, dtype=np.float64)

    ref_sec = gpu_bin_sector_profile(image, qx, qy, q_min=0.15, q_max=0.85, n_q=32, valid_mask=valid, backend="cpu")
    ref_az = gpu_bin_azimuthal_profile(image, qx, qy, q_min=0.15, q_max=0.85, n_bins=36, valid_mask=valid, backend="cpu")
    ref_pol = gpu_polar_bin_2d(image, q_arr, ang_arr, valid, q_min=0.15, q_max=0.85, n_q=16, n_angle=36, backend="cpu")
    ref_ms = gpu_bin_multi_sector_profiles(qv, av_deg, iv, fv, q_edges=q_edges, sector_centers_deg=centres, sector_width_deg=15.0, backend="cpu")
    ref_h = gpu_azimuthal_harmonics(image, qx, qy, q_min=0.2, q_max=0.8, valid_mask=valid, backend="cpu")
    ref_gs = compute.gpu_masked_gaussian_smooth_2d(image, valid, sigma=1.8, backend="cpu")
    ref_el = compute.gpu_sample_ellipse_azimuthal_profile(
        image, qx, qy, a_semi=0.5, b_semi=0.4, theta_rad=0.3, half_band_q=0.05, n_bins=36, valid_mask=valid, backend="cpu"
    )

    ai = AzimuthalIntegrator(
        dist=1.0, poni1=96 * 172e-6, poni2=96 * 172e-6,
        pixel1=172e-6, pixel2=172e-6, wavelength=1.0e-10,
    )
    img_f32 = image.astype(np.float32)
    ref_p1 = compute.pyfai_integrate1d(ai, img_f32, 64, backend="cpu")
    ref_p2 = compute.pyfai_integrate2d(ai, img_f32, 64, 36, backend="cpu")

    def _worker(tid: int) -> None:
        bk = "opencl" if tid % 2 == 0 else "gpu"
        sec = gpu_bin_sector_profile(image, qx, qy, q_min=0.15, q_max=0.85, n_q=32, valid_mask=valid, backend=bk, force_gpu=True)
        np.testing.assert_allclose(sec["intensity"], ref_sec["intensity"], rtol=1e-11, atol=1e-11, equal_nan=True)

        az = gpu_bin_azimuthal_profile(image, qx, qy, q_min=0.15, q_max=0.85, n_bins=36, valid_mask=valid, backend=bk, force_gpu=True)
        np.testing.assert_allclose(az["intensity"], ref_az["intensity"], rtol=1e-11, atol=1e-11, equal_nan=True)

        pol = gpu_polar_bin_2d(image, q_arr, ang_arr, valid, q_min=0.15, q_max=0.85, n_q=16, n_angle=36, backend=bk, force_gpu=True)
        np.testing.assert_allclose(pol["profile"], ref_pol["profile"], rtol=1e-11, atol=1e-11, equal_nan=True)

        ms = gpu_bin_multi_sector_profiles(qv, av_deg, iv, fv, q_edges=q_edges, sector_centers_deg=centres, sector_width_deg=15.0, backend=bk, force_gpu=True)
        np.testing.assert_array_equal(ms["raw_counts"], ref_ms["raw_counts"])
        np.testing.assert_allclose(ms["raw_sums"], ref_ms["raw_sums"], rtol=1e-10, atol=1e-10)

        h = gpu_azimuthal_harmonics(image, qx, qy, q_min=0.2, q_max=0.8, valid_mask=valid, backend=bk, force_gpu=True)
        assert h["n_pixels"] == ref_h["n_pixels"]
        assert h["a0"] == pytest.approx(ref_h["a0"], rel=1e-11, abs=1e-11)

        gs = compute.gpu_masked_gaussian_smooth_2d(image, valid, sigma=1.8, backend=bk, force_gpu=True)
        np.testing.assert_allclose(gs["numerator"], ref_gs["numerator"], rtol=1e-11, atol=1e-11)

        el = compute.gpu_sample_ellipse_azimuthal_profile(
            image, qx, qy, a_semi=0.5, b_semi=0.4, theta_rad=0.3, half_band_q=0.05, n_bins=36, valid_mask=valid, backend=bk, force_gpu=True
        )
        np.testing.assert_allclose(el["intensity"], ref_el["intensity"], rtol=1e-11, atol=1e-11, equal_nan=True)

        p1 = compute.pyfai_integrate1d(ai, img_f32, 64, backend="auto")
        np.testing.assert_allclose(p1.intensity, ref_p1.intensity, rtol=1e-4, atol=1e-4)
        p2 = compute.pyfai_integrate2d(ai, img_f32, 64, 36, backend="auto")
        np.testing.assert_allclose(p2.intensity, ref_p2.intensity, rtol=1e-4, atol=1e-4)

    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(_worker, range(12)))


def test_zero_dll_cpu_isolation_and_saxs_workers_zero_alignment() -> None:
    """SAXS_COMPUTE_BACKEND=cpu must never import cupy/torch/pyopencl via compute or pyfai dispatch."""

    env = dict(os.environ)
    env[compute.ENV_COMPUTE_BACKEND] = "cpu"
    env[compute.ENV_WORKERS] = "0"
    probe_code = (
        "import json, sys, numpy as np\n"
        "from butterfly_saxs import compute\n"
        "pol = compute.resolve_compute_policy()\n"
        "w_env = compute.resolve_workers('auto')\n"
        "w_zero = compute.resolve_workers(0, allow_zero_auto=True)\n"
        "arr = np.ones((64, 64), dtype=np.float32)\n"
        "qx, qy = np.meshgrid(np.linspace(-1.0, 1.0, 64), np.linspace(-1.0, 1.0, 64))\n"
        "compute.gpu_bin_sector_profile(arr, qx, qy, q_min=0.1, q_max=0.9, n_q=8, force_gpu=True)\n"
        "compute.gpu_polar_bin_2d(arr, np.hypot(qx, qy), np.arctan2(qy, qx), np.ones_like(arr, dtype=bool), q_min=0.1, q_max=0.9, n_q=8, n_angle=16, force_gpu=True)\n"
        "method, info = compute.resolve_pyfai_method(dim=2)\n"
        "loaded_compute = [m for m in ('cupy', 'torch', 'pyopencl') if m in sys.modules]\n"
        "print(json.dumps({'backend': pol.effective_backend, 'impl': info['impl'], 'w_env': w_env, 'w_zero': w_zero, 'loaded': loaded_compute}))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe_code],
        capture_output=True,
        text=True,
        check=True,
        env=env,
    )
    data = json.loads(proc.stdout.strip())
    assert data["backend"] == "cpu"
    assert data["impl"] == "cython"
    assert data["w_env"] >= 1
    assert data["w_env"] == data["w_zero"]
    assert data["loaded"] == []

    env_silx = dict(env)
    env_silx["SILX_OPENCL"] = "0"
    probe_pyfai = (
        "import json, sys, numpy as np\n"
        "from pyFAI.integrator.azimuthal import AzimuthalIntegrator\n"
        "from butterfly_saxs import compute\n"
        "arr = np.ones((64, 64), dtype=np.float32)\n"
        "ai = AzimuthalIntegrator(dist=1.0, poni1=0.01, poni2=0.01, pixel1=172e-6, pixel2=172e-6, wavelength=1e-10)\n"
        "compute.pyfai_integrate2d(ai, arr, 16, 12)\n"
        "loaded = [m for m in ('cupy', 'torch', 'pyopencl') if m in sys.modules]\n"
        "print(json.dumps({'loaded': loaded}))\n"
    )
    proc_pf = subprocess.run(
        [sys.executable, "-c", probe_pyfai],
        capture_output=True,
        text=True,
        check=True,
        env=env_silx,
    )
    assert json.loads(proc_pf.stdout.strip())["loaded"] == []

    with pytest.raises(ValueError):
        compute.resolve_workers(0, allow_zero_auto=False)
    with pytest.raises(ValueError):
        compute.normalize_compute_backend("invalid_backend_xyz")


@pytest.mark.skipif(not _has_live_discrete_gpu(), reason="No live discrete GPU available")
def test_live_cupy_bincount_float64_high_occupancy_parity() -> None:
    """Verify CuPy cp.bincount(..., weights=...) float64 parity vs OpenCL and CPU under high occupancy."""

    caps = detect_compute_capabilities(force_refresh=True)
    if not (caps.cupy_usable and caps.selected_opencl_device is not None):
        pytest.skip("Both CuPy and OpenCL discrete GPU required for cross-backend parity")

    rng = np.random.default_rng(123)
    h, w = 1024, 1024
    yy, xx = np.mgrid[-h // 2 : h - h // 2, -w // 2 : w - w // 2].astype(np.float64)
    qx = xx * 0.003
    qy = yy * 0.003
    q_arr = np.hypot(qx, qy)
    ang_arr = np.arctan2(qy, qx)
    img = (
        100.0
        + 1e5 * np.exp(-0.5 * ((q_arr - 0.8) / 0.12) ** 2) * (1.0 + 0.4 * np.cos(2.0 * ang_arr))
        + rng.normal(0.0, 2.0, size=(h, w))
    )
    valid = np.ones((h, w), dtype=bool)
    valid[h // 2 - 16 : h // 2 + 16, w // 2 - 16 : w // 2 + 16] = False

    cases = [
        (
            "intensity",
            lambda bk: gpu_bin_sector_profile(
                img, qx, qy, q_min=0.1, q_max=1.5, n_q=16, valid_mask=valid, backend=bk, force_gpu=True
            ),
        ),
        (
            "intensity",
            lambda bk: gpu_bin_azimuthal_profile(
                img, qx, qy, q_min=0.1, q_max=1.5, n_bins=36, valid_mask=valid, backend=bk, force_gpu=True
            ),
        ),
        (
            "profile",
            lambda bk: gpu_polar_bin_2d(
                img, q_arr, ang_arr, valid, q_min=0.1, q_max=1.5, n_q=10, n_angle=18, backend=bk, force_gpu=True
            ),
        ),
        (
            "intensity",
            lambda bk: compute.gpu_sample_ellipse_azimuthal_profile(
                img, qx, qy, a_semi=0.85, b_semi=0.65, theta_rad=0.35, half_band_q=0.15, n_bins=36,
                valid_mask=valid, backend=bk, force_gpu=True,
            ),
        ),
    ]
    for field, runner in cases:
        r_cpu = runner("cpu")
        r_cu = runner("cuda")
        r_ocl = runner("opencl")
        assert r_cu["backend_used"] == "cupy"
        assert r_ocl["backend_used"] == "opencl"
        np.testing.assert_array_equal(r_cu["counts"], r_cpu["counts"])
        np.testing.assert_array_equal(r_ocl["counts"], r_cpu["counts"])
        np.testing.assert_allclose(r_cu[field], r_cpu[field], rtol=1e-12, atol=1e-10, equal_nan=True)
        np.testing.assert_allclose(r_cu["sums"], r_cpu["sums"], rtol=1e-12, atol=1e-8)
        np.testing.assert_allclose(r_cu[field], r_ocl[field], rtol=1e-12, atol=1e-10, equal_nan=True)


def test_explicit_gpu_request_propagates_non_oom_errors_while_preserving_oom_and_auto_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Explicit CUDA/OpenCL backends or explicit non-'auto' devices must surface non-OOM
    runtime errors loudly instead of silently falling back to CPU, while best-effort
    'auto'/'gpu' (device='auto') and OOM/CL_OUT_OF_RESOURCES still degrade cleanly."""

    import sys
    import types
    import scipy.ndimage  # noqa: F401 - pre-import before sys.modules patching

    image, qx, qy, valid = _make_synthetic_2d_frame((64, 64), seed=71)
    q_arr = np.hypot(qx, qy)
    ang_arr = np.arctan2(qy, qx)
    in_win = (q_arr >= 0.2) & (q_arr <= 0.8)
    qv = q_arr[in_win]
    av = np.mod(np.degrees(ang_arr[in_win]), 360.0)
    iv = image[in_win]
    fv = valid[in_win] & np.isfinite(iv)
    q_edges = np.linspace(0.2, 0.8, 17, dtype=np.float64)
    centres = np.arange(0.0, 360.0, 45.0, dtype=np.float64)

    cupy_gpu = GPUDeviceInfo(
        backend="cupy",
        name="NVIDIA GeForce Test CuPy GPU",
        vendor="NVIDIA Corporation",
        platform_name="CUDA",
        platform_index=0,
        device_index=0,
        compute_units=36,
        memory_mb=16384,
        fp64=True,
        is_discrete=True,
        is_integrated=False,
        is_nvidia=True,
        compute_capability=(12, 0),
    )
    ocl_gpu = GPUDeviceInfo(
        backend="opencl",
        name="NVIDIA GeForce Test OpenCL GPU",
        vendor="NVIDIA Corporation",
        platform_name="NVIDIA CUDA",
        platform_index=0,
        device_index=0,
        compute_units=36,
        memory_mb=16384,
        fp64=True,
        is_discrete=True,
        is_integrated=False,
        is_nvidia=True,
    )
    fake_caps = ComputeCapabilities(
        physical_cores=8,
        logical_cores=16,
        cpu_model="CPU",
        recommended_workers=8,
        cupy_available=True,
        cupy_usable=True,
        cupy_version="14.2.0",
        cupy_error=None,
        cupy_devices=(cupy_gpu,),
        torch_available=False,
        torch_cuda_available=False,
        torch_cuda_usable=False,
        torch_version=None,
        torch_cuda_version=None,
        torch_arch_list=(),
        torch_error=None,
        torch_devices=(),
        pyopencl_available=True,
        pyopencl_version="2026.1.5",
        pyopencl_error=None,
        opencl_devices=(ocl_gpu,),
        selected_opencl_device=ocl_gpu,
        rejected_igpu_devices=(),
        pyfai_available=True,
        pyfai_version="2026.5.0",
        pyfai_opencl_available=True,
        preferred_backend="cupy",
        blackwell_sm120_ready=True,
        blackwell_readiness_notes=(),
    )

    err_holder: dict[str, BaseException] = {"exc": RuntimeError("non-OOM default")}

    class _DevCtx:
        def __init__(self, _idx: int) -> None:
            pass

        def __enter__(self) -> None:
            return None

        def __exit__(self, *_args: Any) -> None:
            return None

    fake_cupy = types.ModuleType("cupy")
    fake_cupy.cuda = types.SimpleNamespace(  # type: ignore[attr-defined]
        Device=_DevCtx,
        runtime=types.SimpleNamespace(memGetInfo=lambda: (8 * 1024**3, 16 * 1024**3)),
    )

    def _cp_asarray(*_args: Any, **_kwargs: Any) -> Any:
        raise err_holder["exc"]

    fake_cupy.asarray = _cp_asarray  # type: ignore[attr-defined]
    fake_cupyx = types.ModuleType("cupyx")
    fake_cupyx_scipy = types.ModuleType("cupyx.scipy")
    fake_cupyx_ndimage = types.ModuleType("cupyx.scipy.ndimage")
    fake_cupyx_ndimage.gaussian_filter = _cp_asarray  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "cupy", fake_cupy)
    monkeypatch.setitem(sys.modules, "cupyx", fake_cupyx)
    monkeypatch.setitem(sys.modules, "cupyx.scipy", fake_cupyx_scipy)
    monkeypatch.setitem(sys.modules, "cupyx.scipy.ndimage", fake_cupyx_ndimage)
    monkeypatch.setattr(compute, "detect_compute_capabilities", lambda *, force_refresh=False: fake_caps)

    def _ocl_boom(_dev: GPUDeviceInfo) -> Any:
        raise err_holder["exc"]

    monkeypatch.setattr(compute, "_get_opencl_runtime", _ocl_boom)
    monkeypatch.setenv(compute.ENV_GPU_MIN_PIXELS, "1")

    class _MockPyFAI:
        def integrate1d(self, data: Any, npt: int, **kwargs: Any) -> Any:
            method = kwargs.get("method")
            if isinstance(method, tuple) and len(method) >= 3 and method[2] == "opencl":
                raise err_holder["exc"]
            return {"kind": "1d", "shape": data.shape, "npt": npt}

        def integrate2d(self, data: Any, npt_rad: int, npt_azim: int, **kwargs: Any) -> Any:
            method = kwargs.get("method")
            if isinstance(method, tuple) and len(method) >= 3 and method[2] == "opencl":
                raise err_holder["exc"]
            return {"kind": "2d", "shape": data.shape, "npt": (npt_rad, npt_azim)}

    fake_ai = _MockPyFAI()

    def _all_invocations() -> list[tuple[str, Any]]:
        return [
            (
                "sector",
                lambda: gpu_bin_sector_profile(
                    image, qx, qy, q_min=0.2, q_max=0.8, n_q=16, valid_mask=valid, force_gpu=True
                ),
            ),
            (
                "azimuthal",
                lambda: gpu_bin_azimuthal_profile(
                    image, qx, qy, q_min=0.2, q_max=0.8, n_bins=36, valid_mask=valid, force_gpu=True
                ),
            ),
            (
                "polar",
                lambda: gpu_polar_bin_2d(
                    image, q_arr, ang_arr, valid, q_min=0.2, q_max=0.8, n_q=8, n_angle=18, force_gpu=True
                ),
            ),
            (
                "multi_sector",
                lambda: gpu_bin_multi_sector_profiles(
                    qv, av, iv, fv, q_edges=q_edges, sector_centers_deg=centres, sector_width_deg=15.0, force_gpu=True
                ),
            ),
            (
                "harmonics",
                lambda: gpu_azimuthal_harmonics(
                    image, qx, qy, q_min=0.2, q_max=0.8, valid_mask=valid, force_gpu=True
                ),
            ),
            (
                "gaussian",
                lambda: compute.gpu_masked_gaussian_smooth_2d(
                    image, valid, sigma=1.5, force_gpu=True
                ),
            ),
            (
                "ellipse",
                lambda: compute.gpu_sample_ellipse_azimuthal_profile(
                    image, qx, qy, a_semi=0.5, b_semi=0.5, half_band_q=0.1, n_bins=36, valid_mask=valid, force_gpu=True
                ),
            ),
            ("pyfai_1d", lambda: compute.pyfai_integrate1d(fake_ai, image, 16)),
            ("pyfai_2d", lambda: compute.pyfai_integrate2d(fake_ai, image, 16, 18)),
            ("pyfai_2d_batch", lambda: compute.pyfai_integrate2d_batch(fake_ai, [image], 16, 18)),
        ]

    # 1. Explicit backend/device + non-OOM RuntimeError MUST propagate across all kernels & pyFAI.
    explicit_non_oom_cases = [
        ("cuda", "0", RuntimeError("CUDA non-OOM invalid arg")),
        ("opencl", "0:0", RuntimeError("CL non-OOM invalid kernel")),
        ("gpu", "0:0", RuntimeError("explicit device non-OOM failure")),
        ("auto", "0:0", RuntimeError("explicit device non-OOM failure")),
    ]
    for req_backend, req_device, exc in explicit_non_oom_cases:
        err_holder["exc"] = exc
        with use_compute_policy(backend=req_backend, device=req_device):
            for name, fn in _all_invocations():
                with pytest.raises(RuntimeError) as exc_info:
                    fn()
                assert str(exc) in str(exc_info.value), (req_backend, req_device, name)

    # 2. Best-effort backend="gpu" or "auto" with device="auto" falls back cleanly to CPU.
    for req_backend in ("gpu", "auto"):
        err_holder["exc"] = RuntimeError("transient non-OOM kernel error")
        with use_compute_policy(backend=req_backend, device="auto"):
            for name, fn in _all_invocations():
                res = fn()
                if isinstance(res, dict) and "backend_used" in res:
                    assert res["backend_used"] == "cpu", (req_backend, name)

    # 3. OOM / CL_OUT_OF_RESOURCES on explicit backend/device falls back cleanly to CPU.
    oom_cases = [
        ("cuda", "0", RuntimeError("CUDA_ERROR_OUT_OF_MEMORY")),
        ("opencl", "0:0", RuntimeError("simulated CL_OUT_OF_RESOURCES runtime error")),
        ("opencl", "0:0", MemoryError("CL_MEM_OBJECT_ALLOCATION_FAILURE")),
    ]
    for req_backend, req_device, exc in oom_cases:
        err_holder["exc"] = exc
        with use_compute_policy(backend=req_backend, device=req_device):
            for name, fn in _all_invocations():
                res = fn()
                if isinstance(res, dict) and "backend_used" in res:
                    assert res["backend_used"] == "cpu", (req_backend, req_device, name, exc)


def test_auto_small_frame_skips_discovery_without_losing_cpu_reason(monkeypatch):
    from butterfly_saxs import compute

    image, qx, qy, mask = _make_synthetic_2d_frame((48, 64), seed=10)
    calls = []

    def probe():
        calls.append(True)
        raise RuntimeError("probe reached")

    monkeypatch.setattr(compute, "detect_compute_capabilities", probe)
    monkeypatch.delenv(compute.ENV_GPU_DEVICE, raising=False)

    def unexpected_pool():
        raise AssertionError("single kernels must not size a worker pool")

    monkeypatch.setattr(compute, "detect_cpu_topology", unexpected_pool)
    kwargs = dict(q_min=0.15, q_max=0.9, n_q=32, valid_mask=mask, min_pixels=image.size + 1)
    result = gpu_bin_sector_profile(image, qx, qy, backend="auto", **kwargs)
    assert result["backend_used"] == "cpu"
    assert result["fallback_reason"] == "below_pixel_threshold"
    forced = gpu_bin_sector_profile(image, qx, qy, backend="cuda", force_gpu=False, **kwargs)
    assert forced["backend_used"] == "cpu"
    assert forced["fallback_reason"] == "force_cpu"
    assert not calls
    with pytest.raises(RuntimeError, match="probe reached"):
        gpu_bin_sector_profile(image, qx, qy, backend="auto", force_gpu=True, **kwargs)
    with pytest.raises(RuntimeError, match="probe reached"):
        gpu_bin_sector_profile(image, qx, qy, backend="auto", device="0", **kwargs)
    kwargs["min_pixels"] = image.size
    with pytest.raises(RuntimeError, match="probe reached"):
        gpu_bin_sector_profile(image, qx, qy, backend="auto", **kwargs)
    assert len(calls) == 3
