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
    GPUDeviceInfo,
    classify_gpu_device,
    detect_compute_capabilities,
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

    # On an iGPU-only system, auto NEVER picks 1-CU gfx1036 (returns None -> CPU fallback),
    # while an explicit selector can still target it if requested.
    assert select_gpu_device([igpu, intel_igpu], "auto") is None
    assert select_gpu_device([igpu, intel_igpu], "0:0") == igpu
    assert select_gpu_device([igpu, intel_igpu], "gfx1036") == igpu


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
    for p_g, p_c in zip(tr_gpu["points"], tr_cpu["points"]):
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
    for s_g, s_c in zip(sp_gpu["sectors"], sp_cpu["sectors"]):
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

    # Also verify `bsaxs doctor --benchmark` CLI route
    assert cli_main(["doctor", "--benchmark", "--benchmark-shape", "128x128", "--compute", "cpu"]) == 0
    text_out = capsys.readouterr().out
    assert "Live 2D SAXS Benchmark" in text_out
    assert "CPU Cores" in text_out
