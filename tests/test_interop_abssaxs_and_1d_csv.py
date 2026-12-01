from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from butterfly_saxs.batch import FrameFitResult, FrameRef
from butterfly_saxs.campaign import _inspect_h5_dataset
from butterfly_saxs.cli import main as cli_main
from butterfly_saxs.cli_contract import agent_manifest
from butterfly_saxs.export import (
    export_batch,
    export_frame_radial_1d_csv,
    export_radial_1d_csv,
)
from butterfly_saxs.io import DatasetSelectionError, load_image
from butterfly_saxs.pipeline import analyze_frame
from butterfly_saxs.preflight.geometry import load_mask
from butterfly_saxs.preflight.hash import PreflightError
from butterfly_saxs.report import build_analysis_report
from butterfly_saxs.saxs_physics import (
    _radial_metrics_from_1d_profile,
    measure_radial_coarsening_observables,
)
from butterfly_saxs.sequence_diagnostics import _normalise_intensity_unit


def _make_abssaxs_bl19b2_h5(
    path: Path,
    image: np.ndarray,
    sigma: np.ndarray,
    *,
    with_root_default: bool = True,
) -> Path:
    h5py = pytest.importorskip("h5py")
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as handle:
        if with_root_default:
            handle.attrs["default"] = "entry"
        entry = handle.create_group("entry")
        entry.attrs["NX_class"] = "NXentry"
        if with_root_default:
            entry.attrs["default"] = "data"
        data_grp = entry.create_group("data")
        data_grp.attrs["NX_class"] = "NXdata"
        data_grp.attrs["signal"] = "I_abs_2d"
        ds = data_grp.create_dataset("I_abs_2d", data=image.astype(np.float32))
        ds.attrs["units"] = "cm^-1"
        ds.attrs["long_name"] = "Absolute scattering intensity"

        unc_grp = data_grp.create_group("uncertainty")
        unc_grp.attrs["units"] = "cm^-1"
        unc_grp.create_dataset("statistical", data=sigma.astype(np.float64))
        unc_grp.create_dataset("combined_std", data=(sigma * 1.2).astype(np.float64))
        unc_grp.create_dataset("scale_systematic", data=np.full_like(sigma, 0.05))
        entry.create_dataset(
            "metadata_json",
            data=json.dumps(
                {
                    "schema": "saxsabs.bl19b2.calibrated2d.v1",
                    "intensity_unit": "cm^-1",
                    "uncertainty_status": "full_propagation",
                    "solid_angle_applied_in_image": False,
                    "polarization_applied_in_image": False,
                }
            ),
        )
    return path


def _parse_1d_csv(path: Path) -> tuple[dict[str, str], list[str], list[dict[str, str]]]:
    comments: dict[str, str] = {}
    data_lines: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("#"):
            body = line[1:].strip()
            if ":" in body:
                k, v = body.split(":", 1)
                comments[k.strip()] = v.strip()
        elif line.strip():
            data_lines.append(line)
    reader = csv.DictReader(data_lines)
    assert reader.fieldnames is not None
    return comments, list(reader.fieldnames), list(reader)


def test_abssaxs_nexus_h5_auto_dataset_uncertainty_and_provenance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    h5py = pytest.importorskip("h5py")
    img = np.linspace(1.0, 25.0, 64, dtype=np.float32).reshape(8, 8)
    sigma = np.full((8, 8), 0.15, dtype=np.float64)
    h5_default = _make_abssaxs_bl19b2_h5(
        tmp_path / "abssaxs_default.h5", img, sigma, with_root_default=True
    )

    visit_calls = 0
    original_visititems = h5py.Group.visititems

    def counting_visititems(self, *args, **kwargs):
        nonlocal visit_calls
        visit_calls += 1
        return original_visititems(self, *args, **kwargs)

    monkeypatch.setattr(h5py.Group, "visititems", counting_visititems)

    # dataset=None auto-resolves NeXus @default -> NXdata/@signal without tree scan
    loaded = load_image(h5_default, uncertainty_dataset="auto")
    assert visit_calls == 0
    assert loaded.dataset == "entry/data/I_abs_2d"
    assert loaded.metadata["dataset_discovery"] == "nexus_default"
    assert loaded.metadata["source_intensity_unit"] == "cm^-1"
    assert loaded.metadata["deferred_2d_corrections"] == ["solid_angle", "polarization"]
    assert loaded.metadata["source_provenance"]["abs_calibrated"] is True
    assert loaded.uncertainty is not None
    assert loaded.uncertainty_source == "entry/data/uncertainty/statistical"
    np.testing.assert_allclose(loaded.data, img)
    np.testing.assert_allclose(loaded.uncertainty, sigma)

    # campaign._inspect_h5_dataset agrees on NeXus signal
    ds_name, ds_shape = _inspect_h5_dataset(h5_default, None)
    assert ds_name == "entry/data/I_abs_2d"
    assert ds_shape == (8, 8)

    # Without root @default, unique NXdata/@signal still resolves cleanly
    h5_sig = _make_abssaxs_bl19b2_h5(
        tmp_path / "abssaxs_signal_only.h5", img, sigma, with_root_default=False
    )
    loaded_sig = load_image(h5_sig, uncertainty_dataset="auto")
    assert loaded_sig.dataset == "entry/data/I_abs_2d"
    assert loaded_sig.metadata["dataset_discovery"] == "nexus_signal"
    assert loaded_sig.uncertainty_source == "entry/data/uncertainty/statistical"

    # Real AbsSAXS BL19B2 metadata_json nests deferred flags under corrections_applied_in_image
    # and uncertainty status under uncertainty.{status,expanded_status}.
    h5_nested = tmp_path / "abssaxs_nested_bl19b2.h5"
    with h5py.File(h5_nested, "w") as handle:
        entry = handle.create_group("entry")
        entry.attrs["NX_class"] = "NXentry"
        entry.attrs["schema"] = "saxsabs.bl19b2.abs2d.v4"
        data_grp = entry.create_group("data")
        data_grp.attrs["NX_class"] = "NXdata"
        data_grp.attrs["signal"] = "I_abs_2d"
        ds = data_grp.create_dataset("I_abs_2d", data=img.astype(np.float64))
        ds.attrs["units"] = "cm^-1"
        unc_grp = data_grp.create_group("uncertainty")
        unc_grp.create_dataset("statistical", data=sigma.astype(np.float64))
        entry.create_dataset(
            "metadata_json",
            data=json.dumps(
                {
                    "intensity_unit": "cm^-1",
                    "corrections_applied_in_image": {
                        "dark": True,
                        "solid_angle": False,
                        "polarization": False,
                    },
                    "uncertainty": {
                        "status": "partial",
                        "expanded_status": "unavailable",
                    },
                }
            ),
        )
    loaded_nested = load_image(h5_nested, uncertainty_dataset="auto")
    assert loaded_nested.metadata["deferred_2d_corrections"] == ["solid_angle", "polarization"]
    assert loaded_nested.metadata["source_provenance"]["schema"] == "saxsabs.bl19b2.abs2d.v4"
    assert loaded_nested.metadata["source_provenance"]["uncertainty_status"] == "partial"
    assert loaded_nested.metadata["source_provenance"]["expanded_u_status"] == "unavailable"

    # Ambiguous multi-NXdata HDF5 without @default still fails closed
    ambig = tmp_path / "ambiguous_nexus.h5"
    with h5py.File(ambig, "w") as handle:
        for grp_name in ("entry_a", "entry_b"):
            g = handle.create_group(grp_name)
            g.attrs["NX_class"] = "NXdata"
            g.attrs["signal"] = "I"
            g.create_dataset("I", data=img)
    with pytest.raises(DatasetSelectionError, match="select dataset"):
        load_image(ambig)


def test_abssaxs_edf_companion_uncertainty_and_end_to_end_1d_export(tmp_path: Path) -> None:
    fabio = pytest.importorskip("fabio")
    pytest.importorskip("h5py")

    pkg = tmp_path / "bl19b2_pkg"
    y, x = np.indices((24, 24), dtype=float)
    qx = (x - 11.5) * 0.04
    qy = (y - 11.5) * 0.04
    q_mag = np.hypot(qx, qy)
    img = (2.0 + 18.0 * np.exp(-0.5 * ((q_mag - 0.28) / 0.06) ** 2)).astype(np.float32)
    sigma = np.full(img.shape, 0.2, dtype=np.float64)

    h5_path = _make_abssaxs_bl19b2_h5(
        pkg / "images_h5" / "sample_0001.h5", img, sigma
    )
    assert h5_path.is_file()

    edf_dir = pkg / "images_edf"
    edf_dir.mkdir(parents=True, exist_ok=True)
    edf_path = edf_dir / "sample_0001.edf"
    edf = fabio.edfimage.EdfImage(
        data=img,
        header={
            "SAXSAbsSchema": "saxsabs.bl19b2.edf.v1",
            "ImageType": "calibrated_2d",
            "IntensityUnit": "cm^-1",
            "UncertaintyHDF5": "images_h5/sample_0001.h5",
            "SolidAngleAppliedInImage": "false",
            "PolarizationAppliedInImage": "false",
            "UncertaintyStatus": "full_propagation",
        },
    )
    edf.write(str(edf_path))

    # Load EDF with uncertainty_dataset='auto' -> resolves package-relative UncertaintyHDF5
    loaded = load_image(edf_path, uncertainty_dataset="auto")
    assert loaded.uncertainty is not None
    assert loaded.uncertainty_source == "images_h5/sample_0001.h5::entry/data/uncertainty/statistical"
    np.testing.assert_allclose(loaded.uncertainty, sigma)
    assert loaded.metadata["source_intensity_unit"] == "cm^-1"
    assert loaded.metadata["deferred_2d_corrections"] == ["solid_angle", "polarization"]

    # Path traversal in UncertaintyHDF5 header must be safely rejected
    outside_h5 = _make_abssaxs_bl19b2_h5(tmp_path / "outside.h5", img, sigma)
    assert outside_h5.is_file()
    bad_edf_path = edf_dir / "traversal.edf"
    fabio.edfimage.EdfImage(
        data=img,
        header={"UncertaintyHDF5": "../../outside.h5"},
    ).write(str(bad_edf_path))
    loaded_bad = load_image(bad_edf_path, uncertainty_dataset="auto")
    assert loaded_bad.uncertainty is None
    assert loaded_bad.uncertainty_source is None

    # End-to-end analyze_frame -> saxs_physics -> 1D CSV in A^-1 for SasCurve / SasView / SASfit
    qmap = {"qx": qx, "qy": qy, "q_unit": "nm^-1"}
    result = analyze_frame(
        edf_path,
        qmap=qmap,
        uncertainty_dataset="auto",
        include_physics=True,
        intensity_mode="calibrated",
    )
    assert result.saxs_physics is not None
    assert result.saxs_physics["source_intensity_unit"] == "cm^-1"
    assert result.saxs_physics["deferred_2d_corrections"] == ["solid_angle", "polarization"]
    assert any("deferred corrections" in c for c in result.saxs_physics["caveats"])
    assert result.saxs_physics["uncertainty"]["propagated"] is True
    assert result.saxs_physics["q_win_stat_stderr"] is not None

    csv_a_inv = tmp_path / "sample_0001_A_inv.csv"
    export_frame_radial_1d_csv(result, csv_a_inv, output_q_unit="A^-1")
    comments, cols, rows = _parse_1d_csv(csv_a_inv)
    assert cols == ["q_A_inv", "I", "sigma"]
    assert comments["q_unit"] == "A^-1"
    assert comments["source_q_unit"] == "nm^-1"
    assert comments["intensity_mode"] == "calibrated"
    assert comments["intensity_unit"] == "cm^-1"
    assert comments["uncertainty_kind"] == "statistical_sigma"
    assert "solid_angle" in comments["deferred_2d_corrections"]
    assert len(rows) > 5
    # Verify numeric readability by numpy.loadtxt
    raw_numeric = np.loadtxt(
        csv_a_inv, delimiter=",", comments="#", skiprows=len(comments) + 1
    )
    assert raw_numeric.ndim == 2 and raw_numeric.shape[1] == 3
    assert np.all(np.isfinite(raw_numeric))
    assert np.all(raw_numeric[:, 2] > 0.0)


def test_radial_1d_csv_unit_guards_and_report_integration(tmp_path: Path) -> None:
    q_nm = np.array([0.1, 0.2, 0.3, 0.4])
    I_vals = np.array([10.0, np.nan, 4.0, 2.0])

    # Pixel-q never converts to physical units and omits absent sigma cleanly
    px_csv = tmp_path / "pixel_q.csv"
    export_radial_1d_csv(
        px_csv,
        q_nm,
        I_vals,
        sigma=None,
        q_unit="pixel-q",
        intensity_mode="raw",
    )
    comments, cols, rows = _parse_1d_csv(px_csv)
    assert cols == ["q_pixel", "I"]
    assert comments["q_unit"] == "pixel-q"
    assert comments["intensity_mode"] == "raw"
    assert comments["intensity_unit"] == "raw_counts"
    assert comments["uncertainty_kind"] == "none"
    assert comments["empty_bins_omitted"] == "1"
    assert len(rows) == 3

    with pytest.raises(ValueError, match="Cannot convert"):
        export_radial_1d_csv(
            tmp_path / "illegal.csv",
            q_nm,
            I_vals,
            q_unit="pixel-q",
            output_q_unit="A^-1",
        )

    # Exact unit conversion nm^-1 -> A^-1 (factor 0.1)
    a_csv = tmp_path / "converted_a.csv"
    export_radial_1d_csv(
        a_csv,
        [0.1, 0.2, 0.5],
        [5.0, 3.0, 1.0],
        sigma=[0.1, 0.08, 0.05],
        q_unit="nm^-1",
        output_q_unit="A^-1",
        intensity_unit="cm^-1",
    )
    comments_a, cols_a, rows_a = _parse_1d_csv(a_csv)
    assert cols_a == ["q_A_inv", "I", "sigma"]
    assert float(rows_a[0]["q_A_inv"]) == pytest.approx(0.01)
    assert float(rows_a[2]["q_A_inv"]) == pytest.approx(0.05)

    # Batch analysis report writes per-frame radial_1d.csv with pixel_sampling_sem
    y, x = np.indices((12, 12), dtype=float)
    qx, qy = (x - 5.5) * 0.1, (y - 5.5) * 0.1
    img = 1.0 + 10.0 * np.exp(-((np.hypot(qx, qy) - 0.3) ** 2) / 0.02)
    res = {
        "image": img,
        "qmap": {"qx": qx, "qy": qy, "q_unit": "nm^-1"},
        "valid_mask": np.ones(img.shape, dtype=bool),
        "ellipse_fit": {"q_unit": "nm^-1", "parameters": {"a": 0.3}},
        "metadata": {"source_intensity_unit": "cm^-1"},
    }
    batch_dir = tmp_path / "batch_rep"
    export_batch([FrameFitResult(FrameRef("f0.edf", frame_id="f0", time=0.0), res)], batch_dir)
    rep = build_analysis_report(batch_dir, radial_bins=6, angular_bins=8, formats=("png",), dpi=40)
    assert "radial_1d_csv" in rep["frames"][0]["data"]
    r1d_path = Path(rep["outputs"]["summary"]).parent / rep["frames"][0]["data"]["radial_1d_csv"]
    assert r1d_path.is_file()
    r_comments, r_cols, r_rows = _parse_1d_csv(r1d_path)
    assert r_cols[0] == "q_nm_inv"
    assert r_comments["uncertainty_kind"] == "pixel_sampling_sem"
    assert r_comments["intensity_unit"] == "cm^-1"
    assert len(r_rows) > 0


def test_runtime_bugfix_regressions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import butterfly_saxs.cli as cli_module

    # 1. Case-insensitive intensity_mode="RAW" suppresses Q_win in _radial_metrics_from_1d_profile
    q_edges = np.linspace(0.05, 0.85, 17)
    I_q = np.exp(-((0.5 * (q_edges[:-1] + q_edges[1:]) - 0.35) ** 2) / 0.01) + 0.5
    counts = np.full(16, 20, dtype=np.int64)
    metrics_raw = _radial_metrics_from_1d_profile(
        q_edges, I_q, counts, counts, q_unit="nm^-1", intensity_mode=" RAW "
    )
    assert metrics_raw["q_win_invariant"] is None

    # 2. analyze_frame explicit calibrated/draw overrides config raw/reference
    y, x = np.indices((16, 16), dtype=float)
    qx, qy = (x - 7.5) * 0.05, (y - 7.5) * 0.05
    img = 1.0 + 12.0 * np.exp(-((np.hypot(qx, qy) - 0.25) ** 2) / 0.01)
    cfg = {"analysis": {"intensity_mode": "raw", "bright_axis_convention": "reference"}}
    res_override = analyze_frame(
        img,
        qmap={"qx": qx, "qy": qy, "q_unit": "A^-1"},
        config=cfg,
        include_physics=True,
        intensity_mode="calibrated",
        bright_axis_convention="draw",
    )
    assert res_override.saxs_physics is not None
    assert res_override.saxs_physics["intensity_mode"] == "calibrated"
    assert res_override.saxs_physics["bright_axis_convention"] == "draw"
    assert res_override.saxs_physics["q_win_invariant"] is not None
    # Verify A^-1 radial output directly
    rad = measure_radial_coarsening_observables(
        img, qx, qy, q_unit="A^-1", q_window=(0.05, 0.45)
    )
    assert rad["q_unit"] == "Å⁻¹"

    # 3. bsaxs analyze exposes --bright-axis-convention in CLI & contract
    assert "bright_axis_convention" in agent_manifest("analyze")["commands"][0]["options"]
    seen_calls: list[dict] = []

    class _Dummy:
        def to_mapping(self):
            return {"ellipse_fit": {"status": "ok", "success": True}}

    def _stub_analyze(source, **kwargs):
        seen_calls.append({"source": source, **kwargs})
        return _Dummy()

    monkeypatch.setattr(cli_module, "analyze_frame", _stub_analyze)
    assert cli_main(["analyze", "f.npy", "--bright-axis-convention", "reference"]) == 0
    assert seen_calls[-1]["bright_axis_convention"] == "reference"

    # 4. preflight.geometry.load_mask rejects negative mask_frame and handles float NaN safely
    stack_mask = np.zeros((2, 4, 4), dtype=np.uint8)
    with pytest.raises(PreflightError, match="non-negative"):
        load_mask(stack_mask, tmp_path, (4, 4), -1, None, [])

    float_mask = np.array([[1.0, np.nan], [0.0, 1.0]], dtype=float)
    m_0valid, _ = load_mask(
        float_mask, tmp_path, (2, 2), None, None, [], mask_convention="0_valid_1_invalid"
    )
    assert m_0valid is not None
    # Under 0_valid_1_invalid, True means invalid => NaN must be True (invalid)
    assert bool(m_0valid[0, 1]) is True

    m_1valid, _ = load_mask(
        float_mask, tmp_path, (2, 2), None, None, [], mask_convention="1_valid_0_invalid"
    )
    assert m_1valid is not None
    # Under 1_valid_0_invalid, True means valid => NaN must be False (invalid)
    assert bool(m_1valid[0, 1]) is False

    # 5. sequence_diagnostics recognizes AbsSAXS source_intensity_unit & intensity_state
    assert _normalise_intensity_unit({"metadata": {"source_intensity_unit": "cm^-1"}}) == "cm^-1"
    assert _normalise_intensity_unit({"metadata": {"intensity_state": "absolute_cm^-1"}}) == "cm^-1"
