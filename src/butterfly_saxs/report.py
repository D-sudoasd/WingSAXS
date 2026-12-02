"""Measure and present existing 2-D batch results without repeating their fits.

Native NPZ arrays remain the source of the detector data. This module reads
one frame at a time and writes tabular measurements, reusable figures and a
local HTML entry point. Candidate estimates and missing frames stay visible.
"""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import ExitStack
import csv
import gc
import hashlib
import html
import json
import math
import os
from pathlib import Path
import re
import tempfile
from typing import TYPE_CHECKING, Any
from urllib.parse import quote

import numpy as np

from .csv_utils import iter_csv_rows, safe_csv_cell
from .file_identity import file_version
from .path_utils import atomic_stage_dir
from .producer import producer_identity
from .serialization import json_safe, write_json_atomic, write_text_atomic

if TYPE_CHECKING:
    from .lamellar_models import LamellarSettings

SCHEMA = "wingsaxs.analysis_report.v1"
_VERSION = 3
_SOURCE_MANIFEST_STATE_KEY = "__source_manifest__"


def _number(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def _read_rows(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(iter_csv_rows(handle))


def _plot_parameter_rows(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    names = {"frame_index", "frame_id", "time", "time_s", "time_unit", "status", "parameter", "value", "stderr", "unit",
             "confidence", "publication_status", "identifiability_status", "parameter_source", "candidate_value"}
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return [{key: value for key, value in row.items() if key in names} for row in iter_csv_rows(handle)]


def _write_json(path: Path, value: Any) -> None:
    write_json_atomic(path, value, sort_keys=False)


def _receipt_seal(value: Mapping[str, Any]) -> str:
    payload = {key: item for key, item in value.items() if key != "receipt_sha256"}
    text = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _same_contents(first: Path, second: Path) -> bool:
    """Compare generated collection tables without loading them into memory."""
    if not second.is_file() or first.stat().st_size != second.stat().st_size:
        return False
    with first.open("rb") as left, second.open("rb") as right:
        while chunk := left.read(1024 * 1024):
            if chunk != right.read(len(chunk)):
                return False
    return True


class _Table:
    """Append tables as frames finish; do not retain detector-sized data."""

    def __init__(self, path: Path, columns: Sequence[str]):
        self.path = path
        self.columns = tuple(columns)
        self.handle = path.open("w", encoding="utf-8", newline="")
        self.writer = csv.DictWriter(self.handle, fieldnames=self.columns)
        self.writer.writeheader()
        self.count = 0

    def write(self, rows: Sequence[Mapping[str, Any]]) -> None:
        for row in rows:
            values = {}
            for key in self.columns:
                value = row.get(key)
                if isinstance(value, (Mapping, list, tuple)):
                    value = json.dumps(json_safe(value), ensure_ascii=False, allow_nan=False)
                values[key] = safe_csv_cell(value)
            self.writer.writerow(values)
            self.count += 1

    def close(self) -> None:
        self.handle.close()

    def __enter__(self) -> _Table:
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()


def _detail_records(folder: Path, prefix: str) -> Iterator[dict[str, Any]]:
    for name in ("frame_details.jsonl", "ellipse_fit.jsonl"):
        path = folder / f"{prefix}{name}"
        if path.is_file():
            with path.open(encoding="utf-8") as handle:
                for line in handle:
                    if line.strip():
                        record = json.loads(line)
                        if not isinstance(record, dict):
                            raise ValueError(f"Expected a frame object in {path.name}")
                        yield record
            return
    path = folder / f"{prefix}ellipse_fit.json"
    if path.is_file():
        document = json.loads(path.read_text(encoding="utf-8"))
        yield from document.get("frames", ())


def _array_groups(names: Sequence[str]) -> dict[int, dict[str, str]]:
    groups: dict[int, dict[str, str]] = defaultdict(dict)
    for name in names:
        match = re.match(r"frame_(\d+)__(.+)", name)
        if match:
            groups[int(match[1])][match[2]] = name
    return groups


def _get_array(archive: Any, keys: Mapping[str, str], *names: str) -> np.ndarray | None:
    for name in names:
        if name in keys:
            return np.asarray(archive[keys[name]])
    return None


_COORD_CACHE_MAX_ENTRIES = 4
_CACHE_MISS = object()


def _first_present_member(keys: Mapping[str, str], *names: str) -> str | None:
    for name in names:
        if name in keys:
            return keys[name]
    return None


def _resolve_coord_member_names(
    keys: Mapping[str, str],
) -> tuple[str | None, str | None, str | None]:
    """Resolve ``(qx, qy, mask)`` archive member keys in exact ``_coordinates`` priority."""
    return (
        _first_present_member(keys, "qmap__qx", "qmap__qx_nm_inv", "qx", "qx_nm_inv"),
        _first_present_member(keys, "qmap__qy", "qmap__qy_nm_inv", "qy", "qy_nm_inv"),
        _first_present_member(
            keys,
            "analysis_domain__fit_valid_mask",
            "valid_mask",
            "fit_valid_mask",
            "qmap__valid_mask",
        ),
    )


def _zip_member_signature(
    zip_obj: Any, member: str | None
) -> tuple[int, int] | None:
    """Return ``(CRC, file_size)`` for an archive member when lookup succeeds."""
    if zip_obj is None or not member:
        return None
    zip_name = member if member.endswith(".npy") else f"{member}.npy"
    try:
        info = zip_obj.getinfo(zip_name)
    except (AttributeError, KeyError):
        return None
    return (int(info.CRC), int(info.file_size))


def _bounded_cache_get(cache: dict[Any, Any], key: Any) -> Any:
    if key not in cache:
        return _CACHE_MISS
    value = cache.pop(key)
    cache[key] = value
    return value


def _bounded_cache_put(
    cache: dict[Any, Any],
    key: Any,
    value: Any,
    *,
    max_entries: int = _COORD_CACHE_MAX_ENTRIES,
) -> None:
    if key in cache:
        cache.pop(key)
    elif len(cache) >= max_entries:
        cache.pop(next(iter(cache)))
    cache[key] = value


def _freeze_array(array: np.ndarray) -> np.ndarray:
    if array.flags.writeable:
        try:
            array.setflags(write=False)
        except ValueError:
            pass
    return array


def _load_cached_coordinates(
    archive: Any,
    zip_obj: Any,
    keys: Mapping[str, str],
    *,
    qx_cache: dict[tuple[int, int], np.ndarray],
    qy_cache: dict[tuple[int, int], np.ndarray],
    mask_cache: dict[tuple[int, int], np.ndarray],
    qmag_cache: dict[tuple[tuple[int, int], tuple[int, int]], np.ndarray],
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray | None,
    np.ndarray,
    tuple[int, int] | None,
    tuple[int, int] | None,
    tuple[int, int] | None,
]:
    """Load ``(qx, qy, mask, q_mag)`` reusing read-only arrays keyed by zip ``(CRC, size)``."""
    qx_member, qy_member, mask_member = _resolve_coord_member_names(keys)
    qx_sig = _zip_member_signature(zip_obj, qx_member)
    qy_sig = _zip_member_signature(zip_obj, qy_member)
    mask_sig = _zip_member_signature(zip_obj, mask_member) if mask_member is not None else None
    if (
        zip_obj is None
        or qx_member is None
        or qy_member is None
        or qx_sig is None
        or qy_sig is None
        or (mask_member is not None and mask_sig is None)
    ):
        qx, qy, mask = _coordinates(archive, keys)
        q_mag = np.hypot(qx, qy)
        return qx, qy, mask, q_mag, None, None, None

    qx = _bounded_cache_get(qx_cache, qx_sig)
    if qx is _CACHE_MISS:
        qx = np.asarray(archive[qx_member])
        if qx.ndim != 2:
            raise ValueError("Stored qx/qy maps must be matching two-dimensional arrays.")
        _bounded_cache_put(qx_cache, qx_sig, _freeze_array(qx))

    qy = _bounded_cache_get(qy_cache, qy_sig)
    if qy is _CACHE_MISS:
        qy = np.asarray(archive[qy_member])
        if qy.ndim != 2:
            raise ValueError("Stored qx/qy maps must be matching two-dimensional arrays.")
        _bounded_cache_put(qy_cache, qy_sig, _freeze_array(qy))

    if qx.ndim != 2 or qy.shape != qx.shape:
        raise ValueError("Stored qx/qy maps must be matching two-dimensional arrays.")

    mask: np.ndarray | None = None
    if mask_member is not None:
        assert mask_sig is not None
        mask = _bounded_cache_get(mask_cache, mask_sig)
        if mask is _CACHE_MISS:
            loaded_mask = np.asarray(archive[mask_member])
            if loaded_mask.shape != qx.shape:
                raise ValueError("Stored usable-pixel mask does not match the q maps.")
            mask = _freeze_array(loaded_mask.astype(bool))
            _bounded_cache_put(mask_cache, mask_sig, mask)
        elif mask.shape != qx.shape:
            raise ValueError("Stored usable-pixel mask does not match the q maps.")

    qmag_key = (qx_sig, qy_sig)
    q_mag = _bounded_cache_get(qmag_cache, qmag_key)
    if q_mag is _CACHE_MISS:
        q_mag = _freeze_array(np.hypot(qx, qy))
        _bounded_cache_put(qmag_cache, qmag_key, q_mag)

    return qx, qy, mask, q_mag, qx_sig, qy_sig, mask_sig


def _coordinates(archive: Any, keys: Mapping[str, str]) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    qx = _get_array(archive, keys, "qmap__qx", "qmap__qx_nm_inv", "qx", "qx_nm_inv")
    qy = _get_array(archive, keys, "qmap__qy", "qmap__qy_nm_inv", "qy", "qy_nm_inv")
    if qx is None or qy is None:
        raise ValueError("Stored qx/qy maps are missing; export this frame with its calibration before reporting it.")
    if qx.ndim != 2 or qy.shape != qx.shape:
        raise ValueError("Stored qx/qy maps must be matching two-dimensional arrays.")
    mask = _get_array(archive, keys, "analysis_domain__fit_valid_mask", "valid_mask", "fit_valid_mask", "qmap__valid_mask")
    if mask is not None and mask.shape != qx.shape:
        raise ValueError("Stored usable-pixel mask does not match the q maps.")
    return qx, qy, None if mask is None else mask.astype(bool)


def _result_detail(record: Mapping[str, Any]) -> Mapping[str, Any]:
    result = record.get("result")
    return result if isinstance(result, Mapping) else record


def _restore_profile_arrays(value: Any, archive: Any, keys: Mapping[str, str], path: str = "") -> Any:
    """Restore small profile vectors for drawing, leaving detector maps linked."""
    if isinstance(value, Mapping):
        shape = value.get("shape")
        if isinstance(shape, list) and len(shape) == 1 and path in keys:
            return np.asarray(archive[keys[path]])
        return {key: _restore_profile_arrays(item, archive, keys,
                    path + ("__" if path else "") + re.sub(r"[^A-Za-z0-9_.-]+", "_", str(key)).strip("_"))
                for key, item in value.items()}
    if isinstance(value, list):
        return [_restore_profile_arrays(item, archive, keys, f"{path}__{index}") for index, item in enumerate(value)]
    return value


def _q_unit(record: Mapping[str, Any]) -> str:
    from .settings import canonical_q_unit

    result = _result_detail(record)
    qmap = result.get("qmap", {})
    if isinstance(qmap, Mapping) and qmap.get("q_unit"):
        return canonical_q_unit(qmap["q_unit"])
    ellipse = result.get("ellipse_fit", {})
    if isinstance(ellipse, Mapping) and ellipse.get("q_unit"):
        return canonical_q_unit(ellipse["q_unit"])
    return canonical_q_unit(record.get("q_unit") or "unknown")


def _leaves(value: Any, path: str = "") -> Iterator[tuple[str, Any]]:
    """Expose scalar diagnostics and supplied profile samples as searchable rows."""
    if isinstance(value, Mapping):
        # Detector arrays are linked to NPZ, never expanded into scalar rows.
        if "shape" in value and ("dtype" in value or "array_omitted" in value):
            return
        for key, item in value.items():
            yield from _leaves(item, f"{path}.{key}" if path else str(key))
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            yield from _leaves(item, f"{path}[{index}]")
    else:
        yield path, value


_SAXS_PHYSICS_SKIP_KEYS = frozenset(
    {
        "profile",
        "slices",
        "definitions",
        "angle_deg",
        "intensity",
        "counts",
        "observed",
        "observed_intensity",
        "model",
        "fitted_intensity",
        "bridge_component",
        "lobes_component",
        "residual",
        "residuals",
        "q_centers",
        "I_q",
        "I_sub_q",
        "sem_q",
        "zero_pixel_fraction",
        "valid_q",
        "valid_fwhm_q_perp",
        "q_centers_nm_inv",
    }
)


def _saxs_physics_leaves(value: Any, path: str = "saxs_physics") -> Iterator[tuple[str, Any]]:
    """Yield scalar diagnostics and brief metadata from ``saxs_physics``, skipping 1D profile arrays."""
    if isinstance(value, Mapping):
        if "shape" in value and ("dtype" in value or "array_omitted" in value):
            return
        for key, item in value.items():
            if str(key) in _SAXS_PHYSICS_SKIP_KEYS:
                continue
            yield from _saxs_physics_leaves(item, f"{path}.{key}" if path else str(key))
    elif isinstance(value, (list, tuple)):
        if len(value) > 8 and all(
            item is None or isinstance(item, (int, float, np.number)) for item in value
        ):
            return
        for index, item in enumerate(value):
            yield from _saxs_physics_leaves(item, f"{path}[{index}]")
    else:
        yield path, value


def _result_intensity_mode(record: Mapping[str, Any]) -> str:
    result = _result_detail(record)
    for section_name in ("saxs_physics", "analysis"):
        section = result.get(section_name)
        if isinstance(section, Mapping):
            raw_mode = section.get("intensity_mode")
            if raw_mode is not None:
                token = str(raw_mode).strip().lower()
                if token in {"calibrated", "raw"}:
                    return token
    return "calibrated"


def _stored_saxs_physics_fields(
    record: Mapping[str, Any], *, intensity_mode: str
) -> dict[str, Any]:
    result = _result_detail(record)
    phys = result.get("saxs_physics")
    if not isinstance(phys, Mapping):
        return {}
    radial = phys.get("radial")
    radial_full: Mapping[str, Any] = {}
    if isinstance(radial, Mapping):
        if isinstance(radial.get("full_azimuth"), Mapping):
            radial_full = radial["full_azimuth"]
        else:
            radial_full = radial
    c2 = phys.get("c2_bridge_fit")
    if not isinstance(c2, Mapping):
        c2 = {}
    flat_cmp = c2.get("flat_baseline_comparison")
    if not isinstance(flat_cmp, Mapping):
        flat_cmp = {}
    streak = phys.get("streak")
    streak_sum = streak.get("summary") if isinstance(streak, Mapping) else None
    if not isinstance(streak_sum, Mapping):
        streak_sum = {}
    lin = streak_sum.get("linear") if isinstance(streak_sum.get("linear"), Mapping) else {}
    quad = streak_sum.get("quadrature") if isinstance(streak_sum.get("quadrature"), Mapping) else {}
    raw_valid_slices = streak_sum.get("total_valid_slices")
    n_valid_slices = (
        int(raw_valid_slices)
        if isinstance(raw_valid_slices, (int, float))
        and not isinstance(raw_valid_slices, bool)
        else None
    )
    return {
        "intensity_mode": intensity_mode,
        "I_bg_estimate": _number(radial_full.get("I_bg_estimate")),
        "q_win_bg_subtracted": None if intensity_mode == "raw" else _number(phys.get("q_win_bg_subtracted")),
        "q_win_stat_stderr": None if intensity_mode == "raw" else _number(phys.get("q_win_stat_stderr")),
        "c2_alpha_deg": _number(c2.get("alpha_deg")),
        "c2_lobe_fwhm_deg": _number(c2.get("lobe_fwhm_deg")),
        "c2_chi_sym_deg": _number(c2.get("chi_sym_deg")),
        "c2_r_squared": _number(c2.get("r_squared")),
        "c2_delta_bic": _number(
            flat_cmp["delta_bic"] if "delta_bic" in flat_cmp else c2.get("delta_bic")
        ),
        "streak_W_linear_nm": _number(lin.get("W_nm")),
        "streak_W_quad_nm": _number(quad.get("W_nm")),
        "streak_mosaic_deg": _number(
            lin.get("mosaic_spread_deg")
            if lin.get("mosaic_spread_deg") is not None
            else quad.get("mosaic_spread_deg")
        ),
        "streak_n_valid_slices": n_valid_slices,
    }


def _diagnostic_rows(base: Mapping[str, Any], record: Mapping[str, Any]) -> Iterator[dict[str, Any]]:
    result = _result_detail(record)
    for name in ("ellipse_fit", "butterfly", "full2d", "analysis", "flags", "analysis_domain", "fit_audit"):
        if name in result:
            for path, value in _leaves(result[name], name):
                yield {**base, "field": path, "value": value, "value_type": type(value).__name__}
    if "saxs_physics" in result:
        for path, value in _saxs_physics_leaves(result["saxs_physics"], "saxs_physics"):
            yield {**base, "field": path, "value": value, "value_type": type(value).__name__}
    observables = result.get("observables", {})
    if isinstance(observables, Mapping) and "butterfly" in observables and "butterfly" not in result:
        for path, value in _leaves(observables["butterfly"], "observables.butterfly"):
            yield {**base, "field": path, "value": value, "value_type": type(value).__name__}


def _candidate_rows(base: Mapping[str, Any], record: Mapping[str, Any]) -> list[dict[str, Any]]:
    result = _result_detail(record)
    ellipse = result.get("ellipse_fit", {})
    if not isinstance(ellipse, Mapping):
        return []
    candidates = ellipse.get("candidate_solutions", [])
    if isinstance(candidates, Mapping):
        candidates = list(candidates.values())
    rows = []
    for index, candidate in enumerate(candidates or ()):
        if not isinstance(candidate, Mapping):
            continue
        for field, value in _leaves(candidate):
            rows.append({**base, "candidate_index": index, "selected_start_index": ellipse.get("selected_start_index"),
                         "field": field, "value": value, "value_type": type(value).__name__})
    return rows


def _normal_profile_rows(base: Mapping[str, Any], result: Mapping[str, Any]) -> Iterator[dict[str, Any]]:
    butterfly = result.get("butterfly")
    if not isinstance(butterfly, Mapping):
        butterfly = result.get("observables", {}).get("butterfly", {})
    profiles = butterfly.get("profiles", []) if isinstance(butterfly, Mapping) else []
    if isinstance(profiles, Mapping):
        profiles = list(profiles.values())
    for index, profile in enumerate(profiles):
        if not isinstance(profile, Mapping):
            continue
        vectors = {}
        for name in ("offset_q", "raw_intensity", "fit_intensity"):
            value = profile.get(name)
            vectors[name] = value if isinstance(value, (list, np.ndarray)) else []
        count = max((len(value) for value in vectors.values()), default=0)
        for sample in range(count):
            values = {name: _number(value[sample]) if sample < len(value) else None for name, value in vectors.items()}
            observed, fitted = values["raw_intensity"], values["fit_intensity"]
            yield {**base, "profile_index": index, "sample_index": sample, **values,
                   "residual": observed - fitted if observed is not None and fitted is not None else None,
                   **{name: profile.get(name) for name in ("point_id", "valid", "model", "reason", "snr", "normal_fwhm_q", "localization_sigma_q", "support_fraction", "uncertainty_source")}}


def _profile_rows(base: Mapping[str, Any], archive: Any, keys: Mapping[str, str], array_table: _Table) -> Iterator[dict[str, Any]]:
    for role, key in keys.items():
        # Every native array is catalogued; only one-dimensional measured
        # profile/fit vectors are expanded for ordinary spreadsheet use.
        with archive.zip.open(key + ".npy") as handle:
            version = np.lib.format.read_magic(handle)
            if version == (1, 0):
                shape, fortran, dtype = np.lib.format.read_array_header_1_0(handle)
            elif version == (2, 0):
                shape, fortran, dtype = np.lib.format.read_array_header_2_0(handle)
            else:
                # Unicode structured dtypes use NPY v3. Let NumPy's public
                # reader handle that uncommon representation.
                handle.seek(0)
                value = np.load(handle, allow_pickle=False)
                shape, dtype = value.shape, value.dtype
        array_table.write([{**base, "role": role, "array_key": key, "shape": json.dumps(list(shape), allow_nan=False), "dtype": str(dtype)}])
        if len(shape) != 1 or not any(word in role for word in ("profile", "angular", "residual", "assignment", "covariance")):
            continue
        array = np.asarray(archive[key])
        for index, value in enumerate(array):
            yield {**base, "profile": role, "sample_index": index, "value": value.item(), "array_key": key}


def _parameter_trends(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str], list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[str(row.get("parameter", row.get("name", ""))), str(row.get("unit") or "unknown")].append(row)
    trends = []
    for (parameter, unit), group in groups.items():
        for field in ("value", "candidate_value"):
            finite = [(row, _number(row.get(field))) for row in group]
            finite = [(row, value) for row, value in finite if value is not None]
            if not finite:
                continue
            values = np.asarray([value for row, value in finite])
            first, last = finite[0], finite[-1]
            trends.append({"parameter": parameter, "unit": unit, "value_field": field,
                           "n_records": len(group), "n_finite": len(finite),
                           "first_frame_index": first[0].get("frame_index"), "last_frame_index": last[0].get("frame_index"),
                           "first_value": first[1], "last_value": last[1], "change": last[1] - first[1],
                           "mean": float(values.mean()), "std_across_frames": float(values.std(ddof=1)) if len(values) > 1 else None,
                           "min": float(values.min()), "max": float(values.max())})
    return trends


def _lamellar_trends(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Keep the two fitted members and their evidence statuses separate."""
    groups: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[str(row.get("branch_id", ""))].append(row)
    return [{"branch_id": branch, **trend}
            for branch, group in groups.items() for trend in _parameter_trends(group)]


def _lamellar_source(base: Mapping[str, Any], record: Mapping[str, Any], result: Mapping[str, Any]) -> dict[str, Any]:
    """Flatten a native frame envelope without replacing its execution status."""
    metadata = record.get("frame_metadata", {})
    metadata = dict(metadata) if isinstance(metadata, Mapping) else {}
    identity = {**metadata, **{key: record[key] for key in (
        "frame_index", "frame_id", "path", "frame", "frame_selector", "dataset", "dataset_selector", "time") if key in record},
        **{key: base[key] for key in ("frame_index", "frame_id", "time", "time_unit")}}
    return {**{key: value for key, value in record.items() if key != "result"}, **result,
            "source_identity": identity, "q_unit": base["q_unit"], "status": base["status"]}


def _direction_summary(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Compact sequence plots; full observed points remain in frame JSON/CSV."""
    groups: dict[Any, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        if _number(row.get("angle_deg")) is not None:
            groups[row.get("branch_id")].append(row)
    summaries = []
    for branch, group in groups.items():
        angles = np.asarray([float(row["angle_deg"]) for row in group])
        vector = np.mean(np.exp(2j * np.deg2rad(angles)))
        concentration = float(abs(vector))
        mean = float(np.rad2deg(np.angle(vector)) / 2 % 180) if concentration > 1e-12 else None
        deviations = (angles - mean + 90) % 180 - 90 if mean is not None else None
        states = {str(row.get("status", "measured")) for row in group}
        summaries.append({"branch_id": branch, "axial_mean_deg": mean,
                          "angle_min_deg": float(mean + deviations.min()) if mean is not None else None,
                          "angle_max_deg": float(mean + deviations.max()) if mean is not None else None,
                          "count": len(group), "axial_resultant_length": concentration,
                          "status": next(iter(states)) if len(states) == 1 else "mixed",
                          "reason": None if mean is not None else "undefined_axial_mean"})
    return summaries


def _radial_peak_rows(base: Mapping[str, Any], peaks: Sequence[Mapping[str, Any]]) -> Iterator[dict[str, Any]]:
    for peak in peaks:
        for comparison in peak.get("comparisons", []) or [{}]:
            yield {**base, **{key: value for key, value in peak.items() if key != "comparisons"},
                   "comparison_branch_id": comparison.get("branch_id"),
                   "model_q_radius": comparison.get("model_q_radius"),
                   "observed_q": comparison.get("observed_q"),
                   "observed_minus_model_q": comparison.get("observed_minus_model_q"),
                   "comparison_q_unit": comparison.get("q_unit"),
                   "comparison_status": comparison.get("status"),
                   "comparison_reason": comparison.get("reason")}


def _compact_profile(rows: Sequence[Mapping[str, Any]], *, radial: bool) -> dict[str, np.ndarray]:
    coordinates = ("q_min", "q_max", "q_center") if radial else ("angle_min_deg", "angle_max_deg", "angle_center_deg")
    return {name: np.asarray([row.get(name) for row in rows], dtype=float)
            for name in (*coordinates, "mean", "count", "coverage")}


def _link(path: str, label: str) -> str:
    return f'<a href="{quote(path, safe="/")}">{html.escape(label)}</a>'


def _page(title: str, body: str) -> str:
    return ('<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
            f'<title>{html.escape(title)}</title><style>body{{font:16px system-ui,sans-serif;color:#243345;background:#f6f8fb;max-width:1280px;margin:36px auto;padding:0 24px}}'
            'a{color:#0865a1}section{background:white;border:1px solid #dfe5ec;border-radius:8px;padding:20px;margin:18px 0}'
            'table{border-collapse:collapse;width:100%;font-size:14px}th,td{text-align:left;padding:9px;border-bottom:1px solid #e2e8ef;vertical-align:top}'
            'img{width:100%;max-width:1100px;height:auto}.scroll{overflow:auto}.note{color:#536477}code{overflow-wrap:anywhere}</style>'
            f'<h1>{html.escape(title)}</h1>{body}</html>')


def _render_index(report: Mapping[str, Any]) -> str:
    source_links = " · ".join(_link(path, name) for name, path in report["sources"].items())
    tables = " · ".join(_link(path, name.replace("_", " ")) for name, path in report["tables"].items())
    sequence = "".join(f'<p>{_link(path, Path(path).name)}</p>' +
                       (f'<img src="{quote(path, safe="/")}" loading="lazy" alt="Sequence measurements">' if path.endswith(".png") else "")
                       for path in report["sequence_figures"].values())
    frames = []
    for frame in report["frames"]:
        figures = " · ".join(_link(path, Path(path).name) for path in frame.get("figures", {}).values())
        data = " · ".join(_link(path, label.replace("_", " ")) for label, path in frame.get("data", {}).items())
        image = next((path for path in frame.get("figures", {}).values() if path.endswith(".png")), None)
        morphology_image = next((path for path in frame.get("figures", {}).values()
                                 if "lamellar_structure" in path and path.endswith(".png")), None)
        note = html.escape(str(frame.get("error") or frame.get("diagnostic") or ""))
        frames.append(f'<details><summary>Frame {frame["frame_index"]}: {html.escape(str(frame.get("frame_id", "")))} — '
                      f'{html.escape(str(frame.get("status", "")))} / {html.escape(str(frame.get("report_status", "")))}</summary>'
                      f'<p>{note}</p><p>{data}</p><p>{figures}</p>' +
                      (f'<img src="{quote(image, safe="/")}" loading="lazy" alt="Observed frame measurements">' if image else "") +
                      (f'<p>Lamellar scene: {html.escape(str(frame.get("lamellar_scene_status", "")))}</p>'
                       f'<img src="{quote(morphology_image, safe="/")}" loading="lazy" alt="Ellipse-derived lamellar schematic">' if morphology_image else "") + '</details>')
    return _page("WingSAXS analysis report", '<p>Observed 2-D measurements and existing fit estimates. '
                 'Open the native data to inspect full detector arrays and fit records.</p>'
                 f'<section><h2>Data</h2><p>{source_links}</p><p>{tables}</p>'
                 '<p class="note">Empty bins and missing frames remain missing. Profile SEM describes within-bin pixel sampling; '
                 'it is not a calibrated measurement uncertainty. Intensity and in-plane moments describe the supplied mask and q window. '
                 'Lamellar periods are conditional on calibrated q and an origin-centred ellipse. Scene dimensions and spatial arrangement '
                 'are the declared drawing settings; directions come from retained observations.</p></section>'
                 f'<section><h2>Sequence</h2>{sequence}</section><section><h2>Frames ({len(frames)})</h2>{"".join(frames)}</section>')


def _content_state(path: Path, verified: dict[Path, tuple[Any, list[Any]]] | None = None) -> list[Any]:
    info = path.stat()
    before = file_version(path, info)
    previous = None if verified is None else verified.get(path)
    if before[-1] is not None and previous is not None and previous[0] == before:
        return previous[1]
    with path.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    if file_version(path, path.stat()) != before:
        raise ValueError(f"File changed while validating report contents: {path}")
    state = [info.st_size, info.st_mtime_ns, digest]
    if verified is not None:
        verified[path] = (before, state)
    return state


def _source_state(folder: Path, prefix: str, verified: dict | None = None) -> dict[str, list[Any]]:
    state: dict[str, list[Any]] = {name: _content_state(path, verified) for name in (
        "frame_summary.csv", "parameters_long.csv", "results.npz", "frame_details.jsonl", "ellipse_fit.jsonl", "ellipse_fit.json", "ridge_points.csv", "provenance.json", "manifest.json")
        if (path := folder / f"{prefix}{name}").is_file()}
    source_manifest = _source_manifest_path(folder, prefix)
    if source_manifest is not None:
        try:
            state[_SOURCE_MANIFEST_STATE_KEY] = [
                source_manifest.is_file(), *_content_state(source_manifest, verified)
            ]
        except OSError:
            state[_SOURCE_MANIFEST_STATE_KEY] = [False, None, None]
    return state


def _manifest_document(folder: Path, prefix: str) -> Mapping[str, Any]:
    path = folder / f"{prefix}manifest.json"
    if not path.is_file():
        return {}
    value = json.loads(path.read_text(encoding="utf-8"))
    return value if isinstance(value, Mapping) else {}


def _source_manifest_path(folder: Path, prefix: str) -> Path | None:
    """Resolve an explicit source-manifest path recorded by the batch export."""

    source = _manifest_document(folder, prefix).get("user_manifest")
    if not isinstance(source, (str, os.PathLike)) or not str(source).strip():
        return None
    path = Path(source).expanduser()
    return path if path.is_absolute() else (Path.cwd() / path).resolve(strict=False)


def _manifest_time_units(folder: Path, prefix: str) -> list[str]:
    manifest = _manifest_document(folder, prefix)

    def time_unit(value: Any) -> str | None:
        if not isinstance(value, Mapping):
            return None
        unit = value.get("time_unit")
        metadata = value.get("metadata", {})
        if unit is None and isinstance(metadata, Mapping):
            unit = metadata.get("time_unit")
        return None if unit is None or not str(unit).strip() else str(unit)

    def frame_rows(value: Any) -> list[Any]:
        if isinstance(value, Mapping):
            for key in ("frames", "frame_manifest", "manifest", "data", "items"):
                rows = value.get(key)
                if isinstance(rows, Sequence) and not isinstance(rows, (str, bytes)):
                    return list(rows)
            # Match the supported path-to-metadata manifest form while leaving
            # common metadata keys available to the caller below.
            rows = []
            for key, item in value.items():
                if key in {"metadata", "time_unit"}:
                    continue
                if isinstance(item, Mapping):
                    row = dict(item)
                    row.setdefault("path", key)
                    rows.append(row)
                else:
                    rows.append({"path": key})
            return rows
        if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
            return list(value)
        return []

    def order_key(value: Any, fallback: int) -> tuple[str, Any]:
        raw = value.get("order") if isinstance(value, Mapping) else None
        if raw is None:
            raw = fallback
        if isinstance(raw, bool):
            return "text", str(raw)
        try:
            numeric = float(raw)
        except (TypeError, ValueError, OverflowError):
            return "text", str(raw)
        return ("number", numeric) if math.isfinite(numeric) else ("text", str(raw))

    output_frames = frame_rows(manifest.get("frames", []))
    source_manifest = manifest.get("user_manifest")
    if isinstance(source_manifest, (str, os.PathLike)):
        source_path = _source_manifest_path(folder, prefix)
        if source_path is not None and source_path.is_file():
            try:
                if source_path.suffix.casefold() == ".csv":
                    with source_path.open(encoding="utf-8-sig", newline="") as handle:
                        source_manifest = list(iter_csv_rows(handle))
                else:
                    source_manifest = json.loads(source_path.read_text(encoding="utf-8-sig"))
            except (OSError, UnicodeError, csv.Error, json.JSONDecodeError):
                source_manifest = None
        else:
            source_manifest = None
    source_frames = frame_rows(source_manifest)
    source_by_order: dict[tuple[str, Any], Mapping[str, Any]] = {}
    for index, frame in enumerate(source_frames):
        if isinstance(frame, Mapping):
            source_by_order.setdefault(order_key(frame, index), frame)

    exported_common = time_unit(manifest)
    source_common = time_unit(source_manifest)
    common = exported_common or source_common
    units: list[str] = []
    for index, frame in enumerate(output_frames):
        output_unit = time_unit(frame)
        source_frame = source_by_order.get(order_key(frame, index))
        source_unit = time_unit(source_frame)
        units.append(output_unit or source_unit or common or "")
    return units


def _build_sample(summary_path: Path, *, force: bool, resume: bool, settings: Mapping[str, Any], progress: Callable[[str], Any] | None, producer: Mapping[str, Any]) -> dict[str, Any]:
    from .lamellar import build_lamellar_scene
    from .lamellar_analysis import analyze_lamellar_morphology
    from .lamellar_export import _scene_arrays, _scene_payload
    from .lamellar_report_figures import render_lamellar_report_frame, render_lamellar_sequence_report
    from .report_figures import render_frame_report, render_sequence_report
    from .report_measurements import measure_frame

    folder = summary_path.parent
    prefix = summary_path.name.removesuffix("frame_summary.csv")
    archive_path = folder / f"{prefix}results.npz"
    if not archive_path.is_file():
        raise FileNotFoundError(f"Native arrays are missing: {archive_path}; finish the batch export first.")
    target = folder / "figures" / f"{prefix}analysis_report"
    # The same invocation reuses a content proof only while a write-sensitive
    # file revision (USN on Windows) stays unchanged. Without that proof each
    # final check streams the bytes again, including same-mtime mutations.
    verified_sources: dict = {}
    state = _source_state(folder, prefix, verified_sources)
    receipt = target / "report_summary.json"
    if target.exists():
        if not (resume or force):
            raise FileExistsError(f"Report already exists: {target}; use --resume or --force.")
        if resume and not force and receipt.is_file():
            old = json.loads(receipt.read_text(encoding="utf-8"))
            if (old.get("source_state") == state and old.get("settings") == settings
                    and old.get("method_version") == _VERSION and old.get("producer_identity") == producer
                    and old.get("receipt_sha256") == _receipt_seal(old)):
                expected = old.get("artifacts", [])
                hashes = old.get("artifact_sha256", {})
                valid = bool(expected) and set(hashes) == set(expected) - {"report_summary.json"}
                for path in expected:
                    relative = Path(path)
                    if relative.is_absolute() or ".." in relative.parts or not (target / relative).is_file():
                        valid = False
                        break
                    if path != "report_summary.json" and _content_state(target / relative)[2] != hashes.get(path):
                        valid = False
                        break
                if valid and _source_state(folder, prefix, verified_sources) == state:
                    return {**old, "operation_status": "reused", "outputs": {"index": str(target / "index.html"), "summary": str(receipt)}}
    tables: dict[str, _Table] = {}
    frames = _read_rows(summary_path)
    with np.load(archive_path, allow_pickle=False) as archive:
        native_metadata = json.loads(str(archive["__metadata__"].item())) if "__metadata__" in archive.files else {}
    missing_indices = [int(index) for index in native_metadata.get("missing_frames", [])]
    expected_count = max([len(frames), *[index + 1 for index in missing_indices]])
    for position in range(len(frames), expected_count):
        frames.append({"frame_index": position, "frame_id": "", "status": "not_processed",
                       "error": "This frame position has no processed record in the native export; resume the batch to measure it."})
    parameters = _plot_parameter_rows(folder / f"{prefix}parameters_long.csv")
    time_units = _manifest_time_units(folder, prefix)
    base_columns = ("frame_index", "frame_id", "time", "time_unit", "status", "q_unit")
    lamellar_base_columns = ("frame_index", "frame_id", "time", "time_unit", "frame_status", "q_unit")
    profile_columns = ("mean", "sum", "std", "sem", "count", "candidate_count", "coverage", "sem_kind")
    with ExitStack() as exit_stack:
        stage = exit_stack.enter_context(
            atomic_stage_dir(target, prefix=".analysis-report-", overwrite=True)
        )
        exit_stack.callback(lambda: [table.close() for table in tables.values()])
        for name, columns in {
            "radial_profiles": (*base_columns, "bin_index", "q_min", "q_max", "q_center", *profile_columns),
            "angular_profiles": (*base_columns, "bin_index", "angle_min_deg", "angle_max_deg", "angle_center_deg", *profile_columns),
            "stored_profile_samples": (*base_columns, "profile", "sample_index", "value", "array_key"),
            "array_catalog": (*base_columns, "role", "array_key", "shape", "dtype"),
            "fit_diagnostics_long": (*base_columns, "field", "value", "value_type"),
            "ellipse_candidates": (*base_columns, "candidate_index", "selected_start_index", "field", "value", "value_type"),
            "normal_profiles": (*base_columns, "profile_index", "point_id", "sample_index", "offset_q", "raw_intensity", "fit_intensity", "residual",
                                "valid", "model", "reason", "snr", "normal_fwhm_q", "localization_sigma_q", "support_fraction", "uncertainty_source"),
            "lamellar_parameters": (*lamellar_base_columns, "branch_id", "parameter", "value", "candidate_value", "unit", "status", "source", "reason"),
            "lamellar_directions": (*lamellar_base_columns, "branch_id", "point_index", "angle_deg", "qx", "qy", "q_radius",
                                    "model_q_radius", "model_period_nm", "model_geometry_status", "model_q_unit", "comparison_q_unit",
                                    "residual_q", "residual_q_unit", "comparison_reason", "observation_kind",
                                    "support_count", "branch_support_count", "coverage", "support", "localization_sigma_q", "normal_fwhm_q",
                                    "branch_id_source", "source_branch_id", "source_branch_id_source", "status", "source", "reason"),
            "lamellar_period_by_angle": (*lamellar_base_columns, "branch_id", "angle_deg", "q_radius", "period_nm", "relative_period",
                                         "status", "geometry_status", "observed_support", "support_count", "period_reason", "source", "reason"),
            "lamellar_radial_peaks": (*lamellar_base_columns, "peak_index", "branch_id", "angle_deg", "q", "q_nm_inv", "status", "source", "reason",
                                     "comparison_branch_id", "model_q_radius", "observed_q", "observed_minus_model_q", "comparison_q_unit",
                                     "comparison_status", "comparison_reason"),
        }.items():
            tables[name] = _Table(stage / f"{name}.csv", columns)
        records = _detail_records(folder, prefix)
        radial: list[Any] = []
        angular: list[Any] = []
        summaries = []
        frame_reports = []
        lamellar_frames = []
        lamellar_parameters = []
        # Units can change between input sources. Each group receives its own
        # q-bin grid and sequence plots, with no conversion inferred here.
        bounds: dict[str, list[float]] = {}
        qx_cache: dict[tuple[int, int], np.ndarray] = {}
        qy_cache: dict[tuple[int, int], np.ndarray] = {}
        mask_cache: dict[tuple[int, int], np.ndarray] = {}
        qmag_cache: dict[tuple[tuple[int, int], tuple[int, int]], np.ndarray] = {}
        bounds_cache: dict[
            tuple[tuple[int, int], tuple[int, int], tuple[int, int] | None],
            tuple[float, float] | None,
        ] = {}
        with np.load(archive_path, allow_pickle=False) as archive:
            zip_obj = getattr(archive, "zip", None)
            groups = _array_groups(archive.files)
            unit_records = _detail_records(folder, prefix)
            for position, _source in enumerate(frames):
                record = next(unit_records, {})
                unit = _q_unit(record)
                keys = groups.get(position, {})
                try:
                    qx_member, qy_member, mask_member = _resolve_coord_member_names(keys)
                    qx_sig = _zip_member_signature(zip_obj, qx_member)
                    qy_sig = _zip_member_signature(zip_obj, qy_member)
                    mask_sig = (
                        _zip_member_signature(zip_obj, mask_member)
                        if mask_member is not None
                        else None
                    )
                    if (
                        zip_obj is not None
                        and qx_sig is not None
                        and qy_sig is not None
                        and (mask_member is None or mask_sig is not None)
                    ):
                        bounds_key = (qx_sig, qy_sig, mask_sig)
                        cached_bound = _bounded_cache_get(bounds_cache, bounds_key)
                        if cached_bound is not _CACHE_MISS:
                            if cached_bound is not None:
                                low, high = cached_bound
                                previous = bounds.get(unit, [low, high])
                                bounds[unit] = [min(low, previous[0]), max(high, previous[1])]
                            continue
                    qx, qy, mask, q_mag, loaded_qx_sig, loaded_qy_sig, loaded_mask_sig = (
                        _load_cached_coordinates(
                            archive,
                            zip_obj,
                            keys,
                            qx_cache=qx_cache,
                            qy_cache=qy_cache,
                            mask_cache=mask_cache,
                            qmag_cache=qmag_cache,
                        )
                    )
                    usable = np.isfinite(q_mag) if mask is None else np.isfinite(q_mag) & mask
                    frame_bound = (
                        (float(q_mag[usable].min()), float(q_mag[usable].max()))
                        if np.any(usable)
                        else None
                    )
                    if loaded_qx_sig is not None and loaded_qy_sig is not None:
                        _bounded_cache_put(
                            bounds_cache,
                            (loaded_qx_sig, loaded_qy_sig, loaded_mask_sig),
                            frame_bound,
                        )
                    if frame_bound is not None:
                        low, high = frame_bound
                        previous = bounds.get(unit, [low, high])
                        bounds[unit] = [min(low, previous[0]), max(high, previous[1])]
                except ValueError:
                    continue
            grids = {unit: np.linspace(low, high if high > low else low + max(abs(low), 1.) * 1e-6, settings["radial_bins"] + 1)
                     for unit, (low, high) in bounds.items()}
            for position, source in enumerate(frames):
                if progress:
                    progress(f"Reporting {folder.name}: frame {position + 1}/{len(frames)}")
                record = next(records, {})
                if record and int(record.get("frame_index", position)) != position:
                    raise ValueError("Stored frame records do not match the batch CSV order; regenerate its export.")
                unit = _q_unit(record)
                metadata = record.get("frame_metadata", {})
                time_unit = source.get("time_unit") or (metadata.get("time_unit") if isinstance(metadata, Mapping) else None)
                if not time_unit and position < len(time_units):
                    time_unit = time_units[position]
                base = {"frame_index": position, "frame_id": source.get("frame_id", ""), "time": _number(source.get("time")),
                        "time_unit": str(time_unit or ""), "status": source.get("status", "unknown"), "q_unit": unit}
                frame_report = {**base, "quality_status": source.get("quality_status"), "diagnostic": source.get("diagnostic"), "error": source.get("error"), "figures": {}}
                tables["fit_diagnostics_long"].write(_diagnostic_rows(base, record))
                tables["ellipse_candidates"].write(_candidate_rows(base, record))
                keys = groups.get(position, {})
                tables["stored_profile_samples"].write(_profile_rows(base, archive, keys, tables["array_catalog"]))
                frame_folder = stage / "frames" / f"frame_{position:04d}"
                frame_folder.mkdir(parents=True)
                _write_json(frame_folder / "fit_details.json", record)
                frame_report["data"] = {"fit_details": (frame_folder / "fit_details.json").relative_to(stage).as_posix()}
                plot_result = _restore_profile_arrays(_result_detail(record), archive, keys)
                morphology_source = _lamellar_source(base, record, plot_result)
                morphology = analyze_lamellar_morphology(morphology_source)
                scene = build_lamellar_scene(morphology_source, settings["lamellar_settings"])
                morphology["scene"] = _scene_payload(scene)
                _write_json(frame_folder / "lamellar_analysis.json", morphology)
                frame_report["data"]["lamellar_analysis"] = (frame_folder / "lamellar_analysis.json").relative_to(stage).as_posix()
                frame_report["lamellar_status"] = morphology.get("status", morphology.get("source_status"))
                frame_report["lamellar_scene_status"] = scene.status
                if len(scene.centers):
                    geometry_path = frame_folder / "lamellar_geometry.npz"
                    np.savez_compressed(geometry_path, **_scene_arrays(scene))
                    frame_report["data"]["lamellar_geometry"] = geometry_path.relative_to(stage).as_posix()
                lamellar_base = {**{key: value for key, value in base.items() if key != "status"}, "frame_status": base["status"]}
                parameter_rows = [{**lamellar_base, **row} for row in morphology["parameter_rows"]]
                lamellar_parameters.extend(parameter_rows)
                tables["lamellar_parameters"].write(parameter_rows)
                tables["lamellar_directions"].write([{**lamellar_base, **row} for row in morphology["observed_directions"]])
                tables["lamellar_period_by_angle"].write([{**lamellar_base, **row} for row in morphology["directional_rows"]])
                tables["lamellar_radial_peaks"].write(_radial_peak_rows(lamellar_base, morphology["observed_radial_peaks"]))
                lamellar_frames.append({**base, "lamellar_analysis": {
                    **{key: morphology.get(key) for key in (
                        "status", "source_status", "source_reason", "ellipse", "parameter_rows")},
                    "observed_direction_summary": _direction_summary(morphology["observed_directions"] or morphology["observed_radial_peaks"])}})
                image = qx = qy = mask = q_mag = model = residual = None
                try:
                    image = _get_array(archive, keys, "image", "data")
                    if image is None:
                        raise ValueError("Stored detector image is missing for this frame; other frames remain available.")
                    qx, qy, mask, q_mag, _, _, _ = _load_cached_coordinates(
                        archive,
                        zip_obj,
                        keys,
                        qx_cache=qx_cache,
                        qy_cache=qy_cache,
                        mask_cache=mask_cache,
                        qmag_cache=qmag_cache,
                    )
                    intensity_mode = _result_intensity_mode(record)
                    measurement = measure_frame(
                        image,
                        qx,
                        qy,
                        valid_mask=mask,
                        q_unit=unit,
                        q_edges=grids.get(unit),
                        radial_bins=settings["radial_bins"],
                        angular_bins=settings["angular_bins"],
                        q_mag=q_mag,
                        intensity_mode=intensity_mode,
                    )
                    plot_record = {**record, "result": plot_result}
                    tables["normal_profiles"].write(_normal_profile_rows(base, plot_result))
                    ridges = plot_result.get("ridges", [])
                    observed_points = [point for point in ridges if isinstance(point, Mapping)
                                       and point.get("valid", True) and point.get("accepted", True)
                                       and _number(point.get("qx")) is not None and _number(point.get("qy")) is not None]
                    if observed_points:
                        measurement["measured_ridge_qx"] = np.asarray([point["qx"] for point in observed_points])
                        measurement["measured_ridge_qy"] = np.asarray([point["qy"] for point in observed_points])
                    stored_physics = _stored_saxs_physics_fields(record, intensity_mode=intensity_mode)
                    summary = {**base, **measurement["summary"], **stored_physics}
                    if intensity_mode == "raw":
                        summary["q_win_invariant"] = None
                    measurement["summary"] = summary
                    summaries.append(summary)
                    tables["radial_profiles"].write([{**base, **row} for row in measurement["radial_rows"]])
                    tables["angular_profiles"].write([{**base, **row} for row in measurement["angular_rows"]])
                    radial.append(_compact_profile(measurement["radial_rows"], radial=True))
                    angular.append(_compact_profile(measurement["angular_rows"], radial=False))
                    np.savez_compressed(frame_folder / "polar_measurements.npz", **measurement["polar"])
                    _write_json(frame_folder / "measurements.json", summary)
                    from .export import export_radial_1d_csv

                    record_result = record.get("result") if isinstance(record, Mapping) else None
                    record_meta = (
                        record_result.get("metadata")
                        if isinstance(record_result, Mapping)
                        and isinstance(record_result.get("metadata"), Mapping)
                        else {}
                    )
                    record_phys = (
                        record_result.get("saxs_physics")
                        if isinstance(record_result, Mapping)
                        and isinstance(record_result.get("saxs_physics"), Mapping)
                        else {}
                    )
                    src_i_unit = record_phys.get("source_intensity_unit") or record_meta.get(
                        "source_intensity_unit"
                    )
                    deferred_corr = record_phys.get("deferred_2d_corrections") or record_meta.get(
                        "deferred_2d_corrections"
                    )
                    radial_1d_meta: dict[str, Any] = {"frame_index": position}
                    if deferred_corr:
                        radial_1d_meta["deferred_2d_corrections"] = list(deferred_corr)
                    radial_1d_path = frame_folder / "radial_1d.csv"
                    export_radial_1d_csv(
                        radial_1d_path,
                        [row["q_center"] for row in measurement["radial_rows"]],
                        [row["mean"] for row in measurement["radial_rows"]],
                        sigma=[row["sem"] for row in measurement["radial_rows"]],
                        q_unit=unit,
                        intensity_mode=intensity_mode,
                        intensity_unit=str(src_i_unit) if src_i_unit else None,
                        uncertainty_kind="pixel_sampling_sem",
                        count=[row["count"] for row in measurement["radial_rows"]],
                        coverage=[row["coverage"] for row in measurement["radial_rows"]],
                        frame_id=str(base.get("frame_id", "")) or None,
                        metadata=radial_1d_meta,
                        include_diagnostics=True,
                        drop_empty=True,
                        force=True,
                    )
                    frame_report["data"].update(
                        {
                            "measurements": (frame_folder / "measurements.json").relative_to(stage).as_posix(),
                            "polar_arrays": (frame_folder / "polar_measurements.npz").relative_to(stage).as_posix(),
                            "radial_1d_csv": radial_1d_path.relative_to(stage).as_posix(),
                        }
                    )
                    model = _get_array(archive, keys, "full2d__model_image", "full2d__model")
                    residual = _get_array(archive, keys, "full2d__residual_image", "full2d__residual")
                    frame_render_kwargs: dict[str, Any] = {}
                    if settings.get("journal_style") is not None:
                        frame_render_kwargs["journal_style"] = settings["journal_style"]
                    figure_paths = render_frame_report(frame_folder, image=image, qx=qx, qy=qy, valid_mask=mask, q_unit=unit,
                                                       measurement=measurement, fit_record=plot_record, model=model, residual=residual,
                                                       title=f"Frame {position}: {base['frame_id']}", formats=settings["formats"], dpi=settings["dpi"],
                                                       **frame_render_kwargs)
                    frame_report["figures"] = {key: path.relative_to(stage).as_posix() for key, path in figure_paths.items()}
                    frame_report["report_status"] = "completed"
                except (ValueError, TypeError, FloatingPointError) as exc:
                    if len(summaries) == position:
                        summaries.append(base)
                        radial.append([])
                        angular.append([])
                    frame_report["report_status"] = "incomplete"
                    frame_report["error"] = str(exc)
                frame_report["lamellar_report_status"] = "unavailable"
                if morphology["directional_rows"] or morphology["observed_directions"] or morphology["observed_radial_peaks"] or len(scene.centers):
                    try:
                        morphology_figures = render_lamellar_report_frame(frame_folder, analysis=morphology, scene=scene,
                            observed=image, qx=qx, qy=qy, valid_mask=mask, title=f"Frame {position}: {base['frame_id']}",
                            formats=settings["formats"], dpi=settings["dpi"])
                        frame_report["figures"].update({key: path.relative_to(stage).as_posix() for key, path in morphology_figures.items()})
                        frame_report["lamellar_report_status"] = "completed"
                    except (ValueError, TypeError, FloatingPointError) as exc:
                        frame_report["lamellar_report_status"] = "incomplete"
                        frame_report["lamellar_error"] = str(exc)
                frame_reports.append(frame_report)
                del image, qx, qy, mask, q_mag, model, residual
                if (position + 1) % 10 == 0:
                    gc.collect()
        qx_cache.clear()
        qy_cache.clear()
        mask_cache.clear()
        qmag_cache.clear()
        bounds_cache.clear()
        gc.collect()
        for table in tables.values():
            table.close()
        sequence_folder = stage / "sequence"
        sequence_folder.mkdir()
        seq_render_kwargs: dict[str, Any] = {}
        if settings.get("journal_style") is not None:
            seq_render_kwargs["journal_style"] = settings["journal_style"]
        figures = render_sequence_report(sequence_folder, summaries=summaries, radial_profiles=radial,
                                         angular_profiles=angular, parameter_rows=parameters, formats=settings["formats"], dpi=settings["dpi"],
                                         **seq_render_kwargs)
        figures.update(render_lamellar_sequence_report(sequence_folder, frames=lamellar_frames,
            formats=settings["formats"], dpi=settings["dpi"]))
        summary_columns = list(dict.fromkeys(key for row in summaries for key in row)) or list(base_columns)
        with _Table(stage / "frame_measurements.csv", summary_columns) as table:
            table.write(summaries)
        trends = _parameter_trends(parameters)
        with _Table(stage / "parameter_changes.csv", list(trends[0]) if trends else ("parameter", "unit", "n_records", "n_finite")) as table:
            table.write(trends)
        lamellar_changes = _lamellar_trends(lamellar_parameters)
        with _Table(stage / "lamellar_changes.csv", list(lamellar_changes[0]) if lamellar_changes else
                    ("branch_id", "parameter", "unit", "value_field", "n_records", "n_finite")) as table:
            table.write(lamellar_changes)
        report = {"schema_version": SCHEMA, "method_version": _VERSION, "operation_status": "completed", "settings": dict(settings),
                  "producer_identity": producer,
                  "source_state": state, "frames": frame_reports,
                  "native_array_status": {key: value for key, value in native_metadata.items() if key != "arrays"},
                  "counts": {"frames": len(frames), "reported": sum(row["report_status"] == "completed" for row in frame_reports),
                             "incomplete": sum(row["report_status"] != "completed" for row in frame_reports),
                             "lamellar_scenes": sum(row["lamellar_scene_status"] not in {"unavailable", "stale"} for row in frame_reports),
                             "lamellar_incomplete": sum(row["lamellar_report_status"] == "incomplete" for row in frame_reports),
                             "warning_frames": sum(row.get("status") not in {"ok", "success", "recovered"} or str(row.get("quality_status", "")).upper() in {"WARN", "WARNING", "FAIL", "FAILED"} for row in frame_reports)},
                  "sources": {name: f"../../{prefix}{name}" for name in state
                              if name != _SOURCE_MANIFEST_STATE_KEY},
                  "tables": {name: table.path.name for name, table in tables.items()} | {"frame_measurements": "frame_measurements.csv", "parameter_changes": "parameter_changes.csv", "lamellar_changes": "lamellar_changes.csv"},
                  "sequence_figures": {key: path.relative_to(stage).as_posix() for key, path in figures.items()}}
        report["exit_code"] = 1 if report["counts"]["incomplete"] or report["counts"]["lamellar_incomplete"] or report["counts"]["warning_frames"] or not frames else 0
        report["status"] = "ready_with_warnings" if report["exit_code"] else "ready"
        (stage / "index.html").write_text(_render_index(report), encoding="utf-8")
        _write_json(stage / "README.json", {"profile_sem": "Within-bin sample standard deviation / sqrt(pixel count); detector correlations and calibration uncertainty are not included.",
                                           "mask": "Stored analysis usable-pixel mask; q-window, excluded pixels and ROI are retained.",
                                           "moments": "Descriptive nonnegative-intensity-weighted in-plane moments, conditional on mask and q window.",
                                           "native_arrays": "array_catalog.csv maps frame identity to unchanged results.npz keys.",
                                           "fit_details": "Existing fit records and candidates; reporting does not refit or run full2d.",
                                           "lamellar_analysis": "Ellipse-derived apparent periods and observed q-directions; these do not uniquely identify a microscopic structure.",
                                           "lamellar_geometry": "Deterministic scene arrays use the declared layer dimensions, stack counts and drawing assumptions; those dimensions are not fitted measurements."})
        report["artifacts"] = sorted(path.relative_to(stage).as_posix() for path in stage.rglob("*") if path.is_file()) + ["report_summary.json"]
        report["artifact_sha256"] = {path: _content_state(stage / path)[2] for path in report["artifacts"]
                                    if path != "report_summary.json"}
        report["receipt_sha256"] = _receipt_seal(report)
        _write_json(stage / "report_summary.json", report)
        if _source_state(folder, prefix, verified_sources) != state:
            raise ValueError("Batch outputs changed during reporting; finish the export then retry report --resume.")
    return {**report, "outputs": {"index": str(target / "index.html"), "summary": str(target / "report_summary.json")}}


def build_analysis_report(output_dir: str | os.PathLike[str], *, prefix: str = "", force: bool = False, resume: bool = False,
                                 radial_bins: int = 128, angular_bins: int = 72, formats: Sequence[str] = ("png", "svg", "pdf"),
                                 dpi: int = 180, lamellar_settings: Mapping[str, Any] | LamellarSettings | None = None,
                                 progress: Callable[[str], Any] | None = None,
                                 journal_style: str | None = None) -> dict[str, Any]:
    """Report one batch or all sample batches under a parent output directory."""
    from .lamellar_models import LamellarSettings

    normalized_journal_style: str | None = None
    if journal_style is not None:
        from .journal_style import get_journal_preset

        normalized_journal_style = get_journal_preset(journal_style).name

    defaults = LamellarSettings(mode="multi", period_source="ellipse").to_dict()
    if lamellar_settings is not None:
        # A supplied partial mapping inherits the report's period source and
        # organization; the standard class validates the resulting settings.
        if isinstance(lamellar_settings, Mapping):
            raw = lamellar_settings
            for name in ("lamellar", "lamellar_settings", "settings"):
                if isinstance(raw.get(name), Mapping):
                    raw = raw[name]
                    break
            unknown = sorted(str(name) for name in raw if name not in defaults)
            if unknown:
                raise ValueError("Unknown lamellar settings: " + ", ".join(unknown))
            defaults = LamellarSettings.from_mapping({**defaults, **raw}).to_dict()
        else:
            defaults = LamellarSettings.from_mapping(lamellar_settings).to_dict()
    for name, value in (("radial_bins", radial_bins), ("angular_bins", angular_bins)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 2:
            raise ValueError(f"{name} must be an integer >= 2")
    if radial_bins * angular_bins > 1_000_000:
        raise ValueError("radial_bins * angular_bins must be <= 1000000; choose fewer report bins.")
    if isinstance(dpi, bool) or not isinstance(dpi, int) or dpi < 1:
        raise ValueError("dpi must be a positive integer")
    formats = list(dict.fromkeys(str(value).lower() for value in formats))
    if not formats or any(value not in {"png", "svg", "pdf", "tiff"} for value in formats):
        raise ValueError("formats must contain png, svg, pdf or tiff")
    if prefix and (Path(prefix).name != prefix or "/" in prefix or "\\" in prefix):
        raise ValueError("prefix must be a file-name prefix without directory separators")
    root = Path(output_dir).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Batch output directory does not exist: {root}")
    settings: dict[str, Any] = {"radial_bins": radial_bins, "angular_bins": angular_bins, "formats": formats, "dpi": dpi,
                                "lamellar_settings": defaults}
    if normalized_journal_style is not None:
        settings["journal_style"] = normalized_journal_style
    from .output_lock import output_lock

    with output_lock(root):
        return _build_reports(root, prefix=prefix, force=force, resume=resume, settings=settings, progress=progress)


def _build_reports(root: Path, *, prefix: str, force: bool, resume: bool,
                   settings: Mapping[str, Any], progress: Callable[[str], Any] | None) -> dict[str, Any]:
    if prefix:
        allowed_names = {f"{prefix}frame_summary.csv"}
        if not prefix.endswith(("_", "-")):
            allowed_names.add(f"{prefix}_frame_summary.csv")
        summaries = sorted(
            path
            for path in root.rglob("*frame_summary.csv")
            if path.name in allowed_names
            and not any(part.startswith(".") or part == "figures" for part in path.relative_to(root).parts)
        )
    else:
        summaries = sorted(
            path
            for path in root.rglob("*frame_summary.csv")
            if not any(part.startswith(".") or part == "figures" for part in path.relative_to(root).parts)
        )
    if not summaries:
        raise FileNotFoundError(f"No frame_summary.csv batch exports found under {root}")
    if len(summaries) > 1 and not (force or resume):
        collection_targets = [
            root / "analysis_reports.html",
            root / "analysis_report_summary.json",
            root / "collection_parameters.csv",
            root / "collection_measurements.csv",
            root / "collection_lamellar_parameters.csv",
        ]
        if settings.get("journal_style") is not None:
            collection_targets.append(root / "comparison_report")
        existing = [path for path in collection_targets if path.exists()]
        if existing:
            names = ", ".join(str(path) for path in existing)
            raise FileExistsError(f"Collection report output(s) already exist; pass force=True or resume=True: {names}")
    producer = producer_identity(presentation=True)
    reports = [_build_sample(path, force=force, resume=resume, settings=settings, progress=progress, producer=producer) for path in summaries]
    if len(reports) == 1:
        return reports[0]
    collection = root / "analysis_reports.html"
    collection_tables = {}
    for table_name, source_name in (("collection_parameters", "parameters_long.csv"), ("collection_measurements", "frame_measurements.csv"),
                                    ("collection_lamellar_parameters", "lamellar_parameters.csv")):
        sources = []
        columns = ["sample", "export_prefix"]
        for path, report in zip(summaries, reports, strict=True):
            sample = str(path.parent.relative_to(root))
            sample_prefix = path.name.removesuffix("frame_summary.csv")
            source = path.parent / f"{sample_prefix}{source_name}" if table_name == "collection_parameters" else Path(report["outputs"]["summary"]).parent / source_name
            if source.is_file():
                sources.append((sample, sample_prefix, source))
                with source.open(encoding="utf-8-sig", newline="") as handle:
                    columns.extend(name for name in csv.DictReader(handle).fieldnames or () if name not in columns)
        destination = root / f"{table_name}.csv"
        # Reuse byte-identical tables without changing their timestamps.
        with tempfile.TemporaryDirectory(prefix=".collection-report-", dir=root) as temporary:
            candidate = Path(temporary) / destination.name
            with _Table(candidate, columns) as table:
                for sample, sample_prefix, source in sources:
                    with source.open(encoding="utf-8-sig", newline="") as handle:
                        table.write({"sample": sample, "export_prefix": sample_prefix, **row} for row in iter_csv_rows(handle))
            if not _same_contents(candidate, destination):
                os.replace(candidate, destination)
        collection_tables[table_name] = destination.name

    comparison_summary: dict[str, Any] | None = None
    comparison_section = ""
    if settings.get("journal_style") is not None:
        from .comparison_report import build_comparison_report

        sample_entries = []
        for path, report in zip(summaries, reports, strict=True):
            sample_entries.append({
                "sample": str(path.parent.relative_to(root)),
                "export_prefix": path.name.removesuffix("frame_summary.csv"),
                "report_dir": str(Path(report["outputs"]["summary"]).parent),
                "batch_dir": str(path.parent),
            })
        comparison_dir = root / "comparison_report"
        comparison_summary = build_comparison_report(
            sample_entries,
            comparison_dir,
            journal_style=str(settings["journal_style"]),
            formats=settings["formats"],
            dpi=settings["dpi"],
            force=bool(force or resume),
        )
        comp_html_rel = os.path.relpath(comparison_summary["outputs"]["html"], root).replace(os.sep, "/")
        comp_ep_rel = os.path.relpath(comparison_summary["outputs"]["endpoint_summary_csv"], root).replace(os.sep, "/")
        comp_evo_rel = os.path.relpath(comparison_summary["outputs"]["evolution_long_csv"], root).replace(os.sep, "/")
        comparison_section = (
            "<section><h2>Cross-Sample Comparison</h2><p>"
            + " · ".join((
                _link(comp_html_rel, "Open comparison report"),
                _link(comp_ep_rel, "cross sample endpoint summary"),
                _link(comp_evo_rel, "cross sample evolution long"),
            ))
            + "</p></section>"
        )

    body = "".join(f'<section><h2>{html.escape(str(path.parent.relative_to(root)))}</h2><p>'
                   f'{_link(os.path.relpath(report["outputs"]["index"], root).replace(os.sep, "/"), "Open data and figures")}</p>'
                   f'<p>{report["counts"]["reported"]}/{report["counts"]["frames"]} frames reported</p></section>'
                   for path, report in zip(summaries, reports, strict=True))
    table_links = " · ".join(_link(path, label.replace("_", " ")) for label, path in collection_tables.items())
    document = _page("WingSAXS sample reports", f'<section><h2>All samples</h2><p>{table_links}</p></section>' + comparison_section + body)
    if not collection.exists() or collection.read_text(encoding="utf-8") != document:
        write_text_atomic(collection, document)
    combined_outputs = {
        "index": str(collection),
        "summary": str(root / "analysis_report_summary.json"),
        **{key: str(root / value) for key, value in collection_tables.items()},
    }
    if comparison_summary is not None:
        combined_outputs["comparison_index"] = comparison_summary["outputs"]["html"]
        combined_outputs["comparison_endpoint_summary"] = comparison_summary["outputs"]["endpoint_summary_csv"]
        combined_outputs["comparison_evolution_long"] = comparison_summary["outputs"]["evolution_long_csv"]
    combined: dict[str, Any] = {
            "schema_version": SCHEMA, "status": "ready_with_warnings" if any(report["exit_code"] for report in reports) else "ready",
            "operation_status": "completed", "exit_code": int(any(report["exit_code"] for report in reports)),
            "counts": {"samples": len(reports), **{key: sum(report["counts"][key] for report in reports) for key in ("frames", "reported", "incomplete", "warning_frames", "lamellar_scenes", "lamellar_incomplete")}},
            "samples": [{"sample": str(path.parent.relative_to(root)), "counts": report["counts"], "outputs": report["outputs"]} for path, report in zip(summaries, reports, strict=True)],
            "outputs": combined_outputs}
    if comparison_summary is not None:
        combined["comparison_report"] = comparison_summary
    summary = root / "analysis_report_summary.json"
    text = json.dumps(json_safe(combined), ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if not summary.exists() or summary.read_text(encoding="utf-8") != text:
        write_text_atomic(summary, text)
    return combined


__all__ = ["build_analysis_report"]
