"""Application service used by the Qt workbench.

The service is deliberately free of Qt.  It is the narrow seam between the
detector/geometry/measurement engines and the interactive workbench, so the
same preview, refinement and batch operations can be exercised from tests or
from another front end.  Values crossing this seam use the public UI spelling
(``theta_deg`` and ``lobe_angle_deg``); conversion to the core radian model is
kept here and is never hidden in a widget.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from copy import deepcopy
import inspect
import os
from pathlib import Path
import re
import threading
from typing import Any

import numpy as np

from .batch import _warm_start_seed, run_batch
from .cancellation import AnalysisCancelled
from .geometry import build_geometry
from .intensity import (
    DEFAULT_PARAMETERS,
    default_intensity_parameters,
    double_ellipse_intensity,
    fit_intensity_model,
    parameter_values,
)
from .io import LoadedImage, load_image as read_image
from .observables import measure_observables
from .parameters import ParameterSet, ParameterSpec
from .validation import (
    AnalysisDomain,
    AnalysisDomainError,
    build_analysis_domain,
    normalise_q_arrays,
    validate_q_coordinates,
)
from .settings import (
    canonical_q_unit,
    deep_merge_mapping,
    infer_q_unit_from_keys,
)
from .analysis_config import (
    DEFAULT_ANALYSIS_SETTINGS,
    ellipse_parameter_specs as _ellipse_parameter_specs,
    normalize_ellipse_settings as _ellipse_settings,
    validate_analysis_settings as _validated_analysis_settings,
)
from .serialization import json_safe as _canonical_json_safe
from .butterfly_quality import classify_ellipse_publication, ellipse_candidate_is_limited

DEFAULT_MEASUREMENT_SETTINGS = DEFAULT_ANALYSIS_SETTINGS


SERVICE_FLAGS = (
    "apparent_geometry_only",
    "nonunique_inverse_problem",
    "empirical_model_only",
)


def _call_supported(function: Any, *args: Any, **kwargs: Any) -> Any:
    """Signature-filter one compatibility call without retrying body errors."""

    try:
        signature = inspect.signature(function)
    except (TypeError, ValueError):
        return function(*args, **kwargs)
    parameters = signature.parameters
    if any(item.kind == inspect.Parameter.VAR_KEYWORD for item in parameters.values()):
        return function(*args, **kwargs)
    accepted = {
        name: value
        for name, value in kwargs.items()
        if name in parameters
        and parameters[name].kind != inspect.Parameter.POSITIONAL_ONLY
    }
    return function(*args, **accepted)


# These are the workbench-facing controls for the quantitative measurement
# chain.  ``None`` is the serializable representation of an ``Auto`` q bound;
# ``max_pixels=0`` deliberately means all pixels and is normalized to
# ``None`` only at the intensity-fitting seam.
def _finite_or_none(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if np.isfinite(number) else None


def _as_public_scalar(value: Any) -> Any:
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, (int, str, bool)) or value is None:
        return value
    return value


def _json_safe(value: Any) -> Any:
    """Return a JSON-safe value, converting non-finite numbers to ``None``."""
    return _canonical_json_safe(value)


def _fit_audit(value: Any) -> dict[str, Any]:
    """Expose optimizer selection diagnostics without embedding detector arrays."""

    if value is None:
        return {}
    names = (
        "sample_cost",
        "full_cost",
        "selection_objective",
        "candidate_solutions",
        "selected_start_index",
        "multistart_count",
    )
    return {
        name: _json_safe(_read(value, (name,), None))
        for name in names
        if _read(value, (name,), None) is not None
    }


_Q_PARAMETER_NAMES = frozenset(
    {
        "a",
        "b",
        "q",
        "background_width",
        "radial_gamma",
        "radial_sigma",
        "ridge_width",
        "spacing",
        "lamellar_spacing",
    }
)


def _arc_side_summary(result: Mapping[str, Any] | None) -> str | None:
    """Compact observed-side count, e.g. ``3/4``, from butterfly evidence."""

    if not isinstance(result, Mapping):
        return None
    sources: list[Any] = [result.get("butterfly"), result.get("ellipse_fit")]
    observables = result.get("observables")
    if isinstance(observables, Mapping):
        sources.extend((observables.get("butterfly"), observables.get("ellipse")))
    for source in sources:
        if not isinstance(source, Mapping):
            continue
        quality = source.get("quality")
        metrics = quality.get("metrics") if isinstance(quality, Mapping) else source.get("metrics")
        counts = metrics.get("side_counts") if isinstance(metrics, Mapping) else None
        if isinstance(counts, Mapping) and counts:
            present = sum(
                1
                for value in counts.values()
                if isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0
            )
            return f"{present}/4"
    return None


_ENGINEERING_QUALITY_FLAGS = {
    "axis_ratio_at_bound",
    "annular_outer_window_truncated",
    "parameter_at_explicit_bound",
    "major_axis_exceeds_observed_extent",
    "minor_axis_not_resolved_against_localization",
    "axis_ratio_collapsed_to_line",
    "insufficient_occupied_sides",
}


def _batch_record_flags(result: Mapping[str, Any] | None, metrics: Any) -> list[str]:
    """Keep bound/quality flags on the compact batch row, not only nested fits."""

    tokens: list[str] = []
    metric_flags = _read(metrics, ("flags",), []) if isinstance(metrics, Mapping) else []
    if isinstance(metric_flags, str):
        tokens.extend(part.strip() for part in metric_flags.split(",") if part.strip())
    elif metric_flags:
        tokens.extend(str(item) for item in metric_flags if item)
    if isinstance(result, Mapping):
        tokens.extend(str(item) for item in (result.get("flags") or ()) if item)
        sources = [
            result.get("ellipse_fit"),
            result.get("butterfly"),
        ]
        butterfly = result.get("butterfly")
        if isinstance(butterfly, Mapping):
            sources.append(butterfly.get("candidate_fit"))
            quality = butterfly.get("quality")
            if isinstance(quality, Mapping):
                quality_flags = quality.get("flags") or ()
                if isinstance(quality_flags, str):
                    quality_flags = [part.strip() for part in quality_flags.split(",") if part.strip()]
                tokens.extend(
                    str(item)
                    for item in quality_flags
                    if str(item) in _ENGINEERING_QUALITY_FLAGS
                )
        for source in sources:
            if not isinstance(source, Mapping):
                continue
            nested = source.get("flags")
            if isinstance(nested, str):
                tokens.extend(part.strip() for part in nested.split(",") if part.strip())
            elif nested:
                tokens.extend(str(item) for item in nested if item)
            bound_flags = source.get("bound_flags", source.get("bound_status"))
            if isinstance(bound_flags, Mapping):
                if bound_flags.get("axis_ratio"):
                    tokens.append("axis_ratio_at_bound")
                if any(value is True for value in bound_flags.values()):
                    tokens.append("parameter_at_explicit_bound")
    return sorted(set(tokens))


def _stash_unpublished_periods(
    geometry_parameters: dict[str, Any],
    *,
    butterfly: Any = None,
    ellipse: Any = None,
    candidate: Any = None,
    allow_candidates: bool = True,
) -> None:
    """Keep interior-ellipse Ln/Lz as candidates when they are not publishable."""

    quantitative = {}
    if isinstance(butterfly, Mapping):
        quantitative = butterfly.get("quantitative_parameters") or {}
    if not isinstance(quantitative, Mapping) and isinstance(ellipse, Mapping):
        quantitative = ellipse.get("quantitative_parameters") or {}
    published_b = quantitative.get("b") if isinstance(quantitative, Mapping) else None
    bound_flags = ellipse.get("bound_flags") if isinstance(ellipse, Mapping) else {}
    if isinstance(candidate, Mapping) and candidate.get("bound_flags"):
        bound_flags = candidate.get("bound_flags")
    if (allow_candidates and isinstance(published_b, Mapping)
            and published_b.get("status") == "available"
            and published_b.get("value") is not None):
        return
    ln_candidate = geometry_parameters.get("Ln_from_minor_axis_nm")
    lz_candidate = geometry_parameters.get("Lz_from_draw_axis_nm")
    l_major_candidate = geometry_parameters.get("L_from_major_axis_nm")
    for name in (
        "Ln_from_minor_axis_nm",
        "Lz_from_draw_axis_nm",
        "L_from_major_axis_nm",
        "L_N",
        "L_z",
    ):
        geometry_parameters.pop(name, None)
    at_bound = isinstance(bound_flags, Mapping) and bound_flags.get("axis_ratio")
    if at_bound or not allow_candidates:
        return
    if ln_candidate is not None:
        geometry_parameters["Ln_candidate_from_minor_axis_nm"] = ln_candidate
    if lz_candidate is not None:
        geometry_parameters["Lz_candidate_from_draw_axis_nm"] = lz_candidate
    if l_major_candidate is not None:
        geometry_parameters["L_candidate_from_major_axis_nm"] = l_major_candidate


def _withhold_unpublished_shape_parameters(geometry_parameters: dict[str, Any]) -> None:
    """Keep ring-only and unidentified ellipse shapes out of public geometry."""

    geometry_parameters["a"] = None
    geometry_parameters["b"] = None
    geometry_parameters["axis_ratio"] = None
    geometry_parameters["theta_deg"] = None
    for alias in (
        "theta", "angle_deg", "ellipse_axis_tilt_deg", "semi_major",
        "semi_minor", "axes_ratio", "ellipticity", "eccentricity",
    ):
        geometry_parameters.pop(alias, None)


def _candidate_geometry_parameters(ellipse: Any, candidate: Any) -> dict[str, float]:
    """Retain finite optimizer values separately from the measurement summary."""

    values: dict[str, float] = {}
    for source in (ellipse, candidate):
        if not isinstance(source, Mapping):
            continue
        parameters = source.get("parameters", source.get("parameter_values", {}))
        for name in (
            "a", "b", "axis_ratio", "theta_deg", "center_qx", "center_qy",
            "Ln_from_minor_axis_nm", "Lz_from_draw_axis_nm", "L_from_major_axis_nm",
        ):
            raw = source.get(name)
            if raw is None and isinstance(parameters, Mapping):
                raw = parameters.get(name)
            try:
                value = float(raw)
            except (ValueError, TypeError):
                continue
            if np.isfinite(value):
                values[name] = value
    return values


def _copy_candidate_radial_comparison(
    geometry_parameters: dict[str, Any], candidate: Any
) -> Any:
    """Copy scalar radial-vs-arc details and return their q unit."""

    if not isinstance(candidate, Mapping):
        return None
    parameters = candidate.get("parameters")
    for name in ("observed_arc_q_median", "radial_hint_q"):
        if isinstance(parameters, Mapping) and name in parameters:
            geometry_parameters[name] = deepcopy(parameters[name])
        elif name in candidate:
            geometry_parameters[name] = deepcopy(candidate[name])
    for name in (
        "radial_hint_selection_status",
        "radial_hint_reason",
        "observed_arc_q_source",
    ):
        if name in candidate:
            geometry_parameters[name] = deepcopy(candidate[name])
    comparison = candidate.get("radial_arc_comparison")
    if isinstance(comparison, Mapping) and "q_unit" in comparison:
        return comparison["q_unit"]
    return candidate.get("q_unit")


def _ring_only_butterfly_shape(ellipse: Any, candidate: Any, butterfly: Any) -> bool:
    """Withhold quantitative shape fields for rings, failed or limited candidates."""

    ellipse = ellipse if isinstance(ellipse, Mapping) else {}
    candidate = candidate if isinstance(candidate, Mapping) else {}
    butterfly = butterfly if isinstance(butterfly, Mapping) else {}
    quality = butterfly.get("quality")
    quality = quality if isinstance(quality, Mapping) else {}
    for source in (ellipse, candidate):
        status = str(source.get("status", source.get("solver_status", ""))).lower()
        if source.get("success") is False or status in {
            "fail", "failed", "error", "invalid", "unconverged",
        }:
            return True
    flags = []
    for source in (ellipse, candidate, quality):
        raw = source.get("flags") or ()
        if isinstance(raw, str):
            flags.extend(part.strip() for part in raw.split(",") if part.strip())
        else:
            flags.extend(str(flag) for flag in raw if flag)
    for source in (ellipse, candidate):
        bounds = source.get("bound_flags", source.get("bound_status"))
        if isinstance(bounds, Mapping):
            if bounds.get("axis_ratio"):
                flags.append("axis_ratio_at_bound")
            if any(value is True for value in bounds.values()):
                flags.append("parameter_at_explicit_bound")
    ratio = candidate.get("axis_ratio")
    if ratio is None:
        ratio = ellipse.get("axis_ratio")
    return (
        classify_ellipse_publication(
            quality_status=quality.get("status"), axis_ratio=ratio, flags=flags,
        ) in {"ring", "fail"}
        or ellipse_candidate_is_limited(flags)
    )


def _ellipse_kind_for_record(result: Mapping[str, Any] | None) -> str:
    payload = result if isinstance(result, Mapping) else {}
    geometry = payload.get("geometry_parameters")
    if not isinstance(geometry, Mapping):
        geometry = {}
    candidate_geometry = payload.get("candidate_geometry_parameters")
    if not isinstance(candidate_geometry, Mapping):
        candidate_geometry = {}
    candidate = geometry.get("axis_ratio")
    if candidate is None:
        candidate = candidate_geometry.get("axis_ratio")
    if candidate is None:
        butterfly = payload.get("butterfly")
        candidate = _read(_read(butterfly, ("candidate_fit",), {}), ("axis_ratio",), None)
    quality = _read(_read(payload.get("butterfly"), ("quality",), {}), ("status",), None)
    if quality is None:
        quality = payload.get("quality_status")
    return classify_ellipse_publication(
        quality_status=quality,
        axis_ratio=candidate,
        flags=_batch_record_flags(payload, payload.get("metrics")),
    )


def _q_unit(qmap: Any) -> str:
    """Read the declared q unit from either a map or its metadata."""

    unit = _read(qmap, ("q_unit", "unit"), None) if qmap is not None else None
    if unit is None:
        metadata = _read(qmap, ("metadata",), {}) if qmap is not None else {}
        unit = _read(metadata, ("q_unit", "unit"), None)
    return str(unit or "unknown")


def _display_q_unit(qmap: Any) -> str:
    """Return an honest editable-table unit for the supplied q map.

    ``a``/``b`` and radial widths are in the same coordinate system as the q
    map.  A bare q array is not evidence of a physical calibration, so it must
    never inherit the historical ``nm⁻¹`` display default.
    """

    normalized = canonical_q_unit(_q_unit(qmap)).strip().lower().replace(" ", "")
    if normalized in {"pixel-q", "pixel_q", "pixelq", "pixel"}:
        return "pixel-q"
    if normalized in {"1/nm", "nm^-1", "nm^−1", "nm−1", "nm-1", "nm⁻¹"}:
        return "nm⁻¹"
    if normalized in {
        "1/a",
        "a^-1",
        "a−1",
        "a-1",
        "angstrom^-1",
        "å^-1",
        "å^−1",
        "å−1",
        "å⁻¹",
    }:
        return "Å⁻¹"
    return "unknown"


def _normalise_service_qmap(qmap: Any, shape: tuple[int, int]) -> Any:
    """Canonicalize explicit service q arrays without changing mask metadata."""

    if not isinstance(qmap, Mapping):
        return qmap
    qx = _read(qmap, ("qx", "qx_nm_inv", "q_x"), None)
    qy = _read(qmap, ("qy", "qy_nm_inv", "q_y"), None)
    radial = _read(qmap, ("q", "q_nm_inv", "radius", "q_abs", "q_map"), None)
    if (qx is None) != (qy is None):
        raise ValueError("qmap must provide qx and qy together")
    if qx is None:
        if radial is not None:
            raise ValueError("2D analysis cannot use q alone; qmap must provide qx and qy")
        return qmap
    qx_array = np.asarray(qx, dtype=float)
    qy_array = np.asarray(qy, dtype=float)
    if qx_array.shape != shape or qy_array.shape != shape:
        raise ValueError(f"qmap shape must match image shape {shape!r}")
    q = radial
    q_array = np.hypot(qx_array, qy_array) if q is None else np.asarray(q, dtype=float)
    if q_array.shape != shape:
        raise ValueError(f"qmap q shape must match image shape {shape!r}")
    q_unit = _q_unit(qmap)
    if q_unit == "unknown":
        inferred_unit = infer_q_unit_from_keys(qmap)
        if inferred_unit is not None:
            q_unit = inferred_unit
    qx_array, qy_array, q_array, unit_info = normalise_q_arrays(
        qx_array,
        qy_array,
        q_array,
        q_unit,
    )
    try:
        validate_q_coordinates(qx_array, qy_array, q_array)
    except AnalysisDomainError as exc:
        raise ValueError(f"qmap coordinates are inconsistent: {exc}") from exc
    if qmap.get("q_unit") == "nm^-1" and "q_conversion_factor_to_nm_inv" in qmap:
        unit_info["source_q_unit"] = qmap.get("source_q_unit")
        unit_info["q_conversion_factor_to_nm_inv"] = qmap.get(
            "q_conversion_factor_to_nm_inv"
        )
    result = dict(qmap)
    result.update({"qx": qx_array, "qy": qy_array, "q": q_array, **unit_info})
    metadata = result.get("metadata")
    result["metadata"] = {
        **(dict(metadata) if isinstance(metadata, Mapping) else {}),
        **unit_info,
    }
    return result


def _is_q_parameter(name: Any) -> bool:
    key = str(name).strip().lower()
    return key in _Q_PARAMETER_NAMES or key.startswith("q_") or key.endswith("_q")


def _q_parameter_specs(
    specs: Mapping[str, Any],
    qmap: Any,
) -> dict[str, dict[str, Any]]:
    """Apply the q-map unit to q-valued parameter rows.

    The copy keeps the service's internal optimizer records independent from
    the UI display adapter.  This is intentionally based on the q map rather
    than on whether qx/qy arrays happen to be present.
    """

    result = deepcopy(dict(specs))
    unit = _display_q_unit(qmap)
    for name, raw in result.items():
        if not _is_q_parameter(name):
            continue
        if isinstance(raw, Mapping):
            row = raw
        else:
            row = {"value": raw}
            result[str(name)] = row
        row["unit"] = unit
    return result


def _payload_option(payload: Mapping[str, Any], names: tuple[str, ...], default: Any = None) -> Any:
    """Read a fit option from the root payload or an optional ``fit`` block."""

    for source in (payload, payload.get("fit")):
        if not isinstance(source, Mapping):
            continue
        for name in names:
            if name in source:
                return source[name]
    return default


def _analysis_payload(payload: Any) -> dict[str, Any]:
    """Collect analysis controls from the worker payload.

    New workbench requests carry an ``analysis`` mapping.  Root-level aliases
    and the older ``fit.analysis`` spelling are accepted so injected engines
    and saved projects can be migrated without changing the worker contract.
    Explicit root values win over nested values.
    """

    if not isinstance(payload, Mapping):
        analysis = getattr(payload, "analysis", None)
        return dict(analysis) if isinstance(analysis, Mapping) else {}
    result: dict[str, Any] = {}
    for source_name in ("measurement", "analysis_settings", "analysis"):
        source = payload.get(source_name)
        if isinstance(source, Mapping):
            result = deep_merge_mapping(result, source)
    fit = payload.get("fit")
    if isinstance(fit, Mapping):
        nested = fit.get("analysis", fit.get("measurement"))
        if isinstance(nested, Mapping):
            result = deep_merge_mapping(nested, result)
    for name in DEFAULT_ANALYSIS_SETTINGS:
        if name in payload:
            result[name] = payload[name]
    # Accept flat aliases used by command-line wrappers and older notebooks;
    # nested ``analysis.ellipse`` remains the preferred project spelling.
    for name in (
        "ellipse_axis_ratio_min",
        "ellipse_axis_ratio_max",
        "ellipse_a_min",
        "ellipse_a_max",
        "ellipse_b_min",
        "ellipse_b_max",
        "ellipse_theta_min_deg",
        "ellipse_theta_max_deg",
        "ellipse_fixed_center",
        "ellipse_fixed_a",
        "ellipse_fixed_axis_ratio",
        "ellipse_center_qx",
        "ellipse_center_qy",
        "ellipse_fixed_angle",
        "ellipse_angle_deg",
    ):
        if name in payload:
            result[name] = payload[name]
    for name in ("q_window", "q_range", "q_min", "q_max"):
        if name in payload:
            result[name] = payload[name]
    if "loss" in payload and "robust_loss" not in result:
        result["robust_loss"] = payload["loss"]
    return result


def _resolved_analysis_settings(
    settings: Mapping[str, Any] | None,
    qmap: Any,
    shape: tuple[int, int],
) -> tuple[dict[str, Any], tuple[float, float]]:
    """Validate controls and resolve independent ``Auto`` q bounds."""

    normalized = _validated_analysis_settings(settings)
    q_min, q_max = normalized["q_min"], normalized["q_max"]
    q_values = _read(qmap, ("q", "q_nm_inv", "q_map"), None)
    if q_values is None:
        qx = _read(qmap, ("qx", "qx_nm_inv"), None)
        qy = _read(qmap, ("qy", "qy_nm_inv"), None)
        if qx is None or qy is None:
            raise ValueError(f"q map has no q/qx/qy values for image shape {shape!r}")
        q_values = np.hypot(np.asarray(qx, dtype=float), np.asarray(qy, dtype=float))
    finite = np.asarray(q_values, dtype=float)
    finite = finite[np.isfinite(finite)]
    if not finite.size:
        raise ValueError(f"q map has no finite pixels for image shape {shape!r}")
    auto_min, auto_max = float(np.min(finite)), float(np.max(finite))
    q_min = auto_min if q_min is None else float(q_min)
    q_max = auto_max if q_max is None else float(q_max)
    if not np.isfinite(q_min) or not np.isfinite(q_max) or q_max <= q_min:
        raise ValueError("q window must contain finite max > min")
    return normalized, (q_min, q_max)


def _service_analysis_domain(
    observed: np.ndarray,
    qmap: Any,
    *,
    mask: Any = None,
    analysis: Mapping[str, Any] | None = None,
    sigma: Any = None,
    weights: Any = None,
    detector_valid: Any = None,
    roi_exclusion: Any = None,
) -> tuple[AnalysisDomain, dict[str, Any]]:
    """Build the shared measurement/refinement domain for one service request."""

    settings, q_window = _resolved_analysis_settings(analysis, qmap, observed.shape)
    qx = np.asarray(_read(qmap, ("qx", "qx_nm_inv")), dtype=float)
    qy = np.asarray(_read(qmap, ("qy", "qy_nm_inv")), dtype=float)
    q = _read(qmap, ("q", "q_nm_inv", "q_map"), None)
    qmap_valid = _read(qmap, ("valid_mask", "valid"), None)
    if detector_valid is None:
        detector_valid = qmap_valid
    elif qmap_valid is not None:
        detector_valid = (
            np.asarray(detector_valid, dtype=bool)
            & np.asarray(qmap_valid, dtype=bool)
        )
    if detector_valid is None:
        qmap_mask = _read(qmap, ("mask", "invalid_mask", "bad_mask"), None)
        if qmap_mask is not None:
            detector_valid = ~np.asarray(qmap_mask, dtype=bool)
    domain = build_analysis_domain(
        observed,
        qx,
        qy,
        q=q,
        detector_valid=detector_valid,
        external_mask=mask,
        roi_exclusion=roi_exclusion,
        q_window=q_window,
        sigma=sigma,
        weights=weights,
    )
    return domain, settings


def _combined_exclusion_mask(
    detector_valid: Any = None,
    external_mask: Any = None,
    roi_exclusion: Any = None,
) -> np.ndarray | None:
    """Combine already-validated masks for display/error-result fallbacks."""

    exclusions: list[np.ndarray] = []
    if detector_valid is not None:
        exclusions.append(~np.asarray(detector_valid, dtype=bool))
    if external_mask is not None:
        exclusions.append(np.asarray(external_mask, dtype=bool))
    if roi_exclusion is not None:
        exclusions.append(np.asarray(roi_exclusion, dtype=bool))
    return np.logical_or.reduce(exclusions) if exclusions else None


def _reference_axis_deg(settings: Mapping[str, Any] | None) -> float:
    """Return the model-frame reference implied by the draw-axis control."""

    try:
        draw_axis = float(_validated_analysis_settings(settings)["draw_axis_deg"])
    except (TypeError, ValueError):
        draw_axis = float(DEFAULT_ANALYSIS_SETTINGS["draw_axis_deg"])
    return draw_axis - 90.0


def _resolve_fit_array(value: Any, name: str) -> np.ndarray:
    """Load a per-pixel sigma/weight array from memory or a data file."""

    dataset = None
    candidate = value
    if isinstance(value, Mapping):
        dataset = _read(value, ("dataset", "key"), None)
        candidate = _read(value, ("path", "file", "source", "array", "values", "data"), None)
        if candidate is None:
            raise ValueError(f"{name} mapping must contain path or array data")
    if isinstance(candidate, (str, Path)):
        loaded = read_image(candidate, dataset=dataset)
        array = np.asarray(loaded.data, dtype=float)
    else:
        try:
            array = np.asarray(candidate, dtype=float)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} must be a numeric array or image path") from exc
    if array.ndim != 2:
        raise ValueError(f"{name} must be a 2-D per-pixel array, got {array.shape!r}")
    return array


def _read(source: Any, names: tuple[str, ...], default: Any = None) -> Any:
    if isinstance(source, Mapping):
        for name in names:
            if name in source:
                return source[name]
    else:
        for name in names:
            if hasattr(source, name):
                value = getattr(source, name)
                if callable(value):
                    try:
                        value = value()
                    except TypeError:
                        pass
                return value
    return default


def _geometry_identity(value: Any) -> dict[str, Any] | None:
    """Compact stable identity for an in-memory pyFAI-like geometry."""

    if value is None:
        return None
    fields = (
        "dist", "poni1", "poni2", "rot1", "rot2", "rot3", "wavelength",
        "pixel1", "pixel2",
    )
    parameters: dict[str, Any] = {}
    for name in fields:
        candidate = getattr(value, name, None)
        if candidate is None or callable(candidate):
            continue
        try:
            number = float(candidate)
        except (TypeError, ValueError):
            continue
        if np.isfinite(number):
            parameters[name] = number
    detector = getattr(value, "detector", None)
    detector_name = getattr(detector, "name", None)
    if detector_name is not None:
        parameters["detector"] = str(detector_name)
    return {
        "type": f"{type(value).__module__}.{type(value).__qualname__}",
        "parameters": parameters,
    }


def _frame_selectors(frame: Any) -> tuple[int | None, str | None]:
    """Resolve per-entry image selectors from a frame reference or manifest row."""

    metadata = _read(frame, ("metadata",), {})
    if not isinstance(metadata, Mapping):
        metadata = {}
    frame_value = _read(frame, ("frame", "frame_index"), None)
    if frame_value is None:
        frame_value = _read(metadata, ("frame", "frame_index"), None)
    if isinstance(frame_value, str) and not frame_value.strip():
        frame_value = None
    if frame_value is not None:
        try:
            numeric_frame = int(frame_value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"frame selector must be an integer, got {frame_value!r}") from exc
        if isinstance(frame_value, (float, np.floating)) and float(frame_value) != numeric_frame:
            raise ValueError(f"frame selector must be an integer, got {frame_value!r}")
        frame_value = numeric_frame

    dataset_value = _read(frame, ("dataset", "dataset_id", "dataset_name"), None)
    if dataset_value is None:
        dataset_value = _read(metadata, ("dataset", "dataset_id", "dataset_name"), None)
    if dataset_value is not None:
        dataset_value = str(dataset_value).strip() or None
    return frame_value, dataset_value


def _is_spec_mapping(parameters: Any) -> bool:
    if not isinstance(parameters, Mapping) or not parameters:
        return False
    return any(isinstance(value, Mapping) for value in parameters.values())


def _parameter_specs(parameters: Any, fallback: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """Normalize scalar or rich parameter mappings to editable row records."""

    source: Mapping[str, Any]
    spec_items = getattr(parameters, "spec_items", None)
    if callable(spec_items):
        try:
            source = dict(spec_items())
        except (TypeError, ValueError):
            source = {}
    elif isinstance(parameters, Mapping):
        source = parameters
    else:
        source = {}
    result = deepcopy(dict(fallback))
    for name, raw in source.items():
        key = str(name)
        if isinstance(raw, Mapping):
            item = dict(raw)
            if "value" not in item and "initial" in item:
                item["value"] = item["initial"]
        elif hasattr(raw, "value"):
            item = {
                "value": getattr(raw, "value", None),
                "min": getattr(raw, "min", None),
                "max": getattr(raw, "max", None),
                "vary": getattr(raw, "vary", True),
                "expr": getattr(raw, "expr", "") or "",
            }
        else:
            item = {"value": raw}
        result[key] = item
    return result


def _ui_to_core_name(name: str) -> str:
    aliases = {
        "theta_deg": "theta",
        "lobe_angle_deg": "lobe_angle",
        "angular_width_deg": "angular_width",
    }
    return aliases.get(str(name), str(name))


def _angle_scale(name: str) -> float:
    return float(np.pi / 180.0) if str(name) in {"theta_deg", "lobe_angle_deg", "angular_width_deg"} else 1.0


def _core_values(specs: Mapping[str, Mapping[str, Any]], scalar_values: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Convert UI-facing values to the core intensity model mapping."""

    values: dict[str, Any] = dict(DEFAULT_PARAMETERS)
    scalar_values = scalar_values or {}
    for name, spec in specs.items():
        raw = scalar_values.get(name, _read(spec, ("value", "val", "initial"), None))
        if raw is None:
            continue
        try:
            number = float(raw)
        except (TypeError, ValueError):
            continue
        core_name = _ui_to_core_name(name)
        if core_name in {"theta", "lobe_angle", "angular_width"} and name.endswith("_deg"):
            number *= _angle_scale(name)
        values[core_name] = number
    # Keep the useful intensity shorthand consistent with its branch values.
    if "amplitude" in values:
        if "amplitude_plus" not in scalar_values and "amplitude_plus" not in specs:
            values["amplitude_plus"] = values["amplitude"]
        if "amplitude_minus" not in scalar_values and "amplitude_minus" not in specs:
            values["amplitude_minus"] = values["amplitude"]
    return values


def _uses_default_intensity_scale(parameters: Any) -> bool:
    """Whether the editable rows still carry the untouched scale defaults."""

    values = parameter_values(parameters)
    return all(
        np.isclose(float(values.get(name, np.nan)), float(DEFAULT_PARAMETERS[name]))
        for name in ("amplitude_plus", "amplitude_minus", "background")
    )


def _has_explicit_intensity_scale(*sources: Any) -> bool:
    """Whether a caller supplied any intensity-scale parameter explicitly."""

    scale_names = {"amplitude_plus", "amplitude_minus", "background"}
    for source in sources:
        if isinstance(source, Mapping):
            if scale_names.intersection(str(name) for name in source):
                return True
            continue
        spec_items = getattr(source, "spec_items", None)
        if callable(spec_items):
            try:
                if scale_names.intersection(str(name) for name, _ in spec_items()):
                    return True
            except (TypeError, ValueError):
                continue
    return False


_EXPRESSION_IDENTIFIER = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]*\b")
_DEGREE_REFERENCES = {
    "theta_deg": "(theta*180/pi)",
    "lobe_angle_deg": "(lobe_angle*180/pi)",
    "angular_width_deg": "(angular_width*180/pi)",
}


def _core_expression(expression: str, target_name: str) -> str:
    """Translate degree-labelled UI expressions into the core radian graph."""

    translated = _EXPRESSION_IDENTIFIER.sub(
        lambda match: _DEGREE_REFERENCES.get(match.group(0), match.group(0)),
        str(expression),
    )
    if str(target_name) in _DEGREE_REFERENCES:
        translated = f"({translated})*pi/180"
    return translated


def _scaled_optional(value: Any, scale: float) -> float | None:
    if value is None or value == "":
        return None
    number = float(value)
    return number * scale


def _core_parameter_set(
    specs: Mapping[str, Mapping[str, Any]],
    scalar_values: Mapping[str, Any] | None = None,
) -> ParameterSet:
    """Build the optimizer's authoritative tied/bounded parameter graph.

    UI rows use degrees for angular values.  The returned set uses radians,
    preserves fixed/free state and evaluates every expression for each trial
    vector, rather than freezing a tied row at its last displayed value.
    """

    scalar_values = scalar_values or {}
    base = default_intensity_parameters()
    definitions: dict[str, Any] = {
        name: spec.copy(name=name) for name, spec in base.spec_items()
    }
    base_values = base.resolve()
    for display_name, raw_spec in specs.items():
        if not isinstance(raw_spec, Mapping):
            raw_spec = {"value": raw_spec}
        core_name = _ui_to_core_name(display_name)
        scale = _angle_scale(display_name)
        expression = str(_read(raw_spec, ("expr", "expression", "constraint"), "") or "").strip()
        low = _scaled_optional(_read(raw_spec, ("min", "minimum", "lower", "min_value"), None), scale)
        high = _scaled_optional(_read(raw_spec, ("max", "maximum", "upper", "max_value"), None), scale)
        if expression:
            definitions[core_name] = ParameterSpec(
                value=0.0,
                min=low,
                max=high,
                vary=False,
                expr=_core_expression(expression, display_name),
                name=core_name,
            )
            continue
        raw_value = scalar_values.get(
            display_name,
            _read(raw_spec, ("value", "val", "initial"), base_values.get(core_name)),
        )
        if raw_value is None:
            raise ValueError(f"parameter {display_name!r} has no value")
        definitions[core_name] = ParameterSpec(
            value=float(raw_value) * scale,
            min=low,
            max=high,
            vary=bool(_read(raw_spec, ("vary", "free", "variable"), True)),
            name=core_name,
        )
    return ParameterSet(definitions)


def _fit_controls(specs: Mapping[str, Mapping[str, Any]]) -> tuple[dict[str, bool], dict[str, tuple[float, float]]]:
    fixed: dict[str, bool] = {}
    bounds: dict[str, tuple[float, float]] = {}
    for name, spec in specs.items():
        core_name = _ui_to_core_name(name)
        if bool(_read(spec, ("expr", "expression", "constraint"), "")) or not bool(
            _read(spec, ("vary", "free", "variable"), True)
        ):
            fixed[core_name] = True
        low = _finite_or_none(_read(spec, ("min", "minimum", "lower", "min_value"), None))
        high = _finite_or_none(_read(spec, ("max", "maximum", "upper", "max_value"), None))
        scale = _angle_scale(name)
        if low is not None or high is not None:
            # ``fit_intensity_model`` requires finite bounds only where they
            # are supplied.  Its own defaults handle open sides.
            bounds[core_name] = (
                -np.inf if low is None else low * scale,
                np.inf if high is None else high * scale,
            )
    return fixed, bounds


def _core_to_ui_value(name: str, values: Mapping[str, Any]) -> Any:
    core_name = _ui_to_core_name(name)
    value = values.get(core_name)
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return value
    return number / _angle_scale(name) if name.endswith("_deg") else number


def _updated_specs(
    specs: Mapping[str, Mapping[str, Any]],
    values: Mapping[str, Any],
    *,
    stderr: Mapping[str, Any] | None = None,
) -> dict[str, dict[str, Any]]:
    result = deepcopy(dict(specs))
    for name, spec in result.items():
        if not isinstance(spec, Mapping):
            spec = {"value": spec}
            result[name] = spec
        value = _core_to_ui_value(name, values)
        if value is not None:
            spec["value"] = _as_public_scalar(value)
        spec.setdefault("unit", "degree" if name.endswith("_deg") else "")
        if stderr and _ui_to_core_name(name) in stderr:
            error = _core_to_ui_value(name, stderr)
            spec["stderr"] = _as_public_scalar(error)
        else:
            # Stderr is unknown for the robust intensity fit.  ``None`` is
            # explicit and keeps strict JSON valid; it is never a fake zero.
            spec.setdefault("stderr", None)
    return result


def _default_parameter_specs() -> dict[str, dict[str, Any]]:
    """Build UI rows from the canonical intensity ``ParameterSet``.

    The optimizer owns the authoritative defaults and ties (not this service).
    Only the display adapter changes angle fields to degree-labelled editable
    rows; all other values, bounds and the ``b=a*axis_ratio`` tie are copied.
    """

    canonical = default_intensity_parameters()
    resolved = canonical.resolve()
    result: dict[str, dict[str, Any]] = {}
    units = {
        # The service starts without a calibration map.  q-valued rows are
        # relabelled from the active q map by ``_q_parameter_specs``; keeping
        # this baseline unknown avoids inventing nm^-1 before that point.
        "a": "unknown",
        "b": "unknown",
        "radial_sigma": "unknown",
        "radial_gamma": "unknown",
        "background_width": "unknown",
        "amplitude_plus": "a.u.",
        "amplitude_minus": "a.u.",
        "background": "a.u.",
        "background_slope": "a.u.",
        "background_curvature": "a.u.",
        "background_amplitude": "a.u.",
    }
    for name, spec in canonical.spec_items():
        if name in {"theta", "lobe_angle", "angular_width", "theta_deg", "lobe_angle_deg"}:
            continue
        result[name] = {
            "value": resolved[name],
            "min": spec.min,
            "max": spec.max,
            "vary": spec.vary,
            "expr": spec.expr,
            "unit": units.get(name, ""),
            "stderr": None,
        }
    angle_fields = {
        "theta_deg": ("theta", -90.0, 90.0),
        "lobe_angle_deg": ("lobe_angle", 0.0, 180.0),
        "angular_width_deg": ("angular_width", 0.01, 90.0),
    }
    for display_name, (core_name, low, high) in angle_fields.items():
        result[display_name] = {
            "value": float(np.degrees(resolved[core_name])),
            "min": low,
            "max": high,
            "vary": canonical[core_name].vary,
            "expr": "",
            "unit": "degree",
            "stderr": None,
        }
    return result


def _public_ridges(observables: Any) -> list[dict[str, Any]]:
    ridge = _read(observables, ("ridge", "ridges"), None)
    points = _read(ridge, ("points", "observed_points"), []) if ridge is not None else []
    result: list[dict[str, Any]] = []
    for point in points or []:
        angle = _read(point, ("angle", "azimuth", "phi"), None)
        q = _read(point, ("q", "q_star", "q_position"), None)
        qx = _read(point, ("qx", "x"), None)
        qy = _read(point, ("qy", "y"), None)
        valid = bool(_read(point, ("valid",), _read(point, ("accepted",), True)))
        accepted = bool(_read(point, ("accepted",), valid))
        try:
            if (qx is None or qy is None) and angle is not None and q is not None:
                qx, qy = float(q) * np.cos(float(angle)), float(q) * np.sin(float(angle))
            q_number = _finite_or_none(q)
            qx_number = _finite_or_none(qx)
            qy_number = _finite_or_none(qy)
            angle_number = _finite_or_none(angle)
            row = {
                "qx": qx_number,
                "qy": qy_number,
                "q": q_number if q_number is not None else (
                    float(np.hypot(qx_number, qy_number))
                    if qx_number is not None and qy_number is not None
                    else None
                ),
                "theta_deg": float(np.degrees(angle_number)) if angle_number is not None else None,
                "intensity": _as_public_scalar(_read(point, ("intensity",), None)),
                "baseline": _as_public_scalar(_read(point, ("baseline",), None)),
                "snr": _as_public_scalar(_read(point, ("snr",), None)),
                "method": str(_read(point, ("method",), "observed")),
                "coverage": _as_public_scalar(_read(point, ("coverage",), None)),
                "score": _as_public_scalar(_read(point, ("score", "point_score"), None)),
                "continuity_score": _as_public_scalar(_read(point, ("continuity_score",), None)),
                "trajectory_id": _read(point, ("trajectory_id",), None),
                "branch_id": _read(point, ("branch_id", "component"), None),
                "quadrant": _read(point, ("quadrant",), _read(_read(point, ("metadata",), {}), ("quadrant",), None)),
                "quadrant_pair": _read(point, ("quadrant_pair",), _read(_read(point, ("metadata",), {}), ("quadrant_pair",), None)),
                "branch_assignment_source": _read(
                    point,
                    ("branch_assignment_source",),
                    _read(_read(point, ("metadata",), {}), ("branch_assignment_source",), None),
                ),
                "symmetry_flags": list(
                    _read(
                        point,
                        ("symmetry_flags",),
                        _read(_read(point, ("metadata",), {}), ("symmetry_flags",), ()),
                    )
                    or ()
                ),
                "radial_fwhm": _as_public_scalar(_read(point, ("radial_fwhm",), None)),
                "azimuthal_fwhm": _as_public_scalar(_read(point, ("azimuthal_fwhm",), None)),
                "local_q_step": _as_public_scalar(_read(point, ("local_q_step",), None)),
                "q_normal_step": _as_public_scalar(_read(point, ("q_normal_step",), None)),
                "q_scale_anisotropy": _as_public_scalar(
                    _read(point, ("q_scale_anisotropy",), None)
                ),
                "pixel_x": _as_public_scalar(_read(point, ("pixel_x",), None)),
                "pixel_y": _as_public_scalar(_read(point, ("pixel_y",), None)),
                "n_pixels": _read(point, ("n_pixels",), None),
                "flags": list(_read(point, ("flags",), ())),
                "valid": valid,
                "accepted": accepted,
                "reason": str(_read(point, ("reason",), "accepted" if accepted else "rejected")),
                "q_unit": str(_read(point, ("q_unit",), _read(ridge, ("q_unit",), "unknown")) or "unknown"),
            }
        except (TypeError, ValueError):
            continue
        for key in ("point_id", "arc_id", "side", "localization_sigma_q", "normal_fwhm_q",
                    "normal_qx", "normal_qy", "topology_flags", "scale_stability",
                    "projection_qx", "projection_qy", "normal_residual_q",
                    "curvature_seed_qx", "curvature_seed_qy", "curvature_seed_pixel_x",
                    "curvature_seed_pixel_y", "profile_shift_q", "profile_shift_pixel",
                    "profile_refinement_applied", "profile_refinement_reason", "uncertainty_source"):
            value = _read(point, (key,), None)
            if value is not None:
                row[key] = value
        result.append(_json_safe(row))
    return result


def _public_ellipse(ellipse: Any) -> dict[str, Any] | None:
    """Compatibility wrapper around the shared canonical ellipse payload."""

    if ellipse is None:
        return None
    from .public_ellipse import canonical_ellipse_payload

    return _json_safe(canonical_ellipse_payload(ellipse))


class ButterflyAnalysisService:
    """Stateful, Qt-free service backing one workbench document."""

    DEFAULT_PARAMETER_SPECS: dict[str, dict[str, Any]] = _default_parameter_specs()

    def __init__(
        self,
        *,
        poni: str | Path | Any | None = None,
        parameters: Any = None,
        analysis_settings: Mapping[str, Any] | None = None,
    ) -> None:
        self.poni_path: str | None = None
        self._poni: Any = None
        self._loaded: LoadedImage | None = None
        self._qmap: Any = None
        # A pyFAI q/chi map for a 2.48 Mpx detector is expensive to rebuild
        # for every frame.  Cache only the immutable geometry arrays; per-frame
        # validity masks are attached as a lightweight mapping below.
        self._geometry_cache: dict[tuple[tuple[int, int], int], Any] = {}
        self._geometry_cache_lock = threading.Lock()
        self._parameter_specs = _parameter_specs(parameters, self.DEFAULT_PARAMETER_SPECS)
        self._analysis_settings = _validated_analysis_settings(analysis_settings)
        if poni is not None and not (
            isinstance(poni, str)
            and poni.strip().casefold() in {"in-memory", "in_memory"}
        ):
            self.set_poni(poni)

    def snapshot_state(self) -> dict[str, Any]:
        """Return a restorable snapshot of document state without exposing private attributes."""

        with self._geometry_cache_lock:
            geometry_cache = dict(self._geometry_cache)
        return {
            "poni_path": self.poni_path,
            "poni": self._poni,
            "loaded": self._loaded,
            "qmap": self._qmap,
            "analysis_settings": deepcopy(self._analysis_settings),
            "parameter_specs": deepcopy(self._parameter_specs),
            "geometry_cache": geometry_cache,
        }

    def restore_state(self, state: Mapping[str, Any]) -> None:
        """Restore document state previously captured via :meth:`snapshot_state`."""

        if not isinstance(state, Mapping):
            raise TypeError("state must be a mapping returned by snapshot_state()")
        self.poni_path = state.get("poni_path")
        self._poni = state.get("poni")
        self._loaded = state.get("loaded")
        self._qmap = state.get("qmap")
        if "analysis_settings" in state and isinstance(state["analysis_settings"], Mapping):
            self._analysis_settings = deepcopy(dict(state["analysis_settings"]))
        if "parameter_specs" in state and isinstance(state["parameter_specs"], Mapping):
            self._parameter_specs = deepcopy(dict(state["parameter_specs"]))
        if "geometry_cache" in state and isinstance(state["geometry_cache"], Mapping):
            with self._geometry_cache_lock:
                self._geometry_cache = dict(state["geometry_cache"])

    @property
    def parameters(self) -> dict[str, dict[str, Any]]:
        return _q_parameter_specs(self._parameter_specs, self._qmap)

    @property
    def analysis_settings(self) -> dict[str, Any]:
        """Return a copy of the current quantitative-measurement controls."""

        return deepcopy(self._analysis_settings)

    def set_analysis_settings(self, settings: Mapping[str, Any] | None) -> None:
        """Merge validated analysis controls for requests without overrides."""

        merged = dict(self._analysis_settings)
        if isinstance(settings, Mapping):
            merged = deep_merge_mapping(merged, settings)
        self._analysis_settings = _validated_analysis_settings(merged)

    @property
    def observed(self) -> np.ndarray | None:
        return None if self._loaded is None else self._loaded.data

    @property
    def qmap(self) -> Any:
        return self._qmap

    def set_parameters(self, parameters: Any) -> None:
        self._parameter_specs = _parameter_specs(parameters, self._parameter_specs)

    def set_poni(self, poni: str | Path | Any | None) -> Any:
        if poni is None:
            self.poni_path, self._poni = None, None
            with self._geometry_cache_lock:
                self._geometry_cache.clear()
            if self._loaded is not None:
                self._qmap = self._fallback_qmap(
                    self._loaded.data.shape, valid_mask=self._loaded.valid_mask
                )
            else:
                self._qmap = None
            return self._qmap
        from .geometry import load_poni

        candidate = load_poni(poni)
        candidate_path = str(poni) if isinstance(poni, (str, Path)) else "in-memory"
        candidate_qmap = self._qmap
        keep_key: tuple[tuple[int, int], Any] | None = None
        if self._loaded is not None:
            # Validate shape/rotations before changing document state or clearing
            # cached geometry.  A mismatched PONI must remain an explicit error.
            candidate_qmap = self._geometry_for(
                self._loaded.data.shape,
                candidate,
                valid_mask=self._loaded.valid_mask,
                calibration_identity=candidate_path,
            )
            keep_key = (
                tuple(int(item) for item in self._loaded.data.shape),
                candidate_path
                if candidate_path.casefold() not in {"in-memory", "in_memory"}
                else id(candidate),
            )
        with self._geometry_cache_lock:
            kept = self._geometry_cache.get(keep_key) if keep_key is not None else None
            self._geometry_cache.clear()
            if keep_key is not None and kept is not None:
                self._geometry_cache[keep_key] = kept
        self._poni = candidate
        self.poni_path = candidate_path
        self._qmap = candidate_qmap
        return self._qmap

    def _geometry_for(
        self,
        shape: tuple[int, int],
        poni: Any,
        *,
        valid_mask: Any = None,
        calibration_identity: str | None = None,
    ) -> Any:
        """Return cached q/chi arrays with an optional frame-local mask."""

        identity = str(
            self.poni_path if calibration_identity is None else calibration_identity
        )
        key = (
            tuple(int(item) for item in shape),
            identity if identity and identity.casefold() not in {"in-memory", "in_memory"} else id(poni),
        )
        with self._geometry_cache_lock:
            base = self._geometry_cache.get(key)
        if base is None:
            base = build_geometry(shape, poni)
            with self._geometry_cache_lock:
                self._geometry_cache[key] = base
        if valid_mask is None:
            return base
        valid = np.asarray(valid_mask, dtype=bool)
        if valid.shape != tuple(shape):
            raise ValueError(
                f"valid_mask shape {valid.shape} does not match image shape {shape}"
            )
        # Do not mutate ``GeometryMaps.valid_mask``: the same cached q/chi
        # arrays may serve another frame with a different detector mask.
        return {
            "q": np.asarray(_read(base, ("q", "q_nm_inv")), dtype=float),
            "qx": np.asarray(_read(base, ("qx", "qx_nm_inv")), dtype=float),
            "qy": np.asarray(_read(base, ("qy", "qy_nm_inv")), dtype=float),
            "chi": np.asarray(_read(base, ("chi", "chi_rad")), dtype=float),
            "q_unit": "nm^-1",
            "valid_mask": valid,
            "mask": ~valid,
            "fingerprint": _read(base, ("fingerprint", "geometry_fingerprint"), None),
            "metadata": deepcopy(_read(base, ("metadata",), {}) or {}),
        }

    def _fallback_qmap(self, shape: tuple[int, int], *, valid_mask: Any = None) -> dict[str, Any]:
        yy, xx = np.indices(shape, dtype=float)
        cx, cy = (shape[1] - 1) / 2.0, (shape[0] - 1) / 2.0
        qx, qy = xx - cx, yy - cy
        result: dict[str, Any] = {
            "qx": qx,
            "qy": qy,
            "q": np.hypot(qx, qy),
            "q_unit": "pixel-q",
            "flags": ["uncalibrated_pixel_q"],
        }
        if valid_mask is not None:
            valid = np.asarray(valid_mask, dtype=bool)
            if valid.shape != shape:
                raise ValueError(f"valid_mask shape {valid.shape} does not match image shape {shape}")
            result["valid_mask"] = valid
            result["mask"] = ~valid
        return result

    def _load_image_state(
        self,
        path: str | Path,
        *,
        frame: int | None = None,
        dataset: str | None = None,
        valid_mask: Any | None = None,
        external_mask: Any | None = None,
        mask_frame: int | None = None,
        mask_dataset: str | None = None,
        poni: str | Path | Any | None = None,
        base_poni: Any = None,
        base_poni_path: str | None = None,
        commit: bool = True,
    ) -> dict[str, Any]:
        candidate_poni = self._poni if commit else base_poni
        candidate_poni_path = self.poni_path if commit else base_poni_path
        if poni is not None and not (
            isinstance(poni, str)
            and poni.strip().casefold() in {"in-memory", "in_memory"}
        ):
            from .geometry import load_poni

            candidate_poni = load_poni(poni)
            candidate_poni_path = (
                str(poni) if isinstance(poni, (str, Path)) else "in-memory"
            )
        loaded = read_image(
            path,
            frame=frame,
            dataset=dataset,
            valid_mask=valid_mask,
            mask_frame=mask_frame,
            mask_dataset=mask_dataset,
        )
        if candidate_poni is not None:
            qmap = self._geometry_for(
                loaded.data.shape,
                candidate_poni,
                valid_mask=loaded.valid_mask,
                calibration_identity=candidate_poni_path,
            )
        else:
            qmap = self._fallback_qmap(loaded.data.shape, valid_mask=loaded.valid_mask)
        # Keep the loaded pair local: another batch worker may replace the
        # document state before it starts optimization.
        payload = self._payload_from_loaded(loaded, qmap)
        # The payload belongs to the candidate geometry, before document state
        # is committed.  Reporting self.poni_path here would report the previous
        # calibration (or None) when opening a saved project in a fresh window.
        payload["poni"] = candidate_poni_path
        if external_mask is not None:
            mask_value = (
                read_image(
                    external_mask,
                    frame=mask_frame,
                    dataset=mask_dataset,
                ).data
                if isinstance(external_mask, (str, Path))
                else external_mask
            )
            mask_array = np.asarray(mask_value)
            if mask_array.shape != loaded.data.shape:
                raise ValueError(
                    f"external_mask shape {mask_array.shape} does not match image shape {loaded.data.shape}"
                )
            payload["external_mask"] = np.asarray(mask_array != 0, dtype=bool)
        if commit:
            # Commit document state only after every dependent input has passed
            # shape and selector validation.
            self._poni = candidate_poni
            self.poni_path = candidate_poni_path
            self._loaded = loaded
            self._qmap = qmap
        return payload

    _UNSET = object()

    def load_image(
        self,
        path: str | Path,
        *,
        frame: int | None = None,
        dataset: str | None = None,
        valid_mask: Any | None = None,
        external_mask: Any | None = None,
        mask_frame: int | None = None,
        mask_dataset: str | None = None,
        poni: str | Path | Any | None = None,
        commit: bool = True,
        base_poni: Any = _UNSET,
        base_poni_path: str | None | Any = _UNSET,
    ) -> dict[str, Any]:
        return self._load_image_state(
            path,
            frame=frame,
            dataset=dataset,
            valid_mask=valid_mask,
            external_mask=external_mask,
            mask_frame=mask_frame,
            mask_dataset=mask_dataset,
            poni=poni,
            base_poni=self._poni if base_poni is self._UNSET else base_poni,
            base_poni_path=self.poni_path if base_poni_path is self._UNSET else base_poni_path,
            commit=commit,
        )

    read_image = load_image

    def set_observed(self, data: Any, *, qx: Any = None, qy: Any = None, qmap: Any = None, metadata: Mapping[str, Any] | None = None) -> dict[str, Any]:
        array = np.asarray(data)
        supplied_valid = _read(qmap, ("valid_mask", "valid"), None) if qmap is not None else None
        if qmap is not None:
            candidate_qmap = _normalise_service_qmap(qmap, array.shape)
        elif (qx is None) != (qy is None):
            raise ValueError("qx and qy must be provided together")
        elif qx is not None:
            qx_array, qy_array = np.asarray(qx, dtype=float), np.asarray(qy, dtype=float)
            candidate_qmap = _normalise_service_qmap(
                {
                    "qx": qx_array,
                    "qy": qy_array,
                    "q": np.hypot(qx_array, qy_array),
                    "q_unit": "provided",
                },
                array.shape,
            )
        elif self._poni is not None:
            candidate_qmap = self._geometry_for(array.shape, self._poni)
        else:
            candidate_qmap = self._fallback_qmap(array.shape)
        self._loaded = LoadedImage(
            array,
            metadata=dict(metadata or {}),
            valid_mask=supplied_valid,
        )
        self._qmap = candidate_qmap
        return self.current_payload()

    def _payload_from_loaded(self, loaded: LoadedImage | None, qmap: Any) -> dict[str, Any]:
        """Build a payload from one loaded image/qmap pair.

        ``load_image`` updates the document's shared state for the GUI, but a
        batch worker must retain the pair it loaded even if another worker
        updates the document before optimization starts.
        """

        if loaded is None:
            return {
                "observed": None,
                "qmap": qmap,
                "qx": None,
                "qy": None,
                "poni": self.poni_path,
                "analysis": self.analysis_settings,
            }
        valid_mask = loaded.valid_mask
        if valid_mask is None:
            valid_mask = _read(qmap, ("valid_mask", "valid"), None)
        return {
            "observed": loaded.data,
            "qx": _read(qmap, ("qx", "qx_nm_inv"), None),
            "qy": _read(qmap, ("qy", "qy_nm_inv"), None),
            "qmap": qmap,
            "valid_mask": valid_mask,
            "metadata": dict(loaded.metadata),
            "source": loaded.path,
            "poni": self.poni_path,
            "analysis": self.analysis_settings,
        }

    def current_payload(self) -> dict[str, Any]:
        return self._payload_from_loaded(self._loaded, self._qmap)

    def _state(
        self, payload: Any = None
    ) -> tuple[
        np.ndarray | None,
        Any,
        list[str],
        np.ndarray | None,
        np.ndarray | None,
        np.ndarray | None,
    ]:
        payload = payload if isinstance(payload, Mapping) else {}
        observed = payload.get("observed", self.observed)
        if observed is None:
            return (
                None,
                payload.get("qmap", self._qmap),
                ["no_observed"],
                None,
                None,
                None,
            )
        observed = np.asarray(observed)
        qmap = payload.get("qmap", self._qmap)
        flags: list[str] = []
        if qmap is None:
            qmap = self._fallback_qmap(observed.shape)
        else:
            qmap = _normalise_service_qmap(qmap, observed.shape)
        if _display_q_unit(qmap) == "pixel-q":
            flags.append("uncalibrated_pixel_q")
        detector_masks: list[np.ndarray] = []
        valid_mask = payload.get("valid_mask")
        if valid_mask is None:
            valid_mask = _read(qmap, ("valid_mask", "valid"), None)
        # A frame payload may explicitly carry ``valid_mask=None``.  That is
        # different from omitting the field: the former means this frame has
        # no loaded-image mask and must not inherit another worker's document
        # state.  The legacy document fallback remains for payloads that do
        # not provide either image state field.
        if (
            valid_mask is None
            and "valid_mask" not in payload
            and "qmap" not in payload
            and self._loaded is not None
        ):
            valid_mask = self._loaded.valid_mask
        if valid_mask is not None:
            valid_array = np.asarray(valid_mask, dtype=bool)
            if valid_array.shape == observed.shape:
                detector_masks.append(valid_array)
            else:
                raise ValueError(
                    f"valid_mask shape {valid_array.shape} does not match image shape {observed.shape}"
                )
        qmap_valid = _read(qmap, ("valid_mask", "valid"), None)
        if qmap_valid is not None:
            qmap_valid_array = np.asarray(qmap_valid, dtype=bool)
            if qmap_valid_array.shape == observed.shape:
                detector_masks.append(qmap_valid_array)
            else:
                raise ValueError(
                    f"qmap valid_mask shape {qmap_valid_array.shape} does not match image shape {observed.shape}"
                )
        qmap_mask = _read(qmap, ("mask", "invalid_mask", "bad_mask"), None)
        if qmap_mask is not None:
            qmap_mask_array = np.asarray(qmap_mask, dtype=bool)
            if qmap_mask_array.shape == observed.shape:
                detector_masks.append(~qmap_mask_array)
            else:
                raise ValueError(
                    f"qmap mask shape {qmap_mask_array.shape} does not match image shape {observed.shape}"
                )
        detector_valid = (
            np.logical_and.reduce(detector_masks) if detector_masks else None
        )
        external_mask = payload.get("external_mask")
        if external_mask is not None:
            external_array = np.asarray(external_mask, dtype=bool)
            if external_array.shape == observed.shape:
                external_mask = external_array
            else:
                raise ValueError(
                    f"external_mask shape {external_array.shape} does not match image shape {observed.shape}"
                )
        rois = payload.get("rois", ())
        roi_exclusion = None
        if rois:
            try:
                from .masking import combine_exclusion_masks

                qx = _read(qmap, ("qx", "qx_nm_inv"), None)
                qy = _read(qmap, ("qy", "qy_nm_inv"), None)
                roi_exclusion = combine_exclusion_masks(
                    observed.shape,
                    rois=rois,
                    qx=qx,
                    qy=qy,
                )
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"invalid ROI exclusion specification: {exc}") from exc
        return observed, qmap, flags, external_mask, roi_exclusion, detector_valid

    def _q_window(self, qmap: Any, shape: tuple[int, int]) -> tuple[float, float]:
        q = _read(qmap, ("q", "q_nm_inv", "q_map"), None)
        if q is None:
            qx = np.asarray(_read(qmap, ("qx", "qx_nm_inv")))
            qy = np.asarray(_read(qmap, ("qy", "qy_nm_inv")))
            q = np.hypot(qx, qy)
        values = np.asarray(q, dtype=float)
        finite = values[np.isfinite(values)]
        if not finite.size:
            raise ValueError(f"q map has no finite pixels for image shape {shape!r}")
        return float(np.min(finite)), float(np.max(finite))

    def _measure(
        self,
        observed: np.ndarray,
        qmap: Any,
        flags: list[str],
        *,
        mask: Any = None,
        analysis: Mapping[str, Any] | None = None,
        analysis_domain: AnalysisDomain | None = None,
        cancel_event: Any = None,
    ) -> Any:
        try:
            merged = deepcopy(self._analysis_settings)
            if isinstance(analysis, Mapping):
                merged = deep_merge_mapping(merged, analysis)
            if analysis_domain is None:
                analysis_domain, settings = _service_analysis_domain(
                    observed, qmap, mask=mask, analysis=merged
                )
            else:
                settings = _validated_analysis_settings(merged)
            ellipse_parameters = _ellipse_parameter_specs(
                settings,
                q_window=analysis_domain.q_window,
            )
            kwargs: dict[str, Any] = {
                "n_angular_bins": settings["n_angular_bins"],
                "n_ridge_angles": settings["n_ridge_angles"],
                "n_radial_bins": settings["n_radial_bins"],
                "mask": ~(analysis_domain.non_window_valid_mask
                           if settings["ridge_method"] == "butterfly_curvature"
                           else analysis_domain.fit_valid_mask),
                "ridge_method": settings["ridge_method"],
                "ridge_snr_threshold": settings["ridge_snr_threshold"],
                "ridge_min_peak_fraction": settings["ridge_min_peak_fraction"],
                "ridge_min_coverage": settings["ridge_min_coverage"],
                "draw_axis_deg": settings["draw_axis_deg"],
                "curvature_sigma": settings["curvature_sigma"],
                "curvature_percentile": settings["curvature_percentile"],
                "curvature_normal_step": settings["normal_step"],
                "p4_quality_thresholds": merged.get("p4_quality_thresholds"),
                "ellipse_parameters": ellipse_parameters,
                "ellipse_residual": settings["ellipse_residual"],
                "ellipse_multistart": settings["ellipse_multistart"],
                "butterfly_options": ({"max_nfev": settings["max_nfev"], **(settings.get("butterfly") or {})}
                                      if settings["ridge_method"] == "butterfly_curvature" else None),
                "cancel_event": cancel_event,
            }
            return _call_supported(
                measure_observables,
                observed,
                qmap,
                analysis_domain.q_window,
                **kwargs,
            )
        except AnalysisCancelled:
            raise
        except Exception as exc:
            flags.append(f"observables_failed:{type(exc).__name__}")
            flags.append(f"analysis_validation_failed:{exc}")
            return None

    def _result_mapping(self, observed: np.ndarray | None, qmap: Any, model: Any = None, residual: Any = None, *, parameters: Mapping[str, Mapping[str, Any]] | None = None, observables: Any = None, flags: Iterable[str] = (), fit: Any = None, mask: Any = None, analysis: Mapping[str, Any] | None = None, analysis_domain: AnalysisDomain | None = None) -> dict[str, Any]:
        analysis_settings = deepcopy(self._analysis_settings)
        if isinstance(analysis, Mapping):
            analysis_settings = deep_merge_mapping(analysis_settings, analysis)
        try:
            analysis_settings = _validated_analysis_settings(analysis_settings)
        except ValueError:
            # Measurement validation is reported through ``metrics.flags``;
            # keep the JSON/result boundary usable even for a failed request.
            analysis_settings = _json_safe(analysis_settings)
        if observed is None:
            public_parameters = _q_parameter_specs(
                parameters if parameters is not None else self._parameter_specs,
                qmap,
            )
            return {
                "observed": None,
                "model": None,
                "residual": None,
                "valid_mask": None,
                "mask": None,
                "parameters": public_parameters,
                "analysis": _json_safe(analysis_settings),
                "analysis_domain": None,
                "fit_audit": {},
                "metrics": {
                    "rmse": None,
                    "ndata": 0,
                    "flags": list(flags) + ["no_observed"],
                },
            }
        observed_array = np.asarray(observed, dtype=float)
        model_array = (
            None
            if model is None
            else np.array(np.asarray(model, dtype=float).reshape(observed_array.shape), copy=True)
        )
        if residual is None and model_array is not None:
            residual = observed_array - model_array
        residual_array = (
            None
            if residual is None
            else np.array(
                np.asarray(residual, dtype=float).reshape(observed_array.shape),
                copy=True,
            )
        )
        ridge_rows = _public_ridges(observables) if observables is not None else []
        ellipse = _public_ellipse(_read(observables, ("ellipse",), None)) if observables is not None else None
        if ellipse is not None:
            configured_ellipse = _ellipse_settings(analysis_settings)
            ellipse["constraint_config"] = _json_safe(configured_ellipse)
        lobe_radial_profiles = (
            _read(observables, ("lobe_radial_profiles", "radial_profiles"), None)
            if observables is not None
            else None
        )
        lobe_radial_peaks = (
            _read(observables, ("lobe_radial_peaks", "radial_peaks"), None)
            if observables is not None
            else None
        )
        all_flags = list(flags) + list(_read(observables, ("flags",), ()) if observables is not None else ())
        if ellipse is not None and ellipse.get("constraint_config") is not None:
            all_flags.append("ellipse_constraints_active")
        if fit is not None:
            all_flags.extend(list(_read(fit, ("flags",), ())))
        display_valid = np.ones(observed_array.shape, dtype=bool)
        if mask is not None:
            mask_array = np.asarray(mask, dtype=bool)
            if mask_array.shape != observed_array.shape:
                raise ValueError(
                    f"mask shape {mask_array.shape} does not match image shape {observed_array.shape}"
                )
            display_valid &= ~mask_array
        valid = (
            np.asarray(analysis_domain.fit_valid_mask, dtype=bool)
            if analysis_domain is not None
            else display_valid & np.isfinite(observed_array)
        )
        # NaN is intentional for display arrays: pyqtgraph/matplotlib treat
        # it as transparent, so masked detector pixels cannot look like a
        # fitted signal.  ``valid_mask`` remains the explicit JSON/UI mask.
        if model_array is not None:
            model_array[~valid] = np.nan
        if residual_array is not None:
            residual_array[~valid] = np.nan
        finite_residual = residual_array[valid & np.isfinite(residual_array)] if residual_array is not None else np.asarray([], dtype=float)
        rmse = float(np.sqrt(np.mean(finite_residual**2))) if finite_residual.size else None
        public_parameters = _q_parameter_specs(
            parameters if parameters is not None else self._parameter_specs,
            qmap,
        )
        metrics = {
            "rmse": _as_public_scalar(_read(fit, ("rmse",), rmse) if fit is not None else rmse),
            "ndata": int(_read(fit, ("ndata",), int(valid.sum()))) if fit is not None else int(valid.sum()),
            "valid_fraction": float(valid.mean()) if valid.size else None,
            "flags": sorted(set(str(item) for item in all_flags)),
            "domain_counts": (
                None if analysis_domain is None else analysis_domain.counts
            ),
        }
        if fit is not None:
            audit = _fit_audit(fit)
            metrics.update(
                {
                    "success": bool(_read(fit, ("success",), False)),
                    "nfev": _read(fit, ("nfev",), None),
                    "weighted_rmse": _as_public_scalar(_read(fit, ("weighted_rmse",), None)),
                    "condition_number": _as_public_scalar(_read(fit, ("condition_number",), None)),
                    "bound_flags": _json_safe(_read(fit, ("bound_flags",), {})),
                    "effective_bounds": _json_safe(_read(fit, ("effective_bounds",), {})),
                    "bound_flag_intensity_scale": _as_public_scalar(
                        _read(fit, ("bound_flag_intensity_scale",), None)
                    ),
                    "stderr": _json_safe(_read(fit, ("stderr",), {})),
                    **audit,
                }
            )
        else:
            audit = {}
        result = {
            "observed": observed_array,
            "model": model_array,
            "residual": residual_array,
            "valid_mask": valid,
            "mask": ~valid,
            "ridges": ridge_rows,
            "ridge_points": ridge_rows,
            # These are independent narrow-sector radial measurements around
            # observed lobe directions.  They remain separate from an
            # azimuthal-peak track whose q is only an annulus representative.
            "lobe_radial_profiles": _json_safe(lobe_radial_profiles),
            "lobe_radial_peaks": _json_safe(lobe_radial_peaks),
            "ellipse_fit": ellipse,
            "ellipses": [] if ellipse is None else ellipse.get("ellipses", []),
            "observables": observables,
            "butterfly": _json_safe(_read(observables, ("butterfly",), None)),
            "parameters": public_parameters,
            "analysis": _json_safe(analysis_settings),
            "analysis_domain": (
                None if analysis_domain is None else analysis_domain.to_summary()
            ),
            "fit_valid_mask": valid,
            "sampled_valid_mask": (
                valid
                if analysis_domain is None
                else analysis_domain.sampled_valid_mask
            ),
            "metrics": metrics,
            "fit_audit": audit,
            "flags": metrics["flags"],
        }
        return result

    def preview(
        self,
        *,
        parameters: Mapping[str, Any] | None = None,
        parameter_specs: Mapping[str, Any] | None = None,
        payload: Any = None,
        analysis_settings: Mapping[str, Any] | None = None,
        **extra: Any,
    ) -> dict[str, Any]:
        payload_mapping = payload if isinstance(payload, Mapping) else {}
        (
            observed,
            qmap,
            flags,
            external_mask,
            roi_exclusion,
            detector_valid,
        ) = self._state(payload_mapping)
        analysis = dict(self._analysis_settings)
        analysis = deep_merge_mapping(analysis, _analysis_payload(payload_mapping))
        if isinstance(analysis_settings, Mapping):
            analysis = deep_merge_mapping(analysis, analysis_settings)
        for alias in ("analysis", "measurement"):
            if isinstance(extra.get(alias), Mapping):
                analysis = deep_merge_mapping(analysis, extra[alias])
        specs = _q_parameter_specs(
            _parameter_specs(parameter_specs or parameters, self._parameter_specs),
            qmap,
        )
        scalar = {str(name): _read(value, ("value",), value) for name, value in (parameters or {}).items()} if isinstance(parameters, Mapping) else {}
        values = _core_parameter_set(specs, scalar)
        if observed is None:
            return self._result_mapping(None, qmap, parameters=specs, flags=flags, analysis=analysis)
        display_mask = _combined_exclusion_mask(
            detector_valid, external_mask, roi_exclusion
        )
        qx = np.asarray(_read(qmap, ("qx", "qx_nm_inv")), dtype=float)
        qy = np.asarray(_read(qmap, ("qy", "qy_nm_inv")), dtype=float)
        model = double_ellipse_intensity(
            qx,
            qy,
            values,
            reference_axis_deg=_reference_axis_deg(analysis),
        )
        observables = None
        try:
            domain, _ = _service_analysis_domain(
                observed,
                qmap,
                mask=external_mask,
                analysis=analysis,
                detector_valid=detector_valid,
                roi_exclusion=roi_exclusion,
            )
        except ValueError as exc:
            flags.append("observables_failed:ValueError")
            flags.append(f"analysis_validation_failed:{exc}")
            domain = None
        if domain is not None:
            observables = self._measure(
                observed,
                qmap,
                flags,
                mask=display_mask,
                analysis=analysis,
                analysis_domain=domain,
                cancel_event=_payload_option(payload_mapping, ("cancel_event",), None),
            )
        return self._result_mapping(observed, qmap, model, parameters=specs, observables=observables, flags=flags, mask=display_mask, analysis=analysis, analysis_domain=domain)

    def optimize(
        self,
        *,
        parameters: Mapping[str, Any] | None = None,
        parameter_specs: Mapping[str, Any] | None = None,
        payload: Any = None,
        sigma: Any = None,
        weights: Any = None,
        max_pixels: int | None = None,
        speed_cap: int | None = None,
        analysis_settings: Mapping[str, Any] | None = None,
        **extra: Any,
    ) -> dict[str, Any]:
        payload_mapping = payload if isinstance(payload, Mapping) else {}
        (
            observed,
            qmap,
            flags,
            external_mask,
            roi_exclusion,
            detector_valid,
        ) = self._state(payload_mapping)
        analysis = dict(self._analysis_settings)
        analysis = deep_merge_mapping(analysis, _analysis_payload(payload_mapping))
        if isinstance(analysis_settings, Mapping):
            analysis = deep_merge_mapping(analysis, analysis_settings)
        for alias in ("analysis", "measurement"):
            if isinstance(extra.get(alias), Mapping):
                analysis = deep_merge_mapping(analysis, extra[alias])
        specs = _q_parameter_specs(
            _parameter_specs(parameter_specs or parameters, self._parameter_specs),
            qmap,
        )
        scalar = {str(name): _read(value, ("value",), value) for name, value in (parameters or {}).items()} if isinstance(parameters, Mapping) else {}
        values = _core_parameter_set(specs, scalar)
        if observed is None:
            return self._result_mapping(None, qmap, parameters=specs, flags=flags, analysis=analysis)
        display_mask = _combined_exclusion_mask(
            detector_valid, external_mask, roi_exclusion
        )
        frame = LoadedImage(observed)
        try:
            normalized_analysis, _ = _resolved_analysis_settings(
                analysis,
                qmap,
                observed.shape,
            )
        except ValueError as exc:
            flags.append("intensity_fit_failed:ValueError")
            flags.append(f"analysis_validation_failed:{exc}")
            return self._result_mapping(
                observed,
                qmap,
                parameters=specs,
                flags=flags,
                analysis=analysis,
                mask=display_mask,
            )
        if max_pixels is None:
            max_pixels = _payload_option(
                payload_mapping,
                ("max_pixels", "fit_max_pixels", "speed_cap"),
                normalized_analysis.get("max_pixels", speed_cap),
            )
        try:
            max_pixels = int(max_pixels) if max_pixels is not None else None
        except (TypeError, ValueError) as exc:
            flags.append(f"intensity_fit_failed:{type(exc).__name__}")
            return self._result_mapping(observed, qmap, parameters=specs, flags=flags, analysis=analysis, mask=display_mask)
        if max_pixels == 0:
            max_pixels = None
        if max_pixels is not None and max_pixels < 0:
            flags.append("intensity_fit_failed:ValueError")
            return self._result_mapping(observed, qmap, parameters=specs, flags=flags, analysis=analysis, mask=display_mask)
        try:
            sigma_source = sigma if sigma is not None else _payload_option(payload_mapping, ("sigma",))
            weights_source = weights if weights is not None else _payload_option(payload_mapping, ("weights", "weight"))
            sigma_array = None if sigma_source is None else _resolve_fit_array(sigma_source, "sigma")
            weights_array = None if weights_source is None else _resolve_fit_array(weights_source, "weights")
            fit_kwargs: dict[str, Any] = {
                "initial": values,
                # Full-pixel refinement is the service default.  Sampling is
                # opt-in through the explicit max_pixels/speed_cap payload.
                "max_pixels": max_pixels,
                "scales": normalized_analysis["scales"],
                "seed": normalized_analysis["seed"],
                "robust_loss": normalized_analysis["robust_loss"],
                "f_scale": normalized_analysis["f_scale"],
                "max_nfev": normalized_analysis["max_nfev"],
                "multistart": normalized_analysis["full2d_multistart"],
                "reference_axis_deg": _reference_axis_deg(analysis),
                "auto_scale_initial": bool(
                    analysis.get(
                        "auto_scale_initial",
                        _uses_default_intensity_scale(values)
                        and not _has_explicit_intensity_scale(parameters, parameter_specs),
                    )
                ),
                "cancel_event": _payload_option(
                    payload_mapping, ("cancel_event",), None
                ),
            }
            if sigma_array is not None:
                fit_kwargs["sigma"] = sigma_array
            if weights_array is not None:
                fit_kwargs["weights"] = weights_array
            domain, _ = _service_analysis_domain(
                observed,
                qmap,
                mask=external_mask,
                analysis=normalized_analysis,
                sigma=sigma_array,
                weights=weights_array,
                detector_valid=detector_valid,
                roi_exclusion=roi_exclusion,
            )
            fit_mask = ~domain.fit_valid_mask
            fit_kwargs["mask"] = fit_mask if np.any(fit_mask) else None
            fit_kwargs["q_window"] = domain.q_window
            fit = _call_supported(fit_intensity_model, frame, qmap, **fit_kwargs)
        except AnalysisCancelled:
            raise
        except Exception as exc:
            flags.append(f"intensity_fit_failed:{type(exc).__name__}")
            return self._result_mapping(observed, qmap, parameters=specs, flags=flags, analysis=analysis, mask=display_mask)
        fitted_values = parameter_values(_read(fit, ("parameters",), values))
        result_specs = _updated_specs(specs, fitted_values, stderr=_read(fit, ("stderr",), {}))
        if bool(_payload_option(payload_mapping, ("commit_parameters", "commit"), True)):
            self._parameter_specs = deepcopy(result_specs)
        sampled_indices = _read(fit, ("sampled_indices",), None)
        if sampled_indices is not None:
            domain = domain.with_sampled_indices(sampled_indices)
        observables = self._measure(
            observed,
            qmap,
            flags,
            mask=display_mask,
            analysis=analysis,
            analysis_domain=domain,
            cancel_event=_payload_option(payload_mapping, ("cancel_event",), None),
        )
        return self._result_mapping(observed, qmap, fit.model_image, observed - fit.model_image, parameters=result_specs, observables=observables, flags=flags, fit=fit, mask=display_mask, analysis=analysis, analysis_domain=domain)

    def measure_geometry(
        self,
        *,
        parameters: Mapping[str, Any] | None = None,
        parameter_specs: Mapping[str, Any] | None = None,
        payload: Any = None,
        analysis_settings: Mapping[str, Any] | None = None,
        **extra: Any,
    ) -> dict[str, Any]:
        """Explicitly remeasure the observed ridge and constrained ellipse.

        This action is deliberately separate from the pixel-wise ``Optimize``
        button.  It gives a user a reproducible geometry-only operation for
        large detector frames and makes the active ridge/ellipse constraints
        visible in the returned analysis mapping.
        """

        payload_mapping = payload if isinstance(payload, Mapping) else {}
        observed, qmap, flags, external_mask, roi_exclusion, detector_valid = self._state(
            payload_mapping
        )
        analysis = dict(self._analysis_settings)
        analysis = deep_merge_mapping(analysis, _analysis_payload(payload_mapping))
        if isinstance(analysis_settings, Mapping):
            analysis = deep_merge_mapping(analysis, analysis_settings)
        for alias in ("analysis", "measurement"):
            if isinstance(extra.get(alias), Mapping):
                analysis = deep_merge_mapping(analysis, extra[alias])
        specs = _q_parameter_specs(
            _parameter_specs(parameter_specs or parameters, self._parameter_specs),
            qmap,
        )
        if observed is None:
            # Keep the compatibility seam for a not-yet-loaded document: the
            # real loaded-frame path below measures geometry directly, while
            # lightweight injected engines may still provide a preview result
            # containing the observed ellipse.
            result = self.preview(
                parameters=parameters,
                parameter_specs=parameter_specs,
                payload=payload,
                analysis_settings=analysis_settings,
                **extra,
            )
            return self._finalize_geometry_result(result)
        display_mask = _combined_exclusion_mask(
            detector_valid, external_mask, roi_exclusion
        )
        try:
            domain, _ = _service_analysis_domain(
                observed,
                qmap,
                mask=external_mask,
                analysis=analysis,
                detector_valid=detector_valid,
                roi_exclusion=roi_exclusion,
            )
            observables = self._measure(
                observed,
                qmap,
                flags,
                mask=display_mask,
                analysis=analysis,
                analysis_domain=domain,
                cancel_event=_payload_option(payload_mapping, ("cancel_event",), None),
            )
        except AnalysisCancelled:
            raise
        except ValueError as exc:
            flags.append("observables_failed:ValueError")
            flags.append(f"analysis_validation_failed:{exc}")
            domain = None
            observables = None
        result = self._result_mapping(
            observed,
            qmap,
            parameters=specs,
            observables=observables,
            flags=flags,
            mask=display_mask,
            analysis=analysis,
            analysis_domain=domain,
        )
        return self._finalize_geometry_result(result)

    def _finalize_geometry_result(self, result: dict[str, Any]) -> dict[str, Any]:
        ellipse = result.get("ellipse_fit") if isinstance(result, Mapping) else None
        if not isinstance(ellipse, Mapping):
            ellipse = {}
        geometry_parameters = ellipse.get(
            "parameters", ellipse.get("parameter_values", {})
        )
        if not isinstance(geometry_parameters, Mapping):
            geometry_parameters = {}
        geometry_parameters = dict(geometry_parameters)
        # Public geometry rows use degrees and the active q-map unit.  Raw
        # core radians remain available only inside the nested fit object.
        if geometry_parameters.get("theta_deg") is None and geometry_parameters.get("theta") is not None:
            try:
                geometry_parameters["theta_deg"] = float(
                    np.degrees(float(geometry_parameters["theta"]))
                )
            except (TypeError, ValueError):
                pass
        geometry_parameters.pop("theta", None)
        butterfly = result.get("butterfly") if isinstance(result, Mapping) else None
        candidate = butterfly.get("candidate_fit") if isinstance(butterfly, Mapping) else None
        for source in (ellipse, candidate if isinstance(candidate, Mapping) else {}):
            for name in (
                "Ln_from_minor_axis_nm",
                "Lz_from_draw_axis_nm",
                "L_from_major_axis_nm",
                "L_N",
                "L_z",
                "ellipticity",
                "q_star_from_arcs",
                "L_from_observed_radius_nm",
                "q_star_source",
            ):
                if geometry_parameters.get(name) is None and source.get(name) is not None:
                    geometry_parameters[name] = source[name]
        candidate_radial_q_unit = _copy_candidate_radial_comparison(
            geometry_parameters, candidate
        )
        withhold_shape = _ring_only_butterfly_shape(ellipse, candidate, butterfly)
        _stash_unpublished_periods(
            geometry_parameters,
            butterfly=butterfly,
            ellipse=ellipse,
            candidate=candidate,
            allow_candidates=not withhold_shape,
        )
        if withhold_shape:
            # Solver values stay on candidate_fit.  A bound hit or a major
            # axis longer than the first-order scale is not a measured ellipse.
            _withhold_unpublished_shape_parameters(geometry_parameters)
        intensity_parameters = deepcopy(result.get("parameters", {}))
        try:
            geometry_rmse = float(ellipse.get("rmse"))
            if not np.isfinite(geometry_rmse):
                geometry_rmse = None
        except (TypeError, ValueError):
            geometry_rmse = None
        geometry_ndata = ellipse.get("n_points")
        try:
            geometry_ndata = int(geometry_ndata)
        except (TypeError, ValueError):
            geometry_ndata = 0
        geometry_q_unit = str(ellipse.get("q_unit", "unknown") or "unknown")
        if geometry_q_unit == "unknown" and candidate_radial_q_unit not in (None, ""):
            geometry_q_unit = str(candidate_radial_q_unit)
        # Preview's intensity model is intentionally discarded for this
        # action.  Its residual would otherwise be a misleading RMSE for a
        # geometry-only measurement.
        result["intensity_parameters"] = intensity_parameters
        result["geometry_parameters"] = deepcopy(geometry_parameters)
        result["candidate_geometry_parameters"] = _candidate_geometry_parameters(ellipse, candidate)
        result["geometry_parameter_units"] = {
            "a": geometry_q_unit,
            "b": geometry_q_unit,
            "axis_ratio": "1",
            "center_qx": geometry_q_unit,
            "center_qy": geometry_q_unit,
            "theta_deg": "degree",
            "L_N": "nm",
            "L_z": "nm",
            "Ln_from_minor_axis_nm": "nm",
            "Lz_from_draw_axis_nm": "nm",
            "L_from_major_axis_nm": "nm",
            "Ln_candidate_from_minor_axis_nm": "nm",
            "Lz_candidate_from_draw_axis_nm": "nm",
            "L_candidate_from_major_axis_nm": "nm",
            "q_star_from_arcs": geometry_q_unit,
            "observed_arc_q_median": geometry_q_unit,
            "radial_hint_q": geometry_q_unit,
            "L_from_observed_radius_nm": "nm",
            "q_star_source": "",
            "ellipticity": "1",
            "eccentricity": "1",
        }
        result["geometry_metrics"] = {
            "rmse": geometry_rmse,
            "ndata": geometry_ndata,
            "q_unit": geometry_q_unit,
            "source": "measured_ellipse_fit",
        }
        result["model"] = None
        result["residual"] = None
        result["model_status"] = "unfitted_preview"
        metrics = dict(result.get("metrics", {}))
        metrics.update(
            {
                "rmse": geometry_rmse,
                "geometry_rmse": geometry_rmse,
                "intensity_model_rmse": None,
                "ndata": geometry_ndata,
                "q_unit": geometry_q_unit,
                "model_status": "unfitted_preview",
                "success": bool(ellipse.get("success", False)),
            }
        )
        result["metrics"] = metrics
        result["geometry_action"] = "remeasure"
        result["flags"] = sorted(
            set(str(item) for item in result.get("flags", ()))
            | {"geometry_remeasured", "intensity_model_unfitted"}
        )
        result["metrics"]["flags"] = list(result["flags"])
        return result

    # Clear aliases keep the action discoverable for older notebooks and the
    # Qt button without introducing another scientific implementation.
    remeasure_geometry = measure_geometry

    def refine_geometry(
        self,
        *,
        parameters: Mapping[str, Any] | None = None,
        parameter_specs: Mapping[str, Any] | None = None,
        payload: Any = None,
        analysis_settings: Mapping[str, Any] | None = None,
        **extra: Any,
    ) -> dict[str, Any]:
        """Run the geometry-only constrained ridge fit as an explicit action."""

        result = self.measure_geometry(
            parameters=parameters,
            parameter_specs=parameter_specs,
            payload=payload,
            analysis_settings=analysis_settings,
            **extra,
        )
        result["geometry_action"] = "refine"
        result["flags"] = sorted(
            set(str(item) for item in result.get("flags", ()))
            | {"geometry_refined"}
        )
        result["metrics"]["flags"] = list(result["flags"])
        return result

    fit_geometry = refine_geometry

    def analyze_frame(self, frame: Any, initial: Any = None, *, warm_start: bool = False, config: Any = None) -> dict[str, Any]:
        path = _read(frame, ("path", "input_path"), frame)
        frame_selector, dataset = _frame_selectors(frame)
        payload = self.load_image(path, frame=frame_selector, dataset=dataset)
        params = self.parameters
        if warm_start and initial is not None:
            # Batch normally sanitizes this state before reaching the service,
            # but direct callers use the same public seam.  In particular,
            # trace envelopes remain correction evidence and cannot be passed
            # to the intensity optimizer as a parameter mapping.
            seed = _warm_start_seed(initial)
            if seed is not None:
                params = seed
        config_analysis = _analysis_payload(config)
        result = self.optimize(
            parameters=params,
            parameter_specs=params if _is_spec_mapping(params) else self.parameters,
            payload=payload,
            analysis_settings=config_analysis,
        )
        result["frame"] = str(path)
        result["frame_selector"] = frame_selector
        result["dataset"] = dataset
        result["time"] = _read(frame, ("time", "timestamp"), None)
        return result

    def batch(self, *, parameters: Mapping[str, Any] | None = None, parameter_specs: Mapping[str, Any] | None = None, payload: Any = None, **_: Any) -> dict[str, Any]:
        specs = _parameter_specs(parameter_specs or parameters, self._parameter_specs)
        payload_mapping = payload if isinstance(payload, Mapping) else {}
        frames = list(payload_mapping.get("frames", ()))
        mode = str(payload_mapping.get("mode", "warm_start"))
        raw_stage = payload_mapping.get("stage")
        if raw_stage is None:
            # Preserve the historical service.batch contract: absent stage
            # means the pixel-wise optimizer path.  A caller can opt into
            # geometry-only processing with either stage="geometry" or
            # full2d=False.
            stage = "full2d" if bool(payload_mapping.get("full2d", True)) else "geometry"
        else:
            stage = str(raw_stage).strip().lower().replace("-", "_")
            if stage in {"geometry_only", "measure_geometry", "refine_geometry", "ridge"}:
                stage = "geometry"
            elif stage in {"intensity", "pixel", "pixel_fit", "optimize", "full_2d"}:
                stage = "full2d"
            elif stage in {"butterfly_evaluate", "arcs", "ellipse", "butterfly_arcs"}:
                stage = "butterfly"
            elif stage in {"butterfly_trace", "trace_only"}:
                stage = "butterfly_trace"
            if stage not in {"geometry", "full2d", "butterfly", "butterfly_trace"}:
                raise ValueError(
                    "batch stage must be 'geometry', 'full2d', 'butterfly', or 'butterfly_trace'"
                )
            if "full2d" in payload_mapping and bool(payload_mapping["full2d"]) != (stage == "full2d"):
                raise ValueError("batch stage and full2d disagree")
        if not frames:
            return {"records": [], "results": [], "mode": mode, "flags": [*SERVICE_FLAGS, "no_batch_frames"]}

        # Carry the rich UI state into every frame; the core batch runner still
        # owns natural ordering, failure isolation, warm-start lineage and
        # optional checkpointing.
        base_dir_value = payload_mapping.get("base_dir")
        base_dir = None
        if isinstance(base_dir_value, (str, Path)):
            base_dir = Path(base_dir_value).expanduser()
            if not base_dir.is_absolute():
                base_dir = (Path.cwd() / base_dir).resolve(strict=False)

        def resolve_batch_path(value: Any) -> Any:
            if isinstance(value, Mapping) and any(
                name in value for name in ("path", "file", "source")
            ):
                resolved = dict(value)
                for name in ("path", "file", "source"):
                    if name in resolved:
                        resolved[name] = resolve_batch_path(resolved[name])
                        break
                return resolved
            if (
                base_dir is not None
                and isinstance(value, (str, Path))
                and str(value).strip().casefold() not in {"in-memory", "in_memory"}
            ):
                candidate = Path(value).expanduser()
                if not candidate.is_absolute():
                    return (base_dir / candidate).resolve(strict=False)
            return value

        original_mask = payload_mapping.get(
            "external_mask", payload_mapping.get("mask_path", payload_mapping.get("mask"))
        )
        original_valid_mask = payload_mapping.get(
            "valid_mask", payload_mapping.get("valid_mask_path")
        )
        original_qmap = payload_mapping.get("qmap")
        poni_identity = payload_mapping.get(
            "poni", payload_mapping.get("poni_path", self.poni_path)
        )
        original_poni_obj = self._poni
        original_poni_path = self.poni_path
        original_poni = resolve_batch_path(poni_identity)
        if isinstance(original_poni, str) and original_poni.casefold() in {"in-memory", "in_memory"}:
            original_poni = None
        original_mask = resolve_batch_path(original_mask)
        original_valid_mask = resolve_batch_path(original_valid_mask)
        original_rois = payload_mapping.get("rois", ())
        original_analysis = _analysis_payload(payload_mapping)
        selection = payload_mapping.get("selection", {})
        if not isinstance(selection, Mapping):
            selection = {}
        # Payload-level aliases make the Qt and Python batch seams equally
        # useful while keeping the persisted analysis mapping unchanged.
        series = payload_mapping.get("series", selection.get("series"))
        start = payload_mapping.get("start", selection.get("start"))
        stop = payload_mapping.get("stop", selection.get("stop"))
        stride = payload_mapping.get("stride", selection.get("stride", 1))

        def geometry_seed_analysis(initial: Any) -> dict[str, Any]:
            """Carry only measured-geometry values into a warm-start frame."""

            analysis = dict(original_analysis)
            source = _read(initial, ("geometry_parameters",), None)
            if not isinstance(source, Mapping):
                ellipse_fit = _read(initial, ("ellipse_fit", "ellipse"), None)
                source = _read(ellipse_fit, ("parameters", "parameter_values"), None)
                if not isinstance(source, Mapping):
                    source = ellipse_fit if isinstance(ellipse_fit, Mapping) else None
            if not isinstance(source, Mapping):
                butterfly_section = _read(initial, ("butterfly",), None)
                candidate = (
                    _read(butterfly_section, ("candidate_fit",), None)
                    if isinstance(butterfly_section, Mapping)
                    else _read(initial, ("candidate_fit",), None)
                )
                if isinstance(candidate, Mapping):
                    source = candidate
            if not isinstance(source, Mapping):
                source = initial if isinstance(initial, Mapping) else {}
            if not source:
                return analysis
            ellipse = dict(analysis.get("ellipse") or {})
            for name in ("a", "b", "axis_ratio", "center_qx", "center_qy"):
                if source.get(name) is not None:
                    ellipse[name] = source[name]
            theta = source.get("theta_deg", source.get("angle_deg"))
            if theta is None and source.get("theta") is not None:
                try:
                    theta = float(np.degrees(float(source["theta"])))
                except (TypeError, ValueError):
                    theta = None
            if theta is not None:
                ellipse["angle_deg"] = theta
            if ellipse:
                analysis["ellipse"] = ellipse
            return analysis

        def butterfly_analysis(initial: Any, *, recipe_stage: str) -> dict[str, Any]:
            """Force the observed-arc recipe without changing other analysis keys."""

            analysis = geometry_seed_analysis(initial) if recipe_stage == "evaluate" else dict(original_analysis)
            analysis["ridge_method"] = "butterfly_curvature"
            explicit_butterfly = analysis.get("butterfly") if isinstance(analysis.get("butterfly"), Mapping) else {}
            butterfly = dict(explicit_butterfly)
            butterfly["stage"] = recipe_stage
            # Batch evaluate publishes arcs and the candidate ellipse.  The
            # interactive sensitivity / resample study is opt-in; leaving it
            # on makes a detector-sized in-situ series look hung.
            if "sensitivity" not in explicit_butterfly:
                butterfly["sensitivity"] = False
            if "resamples" not in explicit_butterfly:
                butterfly["resamples"] = 0
            if "run_wang_check" not in explicit_butterfly:
                butterfly["run_wang_check"] = False
            if "companion_observables" not in explicit_butterfly:
                butterfly["companion_observables"] = False
            analysis["butterfly"] = butterfly
            window = analysis.get("q_window", analysis.get("q_range"))
            if (
                analysis.get("q_min") is None
                and analysis.get("q_max") is None
                and isinstance(window, (list, tuple))
                and len(window) == 2
            ):
                analysis["q_min"], analysis["q_max"] = window[0], window[1]
            return analysis

        def analyze_with_state(frame: Any, initial: Any = None, *, warm_start: bool = False, config: Any = None) -> dict[str, Any]:
            del config
            path = _read(frame, ("path", "input_path"), frame)
            frame_selector, dataset = _frame_selectors(frame)
            load_kwargs = {
                "frame": frame_selector,
                "dataset": dataset,
                "valid_mask": original_valid_mask,
                "external_mask": original_mask,
                "mask_frame": payload_mapping.get("mask_frame"),
                "mask_dataset": payload_mapping.get("mask_dataset"),
                "poni": original_poni,
            }
            try:
                state = self.load_image(
                    path,
                    **load_kwargs,
                    commit=False,
                    base_poni=original_poni_obj,
                    base_poni_path=original_poni_path,
                )
            except TypeError:
                state = self.load_image(path, **load_kwargs)
            selected = specs
            initial_seed = initial
            if warm_start and initial is not None:
                initial_seed = _warm_start_seed(initial)
                if initial_seed is not None:
                    selected = initial_seed
            frame_payload = dict(state)
            # Keep this frame's loaded image, mask, and q-map in the worker
            # payload.  Do not let optimize() reconstruct them from the
            # service document, which another concurrent frame may replace.
            frame_payload.update(
                {
                    "observed": state.get("observed"),
                    "valid_mask": state.get("valid_mask"),
                    "qmap": state.get("qmap"),
                }
            )
            if original_qmap is not None:
                frame_payload["qmap"] = _normalise_service_qmap(
                    original_qmap, np.asarray(state["observed"]).shape
                )
            if original_mask is not None and "external_mask" not in frame_payload:
                frame_payload["external_mask"] = original_mask
            if original_valid_mask is not None:
                frame_payload["valid_mask"] = state.get("valid_mask")
            if original_rois:
                frame_payload["rois"] = original_rois
            if stage == "butterfly":
                frame_payload["analysis"] = butterfly_analysis(initial_seed, recipe_stage="evaluate")
            elif stage == "butterfly_trace":
                frame_payload["analysis"] = butterfly_analysis(initial_seed, recipe_stage="trace")
            elif stage == "geometry":
                frame_payload["analysis"] = geometry_seed_analysis(initial_seed)
            else:
                frame_payload["analysis"] = dict(original_analysis)
            frame_payload["commit_parameters"] = False
            frame_payload["stage"] = stage
            frame_payload["cancel_event"] = payload_mapping.get("cancel_event")
            if stage in {"geometry", "butterfly", "butterfly_trace"}:
                # Keep the intensity parameter table intact.  The measured
                # ellipse settings live in ``analysis.ellipse`` and the
                # returned batch result is adapted to use geometry params for
                # longitudinal exports.
                geometry_action = (
                    self.measure_geometry if stage == "butterfly_trace" else self.refine_geometry
                )
                result = geometry_action(
                    parameters=specs,
                    parameter_specs=specs,
                    payload=frame_payload,
                )
            else:
                result = self.optimize(
                    parameters=selected,
                    parameter_specs=selected if _is_spec_mapping(selected) else specs,
                    payload=frame_payload,
                )
                result["intensity_parameters"] = deepcopy(result.get("parameters", {}))
                result["parameter_stage"] = "full2d"
            if stage in {"geometry", "butterfly", "butterfly_trace"}:
                result["intensity_parameters"] = deepcopy(result.get("parameters", {}))
                result["geometry_parameters"] = deepcopy(result.get("geometry_parameters", {}))
                result["parameters"] = deepcopy(result["geometry_parameters"])
                result["parameter_stage"] = stage
            result["stage"] = stage
            result["frame"] = str(path)
            result["frame_selector"] = frame_selector
            result["dataset"] = dataset
            result["time"] = _read(frame, ("time", "timestamp"), None)
            return result

        # Each frame request is explicitly side-effect free.  Do not restore a
        # pre-batch snapshot afterwards: a cancelled/stale batch may finish
        # after the user has already committed newer parameters.
        output_dir = payload_mapping.get("output_dir", payload_mapping.get("output"))
        stream_writer = None
        if output_dir and bool(payload_mapping.get("stream", False)):
            from .export import StreamingBatchExporter

            stream_writer = StreamingBatchExporter(
                output_dir,
                provenance={"source": "ButterflySAXS UI", "stream": True},
                force=bool(
                    payload_mapping.get("force", False)
                    or payload_mapping.get("resume", False)
                ),
                resume=bool(payload_mapping.get("resume", False)),
                analyzer_identity="butterfly_saxs.service.ButterflyAnalysisService.batch",
            )
        try:
            run = run_batch(
                frames,
                analyze_with_state,
                analyzer_identity="butterfly_saxs.service.ButterflyAnalysisService.batch",
                mode=mode,
                config={
                "parameters": specs,
                "analysis": original_analysis,
                "stage": stage,
                "full2d": stage == "full2d",
                "poni_path": (
                    os.fspath(original_poni)
                    if isinstance(original_poni, (str, Path))
                    else "in-memory"
                ),
                "poni_object": (
                    _geometry_identity(self._poni)
                    if original_poni is None and self._poni is not None
                    else (
                        _geometry_identity(original_poni)
                        if original_poni is not None
                        and not isinstance(original_poni, (str, Path))
                        else None
                    )
                ),
                "mask_path": payload_mapping.get("mask_path", original_mask),
                "valid_mask_path": payload_mapping.get("valid_mask_path", original_valid_mask),
                # Array/q-map inputs are fit-defining even when no file path
                # exists.  The batch fingerprint serializes their content
                # digest and the worker applies the same payload below.
                "qmap": original_qmap,
                "external_mask": original_mask,
                "valid_mask": original_valid_mask,
                "rois": original_rois,
                "base_dir": payload_mapping.get("base_dir"),
                "mask_frame": payload_mapping.get("mask_frame"),
                "mask_dataset": payload_mapping.get("mask_dataset"),
                "selection": {
                    "series": series,
                    "start": start,
                    "stop": stop,
                    "stride": stride,
                },
                },
                manifest=payload_mapping.get("manifest"),
                checkpoint=payload_mapping.get("checkpoint"),
                resume=bool(payload_mapping.get("resume", False)),
                series=series,
                start=start,
                stop=stop,
                stride=stride,
                frame_range=payload_mapping.get("frame_range"),
                cancel_event=payload_mapping.get("cancel_event"),
                progress=payload_mapping.get("progress"),
                result_sink=None if stream_writer is None else stream_writer.write,
                retain_results=stream_writer is None,
                restore_frame=None if stream_writer is None else stream_writer.can_restore,
                max_workers=payload_mapping.get("max_workers", 1),
            )
            if stream_writer is not None:
                outputs = {
                    key: str(path)
                    for key, path in stream_writer.finalize(run).items()
                }
            else:
                outputs = {}
        except BaseException:
            if stream_writer is not None:
                stream_writer.abort()
            raise
        records: list[dict[str, Any]] = []
        for item in run.frame_results:
            result = item.result if item.result is not None else {}
            metrics = _read(result, ("metrics",), {})
            frame_selector, dataset = _frame_selectors(item.frame)
            records.append(
                {
                    "frame": str(_read(item.frame, ("path",), item.frame)),
                    "frame_selector": frame_selector,
                    "dataset": dataset,
                    "time": _read(item.frame, ("time",), None),
                    "status": item.status,
                    "error": item.error,
                    "diagnostic": item.diagnostic,
                    "traceback": item.traceback,
                    "warm_start_from": item.warm_start_from,
                    "elapsed_s": item.elapsed_s,
                    "resumed": bool(item.resumed),
                    "stage": str(_read(result, ("stage",), stage)),
                    "parameter_stage": str(
                        _read(result, ("parameter_stage",), stage)
                    ),
                    "rmse": _read(metrics, ("rmse",), None),
                    "geometry_rmse": _read(metrics, ("geometry_rmse",), None),
                    "q_unit": _read(
                        _read(result, ("geometry_metrics",), {}),
                        ("q_unit",),
                        _read(metrics, ("q_unit",), None),
                    ),
                    "geometry_metrics": _read(result, ("geometry_metrics",), {}),
                    "geometry_parameter_units": _read(
                        result, ("geometry_parameter_units",), {}
                    ),
                    "flags": _batch_record_flags(result, metrics),
                    "parameters": _read(result, ("parameters",), {}),
                    "geometry_parameters": _read(
                        result, ("geometry_parameters",), {}
                    ),
                    "candidate_geometry_parameters": _read(
                        result, ("candidate_geometry_parameters",), {}
                    ),
                    "quantitative_parameters": _read(
                        _read(result, ("butterfly",), {}), ("quantitative_parameters",), {}
                    ),
                    "measurement_status": _read(
                        _read(result, ("butterfly",), {}), ("measurement_status",), None
                    ),
                    "warm_start_eligible": _read(
                        _read(result, ("butterfly",), {}), ("warm_start_eligible",), False
                    ),
                    "intensity_parameters": _read(
                        result, ("intensity_parameters",), {}
                    ),
                    "arc_sides": _arc_side_summary(result),
                    "q_star_from_arcs": _read(
                        _read(result, ("geometry_parameters",), {}),
                        ("q_star_from_arcs",),
                        None,
                    ),
                    "observed_arc_q_median": _read(
                        _read(result, ("geometry_parameters",), {}),
                        ("observed_arc_q_median",),
                        None,
                    ),
                    "radial_hint_q": _read(
                        _read(result, ("geometry_parameters",), {}),
                        ("radial_hint_q",),
                        None,
                    ),
                    "radial_hint_selection_status": _read(
                        _read(result, ("geometry_parameters",), {}),
                        ("radial_hint_selection_status",),
                        None,
                    ),
                    "radial_hint_reason": _read(
                        _read(result, ("geometry_parameters",), {}),
                        ("radial_hint_reason",),
                        None,
                    ),
                    "observed_arc_q_source": _read(
                        _read(result, ("geometry_parameters",), {}),
                        ("observed_arc_q_source",),
                        None,
                    ),
                    "radial_arc_comparison": _read(
                        _read(
                            _read(result, ("butterfly",), {}),
                            ("candidate_fit",),
                            {},
                        ),
                        ("radial_arc_comparison",),
                        None,
                    ),
                    "L_from_observed_radius_nm": _read(
                        _read(result, ("geometry_parameters",), {}),
                        ("L_from_observed_radius_nm",),
                        None,
                    ),
                    "q_star_source": _read(
                        _read(result, ("geometry_parameters",), {}),
                        ("q_star_source",),
                        None,
                    ),
                    "Ln_candidate_from_minor_axis_nm": _read(
                        _read(result, ("geometry_parameters",), {}),
                        ("Ln_candidate_from_minor_axis_nm",),
                        None,
                    ),
                    "Lz_candidate_from_draw_axis_nm": _read(
                        _read(result, ("geometry_parameters",), {}),
                        ("Lz_candidate_from_draw_axis_nm",),
                        None,
                    ),
                    "L_candidate_from_major_axis_nm": _read(
                        _read(result, ("geometry_parameters",), {}),
                        ("L_candidate_from_major_axis_nm",),
                        None,
                    ),
                    "quality_status": _read(
                        _read(_read(result, ("butterfly",), {}), ("quality",), {}),
                        ("status",),
                        _read(_read(result, ("ellipse_fit",), {}), ("quality_status",), None),
                    ),
                    "ellipse_kind": _ellipse_kind_for_record(result),
                }
            )
        if output_dir and stream_writer is None:
            from .export import export_batch

            outputs = {
                key: str(path)
                for key, path in export_batch(
                    run,
                    output_dir,
                    provenance={"source": "ButterflySAXS UI"},
                    # The runner has already verified checkpoint hashes when
                    # resuming, so refreshing this known export bundle is
                    # safe and avoids forcing users to enable overwrite for a
                    # normal resume.
                    force=bool(
                        payload_mapping.get("force", False)
                        or payload_mapping.get("resume", False)
                    ),
                ).items()
            }
        return {
            "records": _json_safe(records),
            "results": records,
            "mode": run.mode,
            "stage": stage,
            "selection": _json_safe(getattr(run, "selection", {})),
            "cancelled": bool(getattr(run, "cancelled", False)),
            "elapsed_s": getattr(run, "elapsed_s", None),
            "processed_count": int(getattr(run, "processed_count", len(run.frame_results))),
            "total_count": int(getattr(run, "total_count", len(run.frame_results))),
            "outputs": outputs,
            "checkpoint": str(run.checkpoint) if run.checkpoint is not None else None,
            "compute_runtime": _json_safe(getattr(run, "compute_runtime", None)),
            "flags": list(SERVICE_FLAGS),
        }

    def preflight(self, package: str | Path, **kwargs: Any) -> dict[str, Any]:
        """Run the same read-only preflight contract used by the CLI."""

        from .preflight import run_preflight

        if kwargs.get("poni") is None and self.poni_path not in {None, "in-memory"}:
            kwargs["poni"] = self.poni_path
        return run_preflight(package, **kwargs)


AnalysisService = ButterflyAnalysisService

__all__ = [
    "AnalysisService",
    "ButterflyAnalysisService",
    "DEFAULT_ANALYSIS_SETTINGS",
    "DEFAULT_MEASUREMENT_SETTINGS",
    "SERVICE_FLAGS",
]
