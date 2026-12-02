"""Bounded geometric fitting for labelled butterfly SAXS arcs.

The ordinary ellipse fitter is intentionally permissive about branch and
quadrant assignment.  Arc fitting is a different contract: each observed
point arrives with an already reviewed branch, side, and arc interval.  The
labels are therefore treated as supervision.  A malformed or unknown label is
excluded and is reported in the point diagnostics; it is never replaced by a
nearest-branch guess.

The optimizer and parameter representation are the canonical ones from
``butterfly_saxs.ellipse``.  Only the residual adapter is specific to this
module: it projects each point onto its assigned, bounded half ellipse and
keeps both endpoints in the candidate set.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from copy import deepcopy
from numbers import Integral
from typing import Any, NamedTuple

import numpy as np

from ._primitives import finite_float as _as_finite, is_bool as _is_bool
from .cancellation import raise_if_cancelled
from .ellipse import (
    EllipseFitResult,
    EllipseGeometry,
    _closest_ellipse_distances,
    _coverage,
    _make_parameter_set,
    _multistart_parameter_sets,
    _run_fit,
    _validate_multistart_count,
    ellipse_implicit,
    ellipse_sampson_residuals,
)
from .parameters import ParameterSet


_TAU = 2.0 * math.pi
_HALF_PI = 0.5 * math.pi
_PROJECTION_GRID = 64
_FLAT_PROJECTION_GRID = 128
_PROJECTION_FRACTION = np.linspace(0.0, 1.0, _PROJECTION_GRID + 1, dtype=float)[None, :]
_FLAT_PROJECTION_FRACTION = np.linspace(0.0, 1.0, _FLAT_PROJECTION_GRID + 1, dtype=float)[None, :]


class _CompiledRect(NamedTuple):
    ox: float
    oy: float
    tx: float
    ty: float
    nx: float
    ny: float
    t_lo: float
    t_hi: float
    n_lo: float
    n_hi: float
    component_id: Any
    segment_index: int


class _BranchRect(NamedTuple):
    rect: _CompiledRect
    base_t: float
    cos_t: float
    sin_t: float
    amp_t: float
    base_n: float
    cos_n: float
    sin_n: float
    amp_n: float
    reachable: bool


def _compile_rectangle(rectangle: Mapping[str, Any]) -> _CompiledRect:
    origin = rectangle["frame_origin_q"]
    tangent = rectangle["tangent_q"]
    normal = rectangle["normal_q"]
    tangent_bounds = rectangle["tangent_bounds"]
    normal_bounds = rectangle["normal_bounds"]
    return _CompiledRect(
        ox=float(origin[0]),
        oy=float(origin[1]),
        tx=float(tangent[0]),
        ty=float(tangent[1]),
        nx=float(normal[0]),
        ny=float(normal[1]),
        t_lo=float(tangent_bounds[0]),
        t_hi=float(tangent_bounds[1]),
        n_lo=float(normal_bounds[0]),
        n_hi=float(normal_bounds[1]),
        component_id=rectangle.get("component_id"),
        segment_index=int(rectangle.get("segment_index", 0)),
    )


def _prepare_branch_rect(
    geometry: EllipseGeometry,
    rect: _CompiledRect,
    *,
    gcos: float,
    gsin: float,
    reach_tol: float,
) -> _BranchRect:
    dx = geometry.cx - rect.ox
    dy = geometry.cy - rect.oy
    base_t = rect.tx * dx + rect.ty * dy
    cos_t = geometry.a * (rect.tx * gcos + rect.ty * gsin)
    sin_t = geometry.b * (-rect.tx * gsin + rect.ty * gcos)
    amp_t = math.hypot(cos_t, sin_t)
    base_n = rect.nx * dx + rect.ny * dy
    cos_n = geometry.a * (rect.nx * gcos + rect.ny * gsin)
    sin_n = geometry.b * (-rect.nx * gsin + rect.ny * gcos)
    amp_n = math.hypot(cos_n, sin_n)
    reachable = not (
        base_t + amp_t < rect.t_lo - reach_tol
        or base_t - amp_t > rect.t_hi + reach_tol
        or base_n + amp_n < rect.n_lo - reach_tol
        or base_n - amp_n > rect.n_hi + reach_tol
    )
    return _BranchRect(
        rect=rect,
        base_t=float(base_t),
        cos_t=float(cos_t),
        sin_t=float(sin_t),
        amp_t=float(amp_t),
        base_n=float(base_n),
        cos_n=float(cos_n),
        sin_n=float(sin_n),
        amp_n=float(amp_n),
        reachable=reachable,
    )




def _arc_intervals(side: str, record: Mapping[str, Any]) -> list[tuple[float, float]] | None:
    """Return side-intersected explicit manual intervals.

    An absent interval is represented by ``None`` so the caller can require a
    frozen q-space support record.  This distinction is essential: an absent
    manual interval must never become the whole side ellipse.
    """

    side_lower, side_upper = (0.0, math.pi) if side == "upper" else (math.pi, _TAU)
    raw_intervals = record.get("arc_t_intervals", record.get("manual_t_intervals"))
    if raw_intervals is None:
        has_min = "arc_t_min" in record
        has_max = "arc_t_max" in record
        if has_min != has_max:
            return None
        if not has_min:
            return None
        raw_intervals = [(record.get("arc_t_min"), record.get("arc_t_max"))]
    elif isinstance(raw_intervals, Mapping):
        raw_intervals = [raw_intervals]
    if isinstance(raw_intervals, (str, bytes)) or not isinstance(raw_intervals, Sequence):
        return None
    normalized: list[tuple[float, float]] = []
    for raw_interval in raw_intervals:
        if isinstance(raw_interval, Mapping):
            raw_min = raw_interval.get("min", raw_interval.get("low", raw_interval.get("lower")))
            raw_max = raw_interval.get("max", raw_interval.get("high", raw_interval.get("upper")))
        elif isinstance(raw_interval, Sequence) and not isinstance(raw_interval, (str, bytes)) and len(raw_interval) == 2:
            raw_min, raw_max = raw_interval
        else:
            return None
        raw_min = _as_finite(raw_min)
        raw_max = _as_finite(raw_max)
        if raw_min is None or raw_max is None or raw_max < raw_min:
            return None
        midpoint = 0.5 * (raw_min + raw_max)
        side_midpoint = 0.5 * (side_lower + side_upper)
        shift = int(round((side_midpoint - midpoint) / _TAU))
        candidates = []
        for offset in (shift - 1, shift, shift + 1):
            lo = raw_min + offset * _TAU
            hi = raw_max + offset * _TAU
            overlap_lo = max(side_lower, lo)
            overlap_hi = min(side_upper, hi)
            if overlap_hi >= overlap_lo:
                candidates.append((overlap_lo, overlap_hi))
        if candidates:
            normalized.append(max(candidates, key=lambda item: (item[1] - item[0], -item[0])))
    if not normalized:
        return None
    normalized.sort(key=lambda item: (item[0], item[1]))
    merged: list[list[float]] = []
    for lo, hi in normalized:
        if merged and lo <= merged[-1][1] + 1.0e-12:
            merged[-1][1] = max(merged[-1][1], hi)
        else:
            merged.append([lo, hi])
    return [(float(item[0]), float(item[1])) for item in merged]


def _support_records(record: Mapping[str, Any], support_registry: Mapping[Any, Any] | None = None) -> list[dict[str, Any]]:
    """Extract observed q-space rectangles from point-local JSON records."""

    candidates: Any = record.get("support_components", record.get("support_rectangles"))
    observed = record.get("observed_support", record.get("support"))
    if not candidates and isinstance(observed, Mapping):
        candidates = observed.get("components", observed.get("support_components"))
    if not candidates and support_registry is not None:
        arc_id = record.get("arc_id")
        source = support_registry.get(arc_id, support_registry.get(str(arc_id)))
        if source is None:
            nested_registry = support_registry.get("arc_support", support_registry.get("support_registry"))
            if isinstance(nested_registry, Mapping):
                source = nested_registry.get(arc_id, nested_registry.get(str(arc_id)))
        if isinstance(source, Mapping):
            candidates = source.get("support_components", source.get("components"))
            if not observed:
                observed = source
    if isinstance(observed, Mapping):
        status = observed.get("status", observed.get("support_status"))
        if status not in (None, "frozen"):
            return []
    if isinstance(candidates, Mapping):
        candidates = [candidates]
    if isinstance(candidates, (str, bytes)) or not isinstance(candidates, Sequence):
        return []
    rectangles: list[dict[str, Any]] = []
    for component_index, component in enumerate(candidates):
        if not isinstance(component, Mapping):
            continue
        nested = component.get("rectangles", component.get("segments"))
        if isinstance(nested, Mapping):
            nested = [nested]
        if isinstance(nested, Sequence) and not isinstance(nested, (str, bytes)):
            values = nested
        else:
            values = [component]
        for segment_index, raw in enumerate(values):
            if not isinstance(raw, Mapping):
                continue
            origin = raw.get("frame_origin_q", raw.get("origin_q"))
            tangent = raw.get("tangent_q")
            normal = raw.get("normal_q")
            t_bounds = raw.get("tangent_bounds")
            n_bounds = raw.get("normal_bounds")
            if origin is None or tangent is None or normal is None:
                continue
            if t_bounds is None:
                t_bounds = (raw.get("tangent_min"), raw.get("tangent_max"))
            if n_bounds is None:
                n_bounds = (raw.get("normal_min"), raw.get("normal_max"))
            if isinstance(t_bounds, Mapping):
                t_bounds = (t_bounds.get("min", t_bounds.get("low", t_bounds.get("lower"))),
                            t_bounds.get("max", t_bounds.get("high", t_bounds.get("upper"))))
            if isinstance(n_bounds, Mapping):
                n_bounds = (n_bounds.get("min", n_bounds.get("low", n_bounds.get("lower"))),
                            n_bounds.get("max", n_bounds.get("high", n_bounds.get("upper"))))
            try:
                origin = [float(origin[0]), float(origin[1])]
                tangent = np.asarray([float(tangent[0]), float(tangent[1])], dtype=float)
                normal = np.asarray([float(normal[0]), float(normal[1])], dtype=float)
                t_bounds = [float(t_bounds[0]), float(t_bounds[1])]
                n_bounds = [float(n_bounds[0]), float(n_bounds[1])]
            except (TypeError, ValueError, IndexError):
                continue
            if not all(np.isfinite(origin)) or not np.all(np.isfinite(tangent)) or not np.all(np.isfinite(normal)):
                continue
            if not all(np.isfinite(t_bounds)) or not all(np.isfinite(n_bounds)) or t_bounds[1] < t_bounds[0] or n_bounds[1] < n_bounds[0]:
                continue
            tangent_norm = float(np.linalg.norm(tangent))
            normal_norm = float(np.linalg.norm(normal))
            if tangent_norm <= 1.0e-14 or normal_norm <= 1.0e-14:
                continue
            tangent /= tangent_norm
            normal /= normal_norm
            rectangles.append(
                {
                    "component_id": raw.get("component_id", component.get("component_id", component_index)),
                    "segment_index": raw.get("segment_index", segment_index),
                    "frame_origin_q": origin,
                    "tangent_q": tangent.tolist(),
                    "normal_q": normal.tolist(),
                    "tangent_bounds": t_bounds,
                    "normal_bounds": n_bounds,
                    "point_ids": list(raw.get("point_ids", component.get("point_ids", [])))
                    if isinstance(raw.get("point_ids", component.get("point_ids", [])), Sequence)
                    and not isinstance(raw.get("point_ids", component.get("point_ids", [])), (str, bytes))
                    else [],
                    "endpoint_flags": deepcopy(raw.get("endpoint_flags", component.get("endpoint_flags", {}))),
                }
            )
    return rectangles


def _q_inside_rectangle(point: Sequence[float], rectangle: Mapping[str, Any]) -> bool:
    try:
        q = np.asarray([float(point[0]), float(point[1])], dtype=float)
        origin = np.asarray(rectangle["frame_origin_q"], dtype=float)
        tangent = np.asarray(rectangle["tangent_q"], dtype=float)
        normal = np.asarray(rectangle["normal_q"], dtype=float)
        values = (float(np.dot(tangent, q - origin)), float(np.dot(normal, q - origin)))
        scale = max(1.0, float(np.linalg.norm(q)), *(abs(value) for value in values))
        tolerance = 2.0e-10 * scale
        return (
            rectangle["tangent_bounds"][0] - tolerance <= values[0] <= rectangle["tangent_bounds"][1] + tolerance
            and rectangle["normal_bounds"][0] - tolerance <= values[1] <= rectangle["normal_bounds"][1] + tolerance
        )
    except (TypeError, ValueError, KeyError, IndexError):
        return False


def _q_rectangle_violation(point: Sequence[float], rectangles: Sequence[Mapping[str, Any]]) -> float | None:
    best: float | None = None
    try:
        qx, qy = float(point[0]), float(point[1])
        for rectangle in rectangles:
            origin = rectangle["frame_origin_q"]
            tangent = rectangle["tangent_q"]
            normal = rectangle["normal_q"]
            t_b = rectangle["tangent_bounds"]
            n_b = rectangle["normal_bounds"]
            dx = qx - float(origin[0])
            dy = qy - float(origin[1])
            vt = float(tangent[0]) * dx + float(tangent[1]) * dy
            vn = float(normal[0]) * dx + float(normal[1]) * dy
            delta_t = max(float(t_b[0]) - vt, 0.0, vt - float(t_b[1]))
            delta_n = max(float(n_b[0]) - vn, 0.0, vn - float(n_b[1]))
            dist = math.hypot(delta_t, delta_n)
            if math.isfinite(dist) and (best is None or dist < best):
                best = dist
    except (TypeError, ValueError, KeyError, IndexError):
        return None
    return float(best) if best is not None else None


def _compiled_q_rectangle_violation(
    qx: float,
    qy: float,
    rect_idxs: tuple[int, ...],
    compiled_rects: tuple[_CompiledRect, ...],
) -> float | None:
    best: float | None = None
    for ri in rect_idxs:
        r = compiled_rects[ri]
        dx = qx - r.ox
        dy = qy - r.oy
        vt = r.tx * dx + r.ty * dy
        vn = r.nx * dx + r.ny * dy
        delta_t = max(r.t_lo - vt, 0.0, vt - r.t_hi)
        delta_n = max(r.n_lo - vn, 0.0, vn - r.n_hi)
        dist = math.hypot(delta_t, delta_n)
        if math.isfinite(dist) and (best is None or dist < best):
            best = dist
    return float(best) if best is not None else None


def _parse_points(
    points: Sequence[Mapping[str, Any]],
    *,
    support_registry: Mapping[Any, Any] | None = None,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    list[dict[str, Any]],
    dict[int, dict[str, Any]],
    list[dict[str, Any]],
]:
    """Validate labels and require manual bounds or frozen observed support."""

    if isinstance(points, (str, bytes)) or not isinstance(points, Sequence):
        raise TypeError("points must be a sequence of point mappings")

    point_diagnostics: list[dict[str, Any]] = []
    parsed_rows: list[dict[str, Any]] = []
    arc_records: dict[int, dict[str, Any]] = {}
    for index, raw in enumerate(points):
        diagnostic: dict[str, Any] = {
            "index": int(index),
            "point_id": int(index),
            "used": False,
            "accepted": False,
            "excluded": True,
            "valid": False,
            "excluded_reason": None,
        }
        reason: str | None = None
        row: dict[str, Any] | None = None
        if not isinstance(raw, Mapping):
            reason = "malformed_point"
        else:
            diagnostic["point_id"] = raw.get("point_id", raw.get("id", index))
            qx = _as_finite(raw.get("qx"))
            qy = _as_finite(raw.get("qy"))
            if qx is not None:
                diagnostic["qx"] = qx
            if qy is not None:
                diagnostic["qy"] = qy
            branch = raw.get("branch_id")
            side = raw.get("side")
            arc_id = raw.get("arc_id")
            accepted = raw.get("accepted")
            sigma_raw = raw.get("localization_sigma_q")
            sigma = _as_finite(sigma_raw)
            if sigma is None:
                # Profile refinement may have a finite sampling scale while
                # the curve-fit localization estimate is unavailable.  Use
                # that measured q scale for optimizer weighting; support
                # construction records the same provenance independently.
                sigma = _as_finite(raw.get("sampling_sigma_q"))
                if sigma is None:
                    step = _as_finite(raw.get("q_normal_step", raw.get("normal_step_q")))
                    sigma = step / math.sqrt(12.0) if step is not None and step > 0 else None
                if sigma is None and "localization_sigma_q" not in raw:
                    sigma = 1.0
            if qx is None or qy is None:
                reason = "malformed_coordinates"
            elif not _is_bool(accepted):
                reason = "malformed_accepted"
            elif not bool(accepted):
                reason = "not_accepted"
            elif isinstance(branch, (bool, np.bool_)) or not isinstance(branch, Integral) or int(branch) not in (0, 1):
                reason = "malformed_branch_id"
            elif side not in ("upper", "lower"):
                reason = "unknown_side"
            elif isinstance(arc_id, (bool, np.bool_)) or not isinstance(arc_id, Integral):
                reason = "malformed_arc_id"
            elif int(arc_id) < 0:
                # Negative IDs are the tracer's unassigned sentinel. A
                # rejected observation may retain this ID for diagnostics,
                # but it cannot define a fitted arc.
                reason = "unassigned_arc_id"
            elif sigma is None or sigma <= 0.0:
                reason = "malformed_localization_sigma_q"
            else:
                manual_intervals = _arc_intervals(str(side), raw)
                manual_keys = {"arc_t_min", "arc_t_max", "arc_t_intervals", "manual_t_intervals"}
                manual_supplied = bool(manual_keys.intersection(raw))
                if manual_supplied and manual_intervals is None:
                    reason = "malformed_or_disjoint_arc_interval"
                else:
                    rectangles = _support_records(raw, support_registry)
                    support_point_id = raw.get("point_id", raw.get("id", index))
                    support_point_ids = {
                        str(point_id)
                        for rectangle in rectangles
                        for point_id in rectangle.get("point_ids", ())
                    }
                    support_status = raw.get("support_status")
                    if support_status is None and isinstance(raw.get("observed_support"), Mapping):
                        support_status = raw["observed_support"].get("status", raw["observed_support"].get("support_status"))
                    if support_status is None and rectangles:
                        support_status = "frozen"
                    source_q = (qx, qy)
                    if not manual_supplied and rectangles and support_point_ids and str(support_point_id) not in support_point_ids:
                        reason = "observed_support_point_identity_mismatch"
                    elif rectangles and not any(_q_inside_rectangle(source_q, rectangle) for rectangle in rectangles):
                        reason = "observed_support_point_outside_corridor"
                        diagnostic["support_violation_q"] = _q_rectangle_violation(source_q, rectangles)
                    elif not manual_supplied and not rectangles:
                        reason = "observed_support_unavailable"
                    elif support_status not in (None, "frozen") and not manual_supplied:
                        reason = f"observed_support_{support_status}"
                    else:
                        row = {
                            "qx": float(qx),
                            "qy": float(qy),
                            "branch": int(branch),
                            "side": str(side),
                            "arc_id": int(arc_id),
                            "sigma": float(sigma),
                            "manual_intervals": manual_intervals,
                            "manual_supplied": manual_supplied,
                            "rectangles": rectangles,
                            "support_status": support_status or ("manual_only" if manual_supplied else "frozen"),
                            "support_component_count": int(raw.get("support_component_count", len({str(rectangle.get("component_id")) for rectangle in rectangles}))),
                            "support_gap_count": int(raw.get("support_gap_count", (raw.get("observed_support", {}) or {}).get("gap_count", 0) if isinstance(raw.get("observed_support"), Mapping) else 0)),
                            "original_index": index,
                        }
        if row is None:
            diagnostic["excluded_reason"] = reason or "malformed_point"
            diagnostic["reason"] = diagnostic["excluded_reason"]
            if isinstance(raw, Mapping):
                if _is_bool(raw.get("accepted")):
                    diagnostic["accepted"] = bool(raw["accepted"])
                if isinstance(raw.get("branch_id"), Integral) and not isinstance(raw.get("branch_id"), (bool, np.bool_)):
                    diagnostic["branch_id"] = int(raw["branch_id"])
                if raw.get("side") in ("upper", "lower", "unknown"):
                    diagnostic["side"] = raw.get("side")
                if isinstance(raw.get("arc_id"), Integral) and not isinstance(raw.get("arc_id"), (bool, np.bool_)):
                    diagnostic["arc_id"] = int(raw["arc_id"])
                support_status = raw.get("support_status")
                observed_support = raw.get("observed_support")
                if support_status is None and isinstance(observed_support, Mapping):
                    support_status = observed_support.get(
                        "status", observed_support.get("support_status")
                    )
                has_manual_bounds = bool(
                    {"arc_t_min", "arc_t_max", "arc_t_intervals", "manual_t_intervals"}
                    .intersection(raw)
                )
                if support_status is None:
                    support_status = "manual_only" if has_manual_bounds else "unavailable"
                diagnostic["support_status"] = str(support_status)
                component_count = _as_finite(raw.get("support_component_count"))
                gap_count = _as_finite(raw.get("support_gap_count"))
                diagnostic["support_component_count"] = (
                    max(0, int(component_count)) if component_count is not None else 0
                )
                diagnostic["support_gap_count"] = max(0, int(gap_count)) if gap_count is not None else 0
            point_diagnostics.append(diagnostic)
            continue
        diagnostic.update(
            {
                "accepted": True,
                "used": True,
                "excluded": False,
                "valid": True,
                "qx": row["qx"],
                "qy": row["qy"],
                "branch_id": row["branch"],
                "side": row["side"],
                "arc_id": row["arc_id"],
                "localization_sigma_q": row["sigma"],
                "support_status": row["support_status"],
                "support_component_count": row["support_component_count"],
                "support_gap_count": row["support_gap_count"],
                "support_padding_q": _as_finite(raw.get("support_padding_q")) if isinstance(raw, Mapping) else None,
            }
        )
        if isinstance(raw, Mapping):
            center = raw.get("center_q")
            cx = _as_finite(raw.get("center_qx"))
            cy = _as_finite(raw.get("center_qy"))
            if isinstance(center, Sequence) and not isinstance(center, (str, bytes)) and len(center) == 2:
                cx = _as_finite(center[0])
                cy = _as_finite(center[1])
            if cx is not None and cy is not None:
                diagnostic["center_qx"] = cx
                diagnostic["center_qy"] = cy
        if row["manual_intervals"]:
            diagnostic["t_intervals"] = [tuple(map(float, interval)) for interval in row["manual_intervals"]]
            diagnostic["t_interval"] = diagnostic["t_intervals"][0] if len(diagnostic["t_intervals"]) == 1 else None
        else:
            diagnostic["t_intervals"] = None
            diagnostic["t_interval"] = None
        point_diagnostics.append(diagnostic)
        parsed_rows.append(row)
        arc = arc_records.setdefault(
            row["arc_id"],
            {
                "arc_id": row["arc_id"],
                "branch_id": row["branch"],
                "side": row["side"],
                "n_points": 0,
                "n_used": 0,
                "n_excluded": 0,
                "metadata_consistent": True,
                "support_status": row["support_status"],
                "support_components": deepcopy(row["rectangles"]),
                "support_component_count": row["support_component_count"],
                "support_gap_count": row["support_gap_count"],
                "support_gaps": [],
            },
        )
        if arc["branch_id"] != row["branch"] or arc["side"] != row["side"]:
            arc["metadata_consistent"] = False
            arc["support_status"] = "ineligible_mixed_labels"
        arc["n_points"] += 1
        arc["n_used"] += 1

    # A source arc is one fixed branch/side identity.  Do not let a mixed
    # component contaminate a labelled fit by dropping individual labels.
    # Include accepted rows that were rejected for missing support: their
    # topology is still evidence and must be able to invalidate the arc.
    for diagnostic in point_diagnostics:
        if not diagnostic.get("accepted"):
            continue
        arc_id = diagnostic.get("arc_id")
        branch = diagnostic.get("branch_id")
        side = diagnostic.get("side")
        if not isinstance(arc_id, Integral) or isinstance(arc_id, (bool, np.bool_)):
            continue
        if int(arc_id) < 0:
            continue
        arc = arc_records.setdefault(
            int(arc_id),
            {
                "arc_id": int(arc_id),
                "branch_id": branch,
                "side": side,
                "n_points": 0,
                "n_used": 0,
                "n_excluded": 0,
                "metadata_consistent": True,
                "support_status": diagnostic.get("support_status", "unavailable"),
                "support_component_count": int(diagnostic.get("support_component_count", 0) or 0),
                "support_gap_count": int(diagnostic.get("support_gap_count", 0) or 0),
            },
        )
        if arc.get("branch_id") != branch or arc.get("side") != side:
            arc["metadata_consistent"] = False
            arc["support_status"] = "ineligible_mixed_labels"
    mixed_arc_ids = {
        int(arc_id)
        for arc_id, arc in arc_records.items()
        if not bool(arc.get("metadata_consistent", True))
    }
    if mixed_arc_ids:
        kept_rows: list[dict[str, Any]] = []
        for row in parsed_rows:
            if int(row["arc_id"]) not in mixed_arc_ids:
                kept_rows.append(row)
                continue
            diagnostic = point_diagnostics[int(row["original_index"])]
            diagnostic.update(
                {
                    "used": False,
                    "excluded": True,
                    "valid": False,
                    "excluded_reason": "mixed_arc_metadata",
                    "reason": "mixed_arc_metadata",
                }
            )
        parsed_rows = kept_rows
    for diagnostic in point_diagnostics:
        arc_id = diagnostic.get("arc_id")
        if isinstance(arc_id, Integral) and not isinstance(arc_id, (bool, np.bool_)) and int(arc_id) in mixed_arc_ids and diagnostic.get("accepted"):
            diagnostic.update(
                {
                    "used": False,
                    "excluded": True,
                    "valid": False,
                    "excluded_reason": "mixed_arc_metadata",
                    "reason": "mixed_arc_metadata",
                }
            )
        if (
            diagnostic.get("excluded")
            and isinstance(arc_id, Integral)
            and not isinstance(arc_id, (bool, np.bool_))
            and int(arc_id) >= 0
        ):
            arc = arc_records.setdefault(
                int(arc_id),
                {
                    "arc_id": int(arc_id),
                    "branch_id": diagnostic.get("branch_id"),
                    "side": diagnostic.get("side"),
                    "n_points": 0,
                    "n_used": 0,
                    "n_excluded": 0,
                    "metadata_consistent": True,
                },
            )
            arc["n_points"] += 1
            arc["n_excluded"] += 1
    for arc_id, arc in arc_records.items():
        members = [item for item in point_diagnostics if item.get("arc_id") == arc_id]
        arc["n_points"] = len(members)
        arc["n_used"] = sum(bool(item.get("used")) for item in members)
        arc["n_excluded"] = sum(bool(item.get("excluded")) for item in members)
    for row_index, row in enumerate(parsed_rows):
        diagnostic = point_diagnostics[int(row["original_index"])]
        diagnostic["valid_row"] = row_index
        diagnostic["used"] = True
        diagnostic["excluded"] = False
        diagnostic["valid"] = True

    xy = np.asarray([(row["qx"], row["qy"]) for row in parsed_rows], dtype=float) if parsed_rows else np.empty((0, 2), dtype=float)
    return (
        xy,
        np.asarray([row["branch"] for row in parsed_rows], dtype=int),
        np.asarray([row["side"] for row in parsed_rows], dtype=object),
        np.asarray([row["arc_id"] for row in parsed_rows], dtype=int),
        np.asarray([row["sigma"] for row in parsed_rows], dtype=float),
        point_diagnostics,
        arc_records,
        parsed_rows,
    )


def _local_coordinates(points: np.ndarray, geometry: EllipseGeometry) -> tuple[np.ndarray, np.ndarray]:
    dx = points[:, 0] - geometry.cx
    dy = points[:, 1] - geometry.cy
    cosine = math.cos(geometry.theta)
    sine = math.sin(geometry.theta)
    return cosine * dx + sine * dy, -sine * dx + cosine * dy


def _project_ellipse_arc(
    u: np.ndarray,
    v: np.ndarray,
    a: float,
    b: float,
    t_min: np.ndarray,
    t_max: np.ndarray,
    *,
    include_global_oracle: bool = False,
) -> dict[str, np.ndarray]:
    """Vectorized closest-point projection onto independent bounded arcs.

    Coarse candidates and both interval endpoints are evaluated in one array
    operation.  A clipped Newton refinement then improves the selected basin;
    no per-point scalar minimizer is used.  The optional global vectorized
    ellipse distance is recorded only for final diagnostics as an independent
    oracle for very flat curves, keeping repeated objective evaluations fast.
    """

    u, v, t_min, t_max = np.broadcast_arrays(
        np.asarray(u, dtype=float),
        np.asarray(v, dtype=float),
        np.asarray(t_min, dtype=float),
        np.asarray(t_max, dtype=float),
    )
    original_shape = u.shape
    u = u.ravel()
    v = v.ravel()
    t_min = t_min.ravel()
    t_max = t_max.ravel()
    width = np.maximum(0.0, t_max - t_min)
    ratio = float(b / a)
    fraction = _FLAT_PROJECTION_FRACTION if ratio < 0.08 else _PROJECTION_FRACTION
    grid = t_min[:, None] + width[:, None] * fraction
    cosine = np.cos(grid)
    sine = np.sin(grid)
    squared = (a * cosine - u[:, None]) ** 2 + (b * sine - v[:, None]) ** 2
    selected = np.argmin(squared, axis=1)
    rows = np.arange(u.size)
    t = grid[rows, selected].copy()

    # Include endpoints explicitly even after refinement.  This is essential
    # when the unconstrained closest point lies outside a short observed arc.
    endpoint_left = (a * np.cos(t_min) - u) ** 2 + (b * np.sin(t_min) - v) ** 2
    endpoint_right = (a * np.cos(t_max) - u) ** 2 + (b * np.sin(t_max) - v) ** 2

    active = np.ones(t.shape, dtype=bool)
    for _ in range(16):
        sine_t = np.sin(t)
        cosine_t = np.cos(t)
        derivative = (b * b - a * a) * sine_t * cosine_t + a * u * sine_t - b * v * cosine_t
        second = (b * b - a * a) * (cosine_t * cosine_t - sine_t * sine_t) + a * u * cosine_t + b * v * sine_t
        step = np.divide(derivative, second, out=np.zeros_like(derivative), where=np.abs(second) > 1.0e-14)
        candidate = np.clip(t - step, t_min, t_max)
        current = (a * cosine_t - u) ** 2 + (b * sine_t - v) ** 2
        candidate_squared = (a * np.cos(candidate) - u) ** 2 + (b * np.sin(candidate) - v) ** 2
        improve = np.isfinite(candidate_squared) & (candidate_squared <= current)
        new_t = np.where(improve, candidate, t)
        converged = active & (np.abs(new_t - t) <= 1.0e-13)
        t = np.where(active, new_t, t)
        active &= ~converged
        if not np.any(active):
            break

    squared_refined = (a * np.cos(t) - u) ** 2 + (b * np.sin(t) - v) ** 2
    choose_left = endpoint_left < squared_refined
    t = np.where(choose_left, t_min, t)
    squared_refined = np.where(choose_left, endpoint_left, squared_refined)
    choose_right = endpoint_right < squared_refined
    t = np.where(choose_right, t_max, t)
    squared_refined = np.where(choose_right, endpoint_right, squared_refined)
    distance = np.sqrt(np.maximum(0.0, squared_refined))
    if include_global_oracle:
        global_distance = _closest_ellipse_distances(u, v, a, b).ravel()
    else:
        global_distance = np.full(distance.shape, np.nan, dtype=float)
    at_endpoint = np.minimum(np.abs(t - t_min), np.abs(t - t_max)) <= 2.0e-9
    endpoint_clipped = np.zeros(distance.shape, dtype=bool)
    if include_global_oracle:
        endpoint_clipped = at_endpoint & (
            distance > global_distance + 1.0e-9 * np.maximum(1.0, np.maximum(distance, global_distance))
        )
    return {
        "t": t.reshape(original_shape),
        "distance": distance.reshape(original_shape),
        "global_distance": global_distance.reshape(original_shape),
        "at_endpoint": at_endpoint.reshape(original_shape),
        "endpoint_clipped": endpoint_clipped.reshape(original_shape),
    }


def _side_domain(side: str) -> tuple[float, float]:
    return (0.0, math.pi) if side == "upper" else (math.pi, _TAU)


def _projection_domain(
    side: str,
    manual_intervals: Sequence[tuple[float, float]] | None,
) -> list[tuple[float, float]]:
    if manual_intervals is None:
        return [_side_domain(side)]
    return list(manual_intervals) if manual_intervals else []


def _ellipse_linear_coefficients(
    geometry: EllipseGeometry,
    tangent: Sequence[float] | np.ndarray,
    origin: Sequence[float] | np.ndarray,
) -> tuple[float, float, float]:
    """Return ``base, A, B`` for ``w·(P(t)-origin)=base+A cos(t)+B sin(t)``."""

    cosine, sine = math.cos(geometry.theta), math.sin(geometry.theta)
    tx, ty = float(tangent[0]), float(tangent[1])
    base = tx * (geometry.cx - float(origin[0])) + ty * (geometry.cy - float(origin[1]))
    coefficient_cos = geometry.a * (tx * cosine + ty * sine)
    coefficient_sin = geometry.b * (-tx * sine + ty * cosine)
    return float(base), float(coefficient_cos), float(coefficient_sin)


def _sinusoid_roots(a_coefficient: float, b_coefficient: float, target: float, lo: float, hi: float) -> list[float]:
    """Solve ``A*cos(t)+B*sin(t)=target`` on a bounded interval."""

    rho = math.hypot(a_coefficient, b_coefficient)
    scale = max(1.0, abs(target), rho)
    tolerance = 2.0e-12 * scale
    if rho <= 1.0e-15:
        return []
    ratio = target / rho
    if ratio > 1.0 + tolerance or ratio < -1.0 - tolerance:
        return []
    if ratio < -1.0:
        ratio = -1.0
    elif ratio > 1.0:
        ratio = 1.0
    phase = math.atan2(b_coefficient, a_coefficient)
    offset = math.acos(ratio)
    roots: list[float] = []
    # The side domain is at most one full turn, but using a small explicit
    # integer range also handles manually unwrapped intervals safely.
    k_min = int(math.floor((lo - phase - offset) / _TAU)) - 1
    k_max = int(math.ceil((hi - phase + offset) / _TAU)) + 1
    lo_tol = lo - 2.0e-12
    hi_tol = hi + 2.0e-12
    for k in range(k_min, k_max + 1):
        base_angle = k * _TAU
        for root in (phase + offset + base_angle, phase - offset + base_angle):
            if lo_tol <= root <= hi_tol:
                roots.append(lo if root < lo else (hi if root > hi else float(root)))
    roots.sort()
    unique: list[float] = []
    for root in roots:
        if not unique or abs(root - unique[-1]) > 2.0e-11:
            unique.append(root)
    return unique


def _rectangle_value(
    geometry: EllipseGeometry,
    t: float,
    vector: Sequence[float] | np.ndarray,
    origin: Sequence[float] | np.ndarray,
) -> float:
    base, coefficient_cos, coefficient_sin = _ellipse_linear_coefficients(geometry, vector, origin)
    angle = float(t)
    return float(base + coefficient_cos * math.cos(angle) + coefficient_sin * math.sin(angle))


def _branch_rect_contains(br: _BranchRect, t: float, a_abs: float, b_abs: float) -> bool:
    angle = float(t)
    ct = math.cos(angle)
    st = math.sin(angle)
    v0 = br.base_t + br.cos_t * ct + br.sin_t * st
    v1 = br.base_n + br.cos_n * ct + br.sin_n * st
    av0 = -v0 if v0 < 0.0 else v0
    av1 = -v1 if v1 < 0.0 else v1
    scale = 1.0
    if a_abs > scale:
        scale = a_abs
    if b_abs > scale:
        scale = b_abs
    if av0 > scale:
        scale = av0
    if av1 > scale:
        scale = av1
    tolerance = 2.0e-10 * scale
    r = br.rect
    return (
        r.t_lo - tolerance <= v0 <= r.t_hi + tolerance
        and r.n_lo - tolerance <= v1 <= r.n_hi + tolerance
    )


def _branch_rect_at_boundary(br: _BranchRect, t: float, tolerance: float) -> bool:
    angle = float(t)
    ct = math.cos(angle)
    st = math.sin(angle)
    v0 = br.base_t + br.cos_t * ct + br.sin_t * st
    r = br.rect
    if abs(v0 - r.t_lo) <= tolerance or abs(v0 - r.t_hi) <= tolerance:
        return True
    v1 = br.base_n + br.cos_n * ct + br.sin_n * st
    return abs(v1 - r.n_lo) <= tolerance or abs(v1 - r.n_hi) <= tolerance


def _branch_rect_intervals(
    geometry: EllipseGeometry,
    br: _BranchRect,
    domain_intervals: Sequence[tuple[float, float]],
) -> list[dict[str, Any]]:
    if not br.reachable:
        return []
    r = br.rect
    a_abs = abs(geometry.a)
    b_abs = abs(geometry.b)
    axes_info = (
        (0, br.base_t, br.cos_t, br.sin_t, r.t_lo, r.t_hi),
        (1, br.base_n, br.cos_n, br.sin_n, r.n_lo, r.n_hi),
    )
    intervals: list[dict[str, Any]] = []
    for domain_lo, domain_hi in domain_intervals:
        if domain_hi < domain_lo:
            continue
        f_lo = float(domain_lo)
        f_hi = float(domain_hi)
        boundaries = [f_lo, f_hi]
        boundary_tags: dict[float, set[str]] = {
            f_lo: {"manual"},
            f_hi: {"manual"},
        }
        for axis_index, base, coef_cos, coef_sin, b_lo, b_hi in axes_info:
            for bound_index, bound in ((0, b_lo), (1, b_hi)):
                for root in _sinusoid_roots(coef_cos, coef_sin, bound - base, domain_lo, domain_hi):
                    boundaries.append(root)
                    boundary_tags.setdefault(root, set()).add(f"support_{axis_index}_{bound_index}")
        boundaries.sort()
        unique: list[float] = []
        for value in boundaries:
            if not unique or abs(value - unique[-1]) > 2.0e-11:
                unique.append(value)
            else:
                boundary_tags[unique[-1]].update(boundary_tags.get(value, set()))
        for left, right in zip(unique[:-1], unique[1:]):
            midpoint = 0.5 * (left + right)
            if _branch_rect_contains(br, midpoint, a_abs, b_abs):
                tags_left = boundary_tags.get(left, set())
                tags_right = boundary_tags.get(right, set())
                intervals.append(
                    {
                        "lo": float(left),
                        "hi": float(right),
                        "component_id": r.component_id,
                        "support_interval_index": r.segment_index,
                        "lo_support": any(tag.startswith("support_") for tag in tags_left),
                        "hi_support": any(tag.startswith("support_") for tag in tags_right),
                        "lo_manual": "manual" in tags_left,
                        "hi_manual": "manual" in tags_right,
                    }
                )
        for value in unique:
            if _branch_rect_contains(br, value, a_abs, b_abs):
                tags = boundary_tags.get(value, set())
                intervals.append(
                    {
                        "lo": float(value),
                        "hi": float(value),
                        "component_id": r.component_id,
                        "support_interval_index": r.segment_index,
                        "lo_support": any(tag.startswith("support_") for tag in tags),
                        "hi_support": any(tag.startswith("support_") for tag in tags),
                        "lo_manual": "manual" in tags,
                        "hi_manual": "manual" in tags,
                    }
                )
    intervals.sort(key=lambda item: (item["lo"], item["hi"]))
    merged: list[dict[str, Any]] = []
    for item in intervals:
        if merged and item["lo"] <= merged[-1]["hi"] + 2.0e-11:
            merged[-1]["hi"] = max(merged[-1]["hi"], item["hi"])
            merged[-1]["hi_support"] = bool(merged[-1]["hi_support"] or item["hi_support"])
            merged[-1]["hi_manual"] = bool(merged[-1]["hi_manual"] or item["hi_manual"])
        else:
            merged.append(dict(item))
    return merged


def _rectangle_reachable(
    geometry: EllipseGeometry,
    rectangle: Mapping[str, Any],
    *,
    tolerance: float = 0.0,
) -> bool:
    """Return whether the ellipse can enter the rectangle's tangent/normal slab."""

    compiled = _compile_rectangle(rectangle)
    br = _prepare_branch_rect(
        geometry,
        compiled,
        gcos=math.cos(geometry.theta),
        gsin=math.sin(geometry.theta),
        reach_tol=tolerance,
    )
    return br.reachable


def _rectangle_contains(
    geometry: EllipseGeometry,
    t: float,
    rectangle: Mapping[str, Any],
) -> bool:
    compiled = _compile_rectangle(rectangle)
    br = _prepare_branch_rect(
        geometry,
        compiled,
        gcos=math.cos(geometry.theta),
        gsin=math.sin(geometry.theta),
        reach_tol=0.0,
    )
    return _branch_rect_contains(br, t, abs(geometry.a), abs(geometry.b))


def _rectangle_at_boundary(
    geometry: EllipseGeometry,
    t: float,
    rectangle: Mapping[str, Any],
) -> bool:
    compiled = _compile_rectangle(rectangle)
    br = _prepare_branch_rect(
        geometry,
        compiled,
        gcos=math.cos(geometry.theta),
        gsin=math.sin(geometry.theta),
        reach_tol=0.0,
    )
    scale = max(1.0, abs(geometry.a), abs(geometry.b))
    return _branch_rect_at_boundary(br, t, 2.0e-9 * scale)


def _rectangle_intervals(
    geometry: EllipseGeometry,
    rectangle: Mapping[str, Any],
    domain_intervals: Sequence[tuple[float, float]],
) -> list[dict[str, Any]]:
    """Intersect one observed rectangle and manual/domain intervals analytically."""

    scale = max(1.0, abs(geometry.a), abs(geometry.b))
    compiled = _compile_rectangle(rectangle)
    br = _prepare_branch_rect(
        geometry,
        compiled,
        gcos=math.cos(geometry.theta),
        gsin=math.sin(geometry.theta),
        reach_tol=2.0e-10 * scale,
    )
    # Merge only overlapping intervals from this same rectangle.  The caller
    # never merges intervals from distinct support components, so a measured
    # q-space gap cannot be bridged accidentally.
    return _branch_rect_intervals(geometry, br, domain_intervals)


def _support_violation_q(
    point: np.ndarray,
    geometry: EllipseGeometry,
    rectangles: Sequence[Mapping[str, Any]],
    domain_intervals: Sequence[tuple[float, float]],
) -> float:
    """Finite deterministic penalty when no curve/support intersection exists."""

    candidates: list[np.ndarray] = []
    # Rectangle-boundary sinusoid roots are the primary penalty candidates.
    for rectangle in rectangles:
        origin = np.asarray(rectangle["frame_origin_q"], dtype=float)
        for _axis_name, axis, bounds in (
            ("tangent", np.asarray(rectangle["tangent_q"], dtype=float), rectangle["tangent_bounds"]),
            ("normal", np.asarray(rectangle["normal_q"], dtype=float), rectangle["normal_bounds"]),
        ):
            base, coefficient_cos, coefficient_sin = _ellipse_linear_coefficients(geometry, axis, origin)
            for bound in bounds:
                for domain_lo, domain_hi in domain_intervals:
                    for root in _sinusoid_roots(coefficient_cos, coefficient_sin, float(bound) - base, domain_lo, domain_hi):
                        candidates.append(np.asarray(geometry.point(root), dtype=float).reshape(2))
    # Domain endpoints and a fixed fallback grid keep the penalty finite when
    # an ellipse misses every rectangle boundary entirely.
    for domain_lo, domain_hi in domain_intervals:
        candidates.extend(
            [
                np.asarray(geometry.point(domain_lo), dtype=float).reshape(2),
                np.asarray(geometry.point(domain_hi), dtype=float).reshape(2),
            ]
        )
        if domain_hi > domain_lo:
            candidates.extend(np.asarray(geometry.point(np.linspace(domain_lo, domain_hi, 33)), dtype=float).reshape(-1, 2))
    if not candidates:
        return float(max(geometry.a, geometry.b, 1.0))
    samples = np.asarray(candidates, dtype=float).reshape(-1, 2)
    origin = np.asarray(point, dtype=float).reshape(2)
    distances = np.linalg.norm(samples - origin, axis=1)
    finite = distances[np.isfinite(distances)]
    return float(max(np.min(finite) if finite.size else max(geometry.a, geometry.b, 1.0), 1.0e-12))


def _project_point_to_support(
    point: np.ndarray,
    geometry: EllipseGeometry,
    side: str,
    manual_intervals: Sequence[tuple[float, float]] | None,
    rectangles: Sequence[Mapping[str, Any]],
    *,
    include_global_oracle: bool = False,
    precomputed_unconstrained: Sequence[Mapping[str, Any]] | None = None,
    _branch_state: dict[str, Any] | None = None,
) -> dict[str, Any]:
    domain = _projection_domain(side, manual_intervals)
    candidates: list[dict[str, Any]] = []
    local_candidates: list[tuple[float, float, dict[str, Any]]] = []
    unconstrained: list[dict[str, Any]] = list(precomputed_unconstrained or ())
    local_u, local_v = None, None
    if domain and precomputed_unconstrained is None:
        local_u, local_v = _local_coordinates(np.asarray([point], dtype=float), geometry)
    from_rectangle_intervals = False
    if rectangles:
        if precomputed_unconstrained is None:
            u, v = local_u, local_v
            for domain_index, (domain_lo, domain_hi) in enumerate(domain):
                raw_projection = _project_ellipse_arc(
                    u,
                    v,
                    geometry.a,
                    geometry.b,
                    np.asarray([domain_lo]),
                    np.asarray([domain_hi]),
                    include_global_oracle=include_global_oracle,
                )
                unconstrained.append(
                    {
                        "t": float(raw_projection["t"][0]),
                        "distance": float(raw_projection["distance"][0]),
                        "global_distance": float(raw_projection["global_distance"][0]),
                        "at_endpoint": bool(raw_projection["at_endpoint"][0]),
                        "endpoint_clipped": bool(raw_projection["endpoint_clipped"][0]),
                        "domain_index": domain_index,
                    }
                )
        a_abs = abs(geometry.a)
        b_abs = abs(geometry.b)
        scale = max(1.0, a_abs, b_abs)
        bound_tol = 2.0e-9 * scale
        if _branch_state is not None:
            gcos = _branch_state["gcos"]
            gsin = _branch_state["gsin"]
            reach_tol = _branch_state["reach_tol"]
            branch_rect_cache: dict[int, _BranchRect] = _branch_state["branch_rects"]
            rects_obj_cache: dict[int, tuple[Any, tuple[int, ...], tuple[_BranchRect, ...]]] = _branch_state["rects_obj"]
            reachable_cache: dict[tuple[int, ...], tuple[_BranchRect, ...]] = _branch_state["reachable"]
            intervals_cache: dict[tuple[tuple[int, ...], tuple[tuple[float, float], ...]], list[tuple[float, float, dict[str, Any]]]] = _branch_state["intervals"]

            rects_obj_id = id(rectangles)
            cached_obj = rects_obj_cache.get(rects_obj_id)
            if cached_obj is not None and cached_obj[0] is rectangles:
                rect_ids, reachable_br = cached_obj[1], cached_obj[2]
            else:
                rect_ids = tuple(id(r) for r in rectangles)
                reachable_br_cached = reachable_cache.get(rect_ids)
                if reachable_br_cached is None:
                    br_list: list[_BranchRect] = []
                    for rectangle in rectangles:
                        rid = id(rectangle)
                        br = branch_rect_cache.get(rid)
                        if br is None:
                            br = _prepare_branch_rect(
                                geometry,
                                _compile_rectangle(rectangle),
                                gcos=gcos,
                                gsin=gsin,
                                reach_tol=reach_tol,
                            )
                            branch_rect_cache[rid] = br
                        if br.reachable:
                            br_list.append(br)
                    reachable_br = tuple(br_list)
                    reachable_cache[rect_ids] = reachable_br
                else:
                    reachable_br = reachable_br_cached
                rects_obj_cache[rects_obj_id] = (rectangles, rect_ids, reachable_br)
        else:
            gcos = math.cos(geometry.theta)
            gsin = math.sin(geometry.theta)
            reach_tol = 2.0e-10 * scale
            rect_ids = ()
            reachable_br = tuple(
                br
                for rectangle in rectangles
                if (
                    br := _prepare_branch_rect(
                        geometry,
                        _compile_rectangle(rectangle),
                        gcos=gcos,
                        gsin=gsin,
                        reach_tol=reach_tol,
                    )
                ).reachable
            )
            intervals_cache = {}

        ordered_unconstrained = (
            unconstrained
            if len(unconstrained) <= 1
            else sorted(unconstrained, key=lambda item: (item["distance"], item["t"]))
        )
        for candidate in ordered_unconstrained:
            cand_t = candidate["t"]
            for br in reachable_br:
                if _branch_rect_contains(br, cand_t, a_abs, b_abs):
                    return {
                        "projection_valid": True,
                        "t": cand_t,
                        "distance": candidate["distance"],
                        "global_distance": candidate["global_distance"],
                        "at_endpoint": candidate["at_endpoint"],
                        "endpoint_clipped": candidate["endpoint_clipped"],
                        "support_component_id": br.rect.component_id,
                        "support_interval_index": br.rect.segment_index,
                        "support_endpoint_clipped": _branch_rect_at_boundary(br, cand_t, bound_tol),
                        "manual_bound_clipped": candidate["at_endpoint"],
                        "support_infeasible": False,
                        "support_violation_q": 0.0,
                        "objective_distance": candidate["distance"],
                    }
        if reachable_br:
            if _branch_state is not None:
                domain_key = tuple(domain)
                iv_key = (rect_ids, domain_key)
                cached_ivs = intervals_cache.get(iv_key)
                if cached_ivs is None:
                    cached_ivs = [
                        (interval["lo"], interval["hi"], interval)
                        for br in reachable_br
                        for interval in _branch_rect_intervals(geometry, br, domain)
                    ]
                    intervals_cache[iv_key] = cached_ivs
                local_candidates.extend(cached_ivs)
            else:
                for br in reachable_br:
                    for interval in _branch_rect_intervals(geometry, br, domain):
                        local_candidates.append((interval["lo"], interval["hi"], interval))
        from_rectangle_intervals = bool(local_candidates)
    elif manual_intervals is not None:
        for index, (lo, hi) in enumerate(domain):
            local_candidates.append(
                (
                    float(lo),
                    float(hi),
                    {
                        "component_id": None,
                        "support_interval_index": index,
                        "lo_support": False,
                        "hi_support": False,
                        "lo_manual": True,
                        "hi_manual": True,
                    },
                )
            )
    if local_candidates:
        if precomputed_unconstrained is None or from_rectangle_intervals:
            if local_u is None or local_v is None:
                local_u, local_v = _local_coordinates(np.asarray([point], dtype=float), geometry)
            t_mins = np.asarray([lo for lo, _, _ in local_candidates], dtype=float)
            t_maxs = np.asarray([hi for _, hi, _ in local_candidates], dtype=float)
            projection = _project_ellipse_arc(
                np.full(t_mins.shape, float(local_u[0]), dtype=float),
                np.full(t_mins.shape, float(local_v[0]), dtype=float),
                geometry.a,
                geometry.b,
                t_mins,
                t_maxs,
                include_global_oracle=include_global_oracle,
            )
            for idx, (_lo, _hi, metadata) in enumerate(local_candidates):
                candidates.append(
                    {
                        "t": float(projection["t"][idx]),
                        "distance": float(projection["distance"][idx]),
                        "global_distance": float(projection["global_distance"][idx]),
                        "at_endpoint": bool(projection["at_endpoint"][idx]),
                        "endpoint_clipped": bool(projection["endpoint_clipped"][idx]),
                        "metadata": metadata,
                    }
                )
        else:
            metadata_by_index = {
                index: metadata for index, (_, _, metadata) in enumerate(local_candidates)
            }
            for projection in unconstrained:
                metadata = metadata_by_index[int(projection["domain_index"])]
                candidates.append(
                    {
                        "t": projection["t"],
                        "distance": projection["distance"],
                        "global_distance": projection["global_distance"],
                        "at_endpoint": projection["at_endpoint"],
                        "endpoint_clipped": projection["endpoint_clipped"],
                        "metadata": metadata,
                    }
                )
    if not candidates:
        if unconstrained:
            # Rectangle intersection is genuinely empty while the side/manual
            # domain still has a closest ellipse point.  Ensure the finite
            # penalty never drops below either the domain-arc distance or the
            # closest ellipse point's true distance to the support rectangles.
            best = min(unconstrained, key=lambda item: (item["distance"], item["t"]))
            rect_violation = (
                _q_rectangle_violation(geometry.point(best["t"]), rectangles)
                if rectangles
                else None
            )
            penalty = float(
                max(
                    best["distance"],
                    rect_violation if rect_violation is not None else 0.0,
                    1.0e-12,
                )
            )
        else:
            penalty = _support_violation_q(point, geometry, rectangles, domain)
        return {
            "projection_valid": False,
            "t": float("nan"),
            "distance": float("nan"),
            "global_distance": float("nan"),
            "at_endpoint": False,
            "endpoint_clipped": False,
            "support_component_id": None,
            "support_interval_index": -1,
            "support_endpoint_clipped": False,
            "manual_bound_clipped": False,
            "support_infeasible": True,
            "support_violation_q": float(penalty),
            "objective_distance": float(penalty),
        }
    selected = min(candidates, key=lambda item: (item["distance"], item["t"], str(item["metadata"].get("component_id"))))
    metadata = selected["metadata"]
    support_endpoint = bool(selected["at_endpoint"] and (metadata.get("lo_support") or metadata.get("hi_support")))
    manual_endpoint = bool(selected["at_endpoint"] and (metadata.get("lo_manual") or metadata.get("hi_manual")))
    return {
        "projection_valid": True,
        "t": selected["t"],
        "distance": selected["distance"],
        "global_distance": selected["global_distance"],
        "at_endpoint": selected["at_endpoint"],
        "endpoint_clipped": selected["endpoint_clipped"],
        "support_component_id": metadata.get("component_id"),
        "support_interval_index": int(metadata.get("support_interval_index", -1)),
        "support_endpoint_clipped": support_endpoint,
        "manual_bound_clipped": manual_endpoint,
        "support_infeasible": False,
        "support_violation_q": 0.0,
        "objective_distance": selected["distance"],
    }


def _batched_unconstrained_arc_projections(
    points: np.ndarray,
    rows: np.ndarray,
    geometry: EllipseGeometry,
    sides: np.ndarray,
    interval_specs: Sequence[Mapping[str, Any]],
    *,
    include_global_oracle: bool,
) -> dict[int, list[dict[str, Any]]]:
    """Project all supported rows for one branch in one vectorized call."""

    flat_rows: list[int] = []
    flat_domain_indices: list[int] = []
    flat_domains: list[tuple[float, float]] = []
    for row in rows:
        spec = interval_specs[int(row)]
        manual_intervals = spec.get("manual_intervals")
        rectangles = spec.get("rectangles", ())
        # Rows with neither explicit bounds nor observed support are handled by
        # the legacy finite penalty path.  Precomputing a side projection for
        # them would change that contract.
        if manual_intervals is None and not rectangles:
            continue
        domain = _projection_domain(str(sides[row]), manual_intervals)
        for domain_index, interval in enumerate(domain):
            flat_rows.append(int(row))
            flat_domain_indices.append(domain_index)
            flat_domains.append(interval)
    if not flat_rows:
        return {}

    flat_points = np.asarray(points[np.asarray(flat_rows, dtype=int)], dtype=float)
    local_u, local_v = _local_coordinates(flat_points, geometry)
    t_min = np.asarray([interval[0] for interval in flat_domains], dtype=float)
    t_max = np.asarray([interval[1] for interval in flat_domains], dtype=float)
    projection = _project_ellipse_arc(
        local_u,
        local_v,
        geometry.a,
        geometry.b,
        t_min,
        t_max,
        include_global_oracle=include_global_oracle,
    )
    grouped: dict[int, list[dict[str, Any]]] = {}
    for index, row in enumerate(flat_rows):
        grouped.setdefault(row, []).append(
            {
                "t": float(projection["t"][index]),
                "distance": float(projection["distance"][index]),
                "global_distance": float(projection["global_distance"][index]),
                "at_endpoint": bool(projection["at_endpoint"][index]),
                "endpoint_clipped": bool(projection["endpoint_clipped"][index]),
                "domain_index": flat_domain_indices[index],
            }
        )
    return grouped


class _BranchProjectionPlan:
    __slots__ = (
        "rows",
        "rows_list",
        "n_rows",
        "pts",
        "unc_pos",
        "unc_t_min",
        "unc_t_max",
        "unc_spans",
        "row_rect_idxs",
        "row_has_manual",
        "row_domains",
        "row_raw_rects",
    )

    def __init__(
        self,
        *,
        rows: np.ndarray,
        pts: np.ndarray,
        unc_pos: np.ndarray,
        unc_t_min: np.ndarray,
        unc_t_max: np.ndarray,
        unc_spans: list[tuple[int, int]],
        row_rect_idxs: list[tuple[int, ...]],
        row_has_manual: list[bool],
        row_domains: list[tuple[tuple[float, float], ...]],
        row_raw_rects: list[Sequence[Mapping[str, Any]]],
    ) -> None:
        self.rows = rows
        self.rows_list = [int(r) for r in rows]
        self.n_rows = int(rows.size)
        self.pts = pts
        self.unc_pos = unc_pos
        self.unc_t_min = unc_t_min
        self.unc_t_max = unc_t_max
        self.unc_spans = unc_spans
        self.row_rect_idxs = row_rect_idxs
        self.row_has_manual = row_has_manual
        self.row_domains = row_domains
        self.row_raw_rects = row_raw_rects


class _ArcProjectionPlan:
    __slots__ = (
        "points",
        "compiled_rects",
        "n_rects",
        "ox",
        "oy",
        "tx",
        "ty",
        "nx",
        "ny",
        "t_lo",
        "t_hi",
        "n_lo",
        "n_hi",
        "row_rect_idxs",
        "row_has_manual",
        "row_domains",
        "row_raw_rects",
        "_branch_cache",
    )

    def __init__(
        self,
        points: np.ndarray,
        sides: np.ndarray,
        interval_specs: Sequence[Mapping[str, Any]],
    ) -> None:
        self.points = np.asarray(points, dtype=float)
        n_points = self.points.shape[0]
        rect_id_to_idx: dict[int, int] = {}
        compiled_list: list[_CompiledRect] = []
        _rect_keepalive: list[Mapping[str, Any]] = []
        self.row_rect_idxs: list[tuple[int, ...]] = []
        self.row_has_manual: list[bool] = []
        self.row_domains: list[tuple[tuple[float, float], ...]] = []
        self.row_raw_rects: list[Sequence[Mapping[str, Any]]] = []
        for row in range(n_points):
            spec = interval_specs[row]
            manual = spec.get("manual_intervals")
            rects = spec.get("rectangles", ())
            self.row_has_manual.append(manual is not None)
            self.row_domains.append(tuple(_projection_domain(str(sides[row]), manual)))
            self.row_raw_rects.append(rects)
            idxs: list[int] = []
            for rect in rects:
                rid = id(rect)
                idx = rect_id_to_idx.get(rid)
                if idx is None:
                    idx = len(compiled_list)
                    rect_id_to_idx[rid] = idx
                    compiled_list.append(_compile_rectangle(rect))
                    _rect_keepalive.append(rect)
                idxs.append(idx)
            self.row_rect_idxs.append(tuple(idxs))
        self.compiled_rects = tuple(compiled_list)
        self.n_rects = len(compiled_list)
        if compiled_list:
            self.ox = np.asarray([r.ox for r in compiled_list], dtype=float)
            self.oy = np.asarray([r.oy for r in compiled_list], dtype=float)
            self.tx = np.asarray([r.tx for r in compiled_list], dtype=float)
            self.ty = np.asarray([r.ty for r in compiled_list], dtype=float)
            self.nx = np.asarray([r.nx for r in compiled_list], dtype=float)
            self.ny = np.asarray([r.ny for r in compiled_list], dtype=float)
            self.t_lo = np.asarray([r.t_lo for r in compiled_list], dtype=float)
            self.t_hi = np.asarray([r.t_hi for r in compiled_list], dtype=float)
            self.n_lo = np.asarray([r.n_lo for r in compiled_list], dtype=float)
            self.n_hi = np.asarray([r.n_hi for r in compiled_list], dtype=float)
        else:
            empty = np.empty(0, dtype=float)
            self.ox = self.oy = self.tx = self.ty = self.nx = self.ny = empty
            self.t_lo = self.t_hi = self.n_lo = self.n_hi = empty
        self._branch_cache: dict[bytes, tuple[_BranchProjectionPlan | None, _BranchProjectionPlan | None]] = {}

    def branch_plans(self, branch_ids: np.ndarray) -> tuple[_BranchProjectionPlan | None, _BranchProjectionPlan | None]:
        key = np.asarray(branch_ids, dtype=np.int64).tobytes()
        cached = self._branch_cache.get(key)
        if cached is not None:
            return cached
        plans: list[_BranchProjectionPlan | None] = []
        for branch in (0, 1):
            rows = np.flatnonzero(branch_ids == branch)
            if rows.size == 0:
                plans.append(None)
                continue
            pts = np.asarray(self.points[rows], dtype=float)
            unc_pos_list: list[int] = []
            unc_los: list[float] = []
            unc_his: list[float] = []
            unc_spans: list[tuple[int, int]] = []
            row_rect_idxs: list[tuple[int, ...]] = []
            row_has_manual: list[bool] = []
            row_domains: list[tuple[tuple[float, float], ...]] = []
            row_raw_rects: list[Sequence[Mapping[str, Any]]] = []
            for pos, raw_row in enumerate(rows):
                r_int = int(raw_row)
                has_manual = self.row_has_manual[r_int]
                r_idxs = self.row_rect_idxs[r_int]
                domain = self.row_domains[r_int]
                start = len(unc_pos_list)
                if has_manual or r_idxs:
                    for lo, hi in domain:
                        unc_pos_list.append(pos)
                        unc_los.append(float(lo))
                        unc_his.append(float(hi))
                stop = len(unc_pos_list)
                unc_spans.append((start, stop))
                row_rect_idxs.append(r_idxs)
                row_has_manual.append(has_manual)
                row_domains.append(domain)
                row_raw_rects.append(self.row_raw_rects[r_int])
            plans.append(
                _BranchProjectionPlan(
                    rows=rows,
                    pts=pts,
                    unc_pos=np.asarray(unc_pos_list, dtype=np.intp),
                    unc_t_min=np.asarray(unc_los, dtype=float),
                    unc_t_max=np.asarray(unc_his, dtype=float),
                    unc_spans=unc_spans,
                    row_rect_idxs=row_rect_idxs,
                    row_has_manual=row_has_manual,
                    row_domains=row_domains,
                    row_raw_rects=row_raw_rects,
                )
            )
        pair = (plans[0], plans[1])
        self._branch_cache[key] = pair
        return pair


def _symmetric_arc_projection(
    points: np.ndarray,
    values: Mapping[str, float],
    branch_ids: np.ndarray,
    sides: np.ndarray,
    interval_specs: Sequence[Mapping[str, Any]],
    reference_axis: float,
    *,
    include_global_oracle: bool = False,
    _plan: _ArcProjectionPlan | None = None,
) -> dict[str, Any]:
    geometry = EllipseGeometry.from_values(values)
    n_points = points.shape[0]
    plan = _plan if _plan is not None else _ArcProjectionPlan(points, sides, interval_specs)
    branch_pair = plan.branch_plans(branch_ids)

    t_out = np.full(n_points, np.nan, dtype=float)
    d_out = np.full(n_points, np.nan, dtype=float)
    gd_out = np.full(n_points, np.nan, dtype=float)
    at_ep_out = np.zeros(n_points, dtype=bool)
    ep_clip_out = np.zeros(n_points, dtype=bool)
    sup_ep_out = np.zeros(n_points, dtype=bool)
    man_ep_out = np.zeros(n_points, dtype=bool)
    valid_out = np.zeros(n_points, dtype=bool)
    infeas_out = np.zeros(n_points, dtype=bool)
    viol_out = np.zeros(n_points, dtype=float)
    obj_out = np.full(n_points, np.nan, dtype=float)
    comp_out = np.full(n_points, None, dtype=object)
    iv_idx_out = np.full(n_points, -1, dtype=int)
    imp_out = np.full(n_points, np.nan, dtype=float)

    a_val = geometry.a
    b_val = geometry.b
    a_abs = abs(a_val)
    b_abs = abs(b_val)
    scale_geom = max(1.0, a_abs, b_abs)
    reach_tol = 2.0e-10 * scale_geom
    bound_tol = 2.0e-9 * scale_geom
    compiled_rects = plan.compiled_rects

    for branch, bp in ((0, branch_pair[0]), (1, branch_pair[1])):
        if bp is None:
            continue
        sign = 1.0 if branch == 0 else -1.0
        branch_geometry = EllipseGeometry(
            geometry.cx,
            geometry.cy,
            a_val,
            geometry.axis_ratio,
            reference_axis + sign * geometry.theta,
        )
        branch_u, branch_v = _local_coordinates(bp.pts, branch_geometry)
        if bp.unc_pos.size:
            unc_proj = _project_ellipse_arc(
                branch_u[bp.unc_pos],
                branch_v[bp.unc_pos],
                a_val,
                b_val,
                bp.unc_t_min,
                bp.unc_t_max,
                include_global_oracle=include_global_oracle,
            )
            u_t = unc_proj["t"].tolist()
            u_d = unc_proj["distance"].tolist()
            u_gd = unc_proj["global_distance"].tolist()
            u_ep = unc_proj["at_endpoint"].tolist()
            u_clip = unc_proj["endpoint_clipped"].tolist()
        else:
            u_t = u_d = u_gd = u_ep = u_clip = []

        if plan.n_rects > 0:
            gcos = math.cos(branch_geometry.theta)
            gsin = math.sin(branch_geometry.theta)
            dx_r = branch_geometry.cx - plan.ox
            dy_r = branch_geometry.cy - plan.oy
            base_t_arr = plan.tx * dx_r + plan.ty * dy_r
            cos_t_arr = a_val * (plan.tx * gcos + plan.ty * gsin)
            sin_t_arr = b_val * (-plan.tx * gsin + plan.ty * gcos)
            amp_t_arr = np.hypot(cos_t_arr, sin_t_arr)
            base_n_arr = plan.nx * dx_r + plan.ny * dy_r
            cos_n_arr = a_val * (plan.nx * gcos + plan.ny * gsin)
            sin_n_arr = b_val * (-plan.nx * gsin + plan.ny * gcos)
            amp_n_arr = np.hypot(cos_n_arr, sin_n_arr)
            reach_arr = ~(
                (base_t_arr + amp_t_arr < plan.t_lo - reach_tol)
                | (base_t_arr - amp_t_arr > plan.t_hi + reach_tol)
                | (base_n_arr + amp_n_arr < plan.n_lo - reach_tol)
                | (base_n_arr - amp_n_arr > plan.n_hi + reach_tol)
            )
            base_t = base_t_arr.tolist()
            cos_t = cos_t_arr.tolist()
            sin_t = sin_t_arr.tolist()
            amp_t = amp_t_arr.tolist()
            base_n = base_n_arr.tolist()
            cos_n = cos_n_arr.tolist()
            sin_n = sin_n_arr.tolist()
            amp_n = amp_n_arr.tolist()
            reach_list = reach_arr.tolist()
        else:
            base_t = cos_t = sin_t = amp_t = base_n = cos_n = sin_n = amp_n = []
            reach_list = []

        iv_cache: dict[tuple[int, tuple[tuple[float, float], ...]], list[dict[str, Any]]] = {}
        constr_pos: list[int] = []
        constr_row_slices: list[tuple[int, int, int]] = []  # (row, start_in_constr, stop_in_constr)
        constr_los: list[float] = []
        constr_his: list[float] = []
        constr_meta: list[dict[str, Any]] = []

        rows_list = bp.rows_list
        unc_spans = bp.unc_spans
        row_rect_idxs_list = bp.row_rect_idxs
        row_has_manual_list = bp.row_has_manual
        row_domains_list = bp.row_domains
        row_raw_rects_list = bp.row_raw_rects

        for pos in range(bp.n_rows):
            row = rows_list[pos]
            span_lo, span_hi = unc_spans[pos]
            r_idxs = row_rect_idxs_list[pos]
            domain = row_domains_list[pos]
            if r_idxs:
                reachable_ris = [ri for ri in r_idxs if reach_list[ri]]
                matched = False
                if span_hi > span_lo and reachable_ris:
                    cand_indices = (
                        (span_lo,)
                        if span_hi - span_lo == 1
                        else sorted(range(span_lo, span_hi), key=lambda k: (u_d[k], u_t[k]))
                    )
                    for k in cand_indices:
                        cand_t = u_t[k]
                        ct = math.cos(cand_t)
                        st = math.sin(cand_t)
                        for ri in reachable_ris:
                            v0 = base_t[ri] + cos_t[ri] * ct + sin_t[ri] * st
                            v1 = base_n[ri] + cos_n[ri] * ct + sin_n[ri] * st
                            av0 = -v0 if v0 < 0.0 else v0
                            av1 = -v1 if v1 < 0.0 else v1
                            sc = scale_geom
                            if av0 > sc:
                                sc = av0
                            if av1 > sc:
                                sc = av1
                            tol = 2.0e-10 * sc
                            rect_c = compiled_rects[ri]
                            if (
                                rect_c.t_lo - tol <= v0 <= rect_c.t_hi + tol
                                and rect_c.n_lo - tol <= v1 <= rect_c.n_hi + tol
                            ):
                                at_b = (
                                    abs(v0 - rect_c.t_lo) <= bound_tol
                                    or abs(v0 - rect_c.t_hi) <= bound_tol
                                    or abs(v1 - rect_c.n_lo) <= bound_tol
                                    or abs(v1 - rect_c.n_hi) <= bound_tol
                                )
                                t_out[row] = cand_t
                                d_out[row] = u_d[k]
                                gd_out[row] = u_gd[k]
                                at_ep_out[row] = u_ep[k]
                                ep_clip_out[row] = u_clip[k]
                                comp_out[row] = rect_c.component_id
                                iv_idx_out[row] = rect_c.segment_index
                                sup_ep_out[row] = at_b
                                man_ep_out[row] = u_ep[k]
                                valid_out[row] = True
                                infeas_out[row] = False
                                viol_out[row] = 0.0
                                obj_out[row] = u_d[k]
                                matched = True
                                break
                        if matched:
                            break
                if matched:
                    continue

                c_start = len(constr_pos)
                for ri in reachable_ris:
                    iv_key = (ri, domain)
                    ivs = iv_cache.get(iv_key)
                    if ivs is None:
                        br = _BranchRect(
                            rect=compiled_rects[ri],
                            base_t=base_t[ri],
                            cos_t=cos_t[ri],
                            sin_t=sin_t[ri],
                            amp_t=amp_t[ri],
                            base_n=base_n[ri],
                            cos_n=cos_n[ri],
                            sin_n=sin_n[ri],
                            amp_n=amp_n[ri],
                            reachable=True,
                        )
                        ivs = _branch_rect_intervals(branch_geometry, br, domain)
                        iv_cache[iv_key] = ivs
                    for interval in ivs:
                        constr_pos.append(pos)
                        constr_los.append(interval["lo"])
                        constr_his.append(interval["hi"])
                        constr_meta.append(interval)
                c_stop = len(constr_pos)
                if c_stop > c_start:
                    constr_row_slices.append((row, c_start, c_stop))
                else:
                    if span_hi > span_lo:
                        best_k = (
                            span_lo
                            if span_hi - span_lo == 1
                            else min(range(span_lo, span_hi), key=lambda k: (u_d[k], u_t[k]))
                        )
                        pt_best = branch_geometry.point(u_t[best_k])
                        rect_viol = _compiled_q_rectangle_violation(
                            float(pt_best[0]), float(pt_best[1]), r_idxs, compiled_rects
                        )
                        penalty = max(u_d[best_k], rect_viol if rect_viol is not None else 0.0, 1.0e-12)
                    else:
                        penalty = _support_violation_q(
                            bp.pts[pos], branch_geometry, row_raw_rects_list[pos], domain
                        )
                    valid_out[row] = False
                    infeas_out[row] = True
                    viol_out[row] = float(penalty)
                    obj_out[row] = float(penalty)
            elif row_has_manual_list[pos] and span_hi > span_lo:
                best_k = (
                    span_lo
                    if span_hi - span_lo == 1
                    else min(range(span_lo, span_hi), key=lambda k: (u_d[k], u_t[k]))
                )
                at_ep = u_ep[best_k]
                t_out[row] = u_t[best_k]
                d_out[row] = u_d[best_k]
                gd_out[row] = u_gd[best_k]
                at_ep_out[row] = at_ep
                ep_clip_out[row] = u_clip[best_k]
                comp_out[row] = None
                iv_idx_out[row] = best_k - span_lo
                sup_ep_out[row] = False
                man_ep_out[row] = at_ep
                valid_out[row] = True
                infeas_out[row] = False
                viol_out[row] = 0.0
                obj_out[row] = u_d[best_k]
            else:
                if span_hi > span_lo:
                    best_k = (
                        span_lo
                        if span_hi - span_lo == 1
                        else min(range(span_lo, span_hi), key=lambda k: (u_d[k], u_t[k]))
                    )
                    penalty = max(u_d[best_k], 1.0e-12)
                else:
                    penalty = _support_violation_q(
                        bp.pts[pos], branch_geometry, row_raw_rects_list[pos], domain
                    )
                valid_out[row] = False
                infeas_out[row] = True
                viol_out[row] = float(penalty)
                obj_out[row] = float(penalty)

        if constr_row_slices:
            c_idx_arr = np.asarray(constr_pos, dtype=np.intp)
            c_proj = _project_ellipse_arc(
                branch_u[c_idx_arr],
                branch_v[c_idx_arr],
                a_val,
                b_val,
                np.asarray(constr_los, dtype=float),
                np.asarray(constr_his, dtype=float),
                include_global_oracle=include_global_oracle,
            )
            c_t = c_proj["t"].tolist()
            c_d = c_proj["distance"].tolist()
            c_gd = c_proj["global_distance"].tolist()
            c_ep = c_proj["at_endpoint"].tolist()
            c_clip = c_proj["endpoint_clipped"].tolist()
            for row, c_start, c_stop in constr_row_slices:
                best_k = (
                    c_start
                    if c_stop - c_start == 1
                    else min(
                        range(c_start, c_stop),
                        key=lambda k: (c_d[k], c_t[k], str(constr_meta[k].get("component_id"))),
                    )
                )
                meta = constr_meta[best_k]
                at_ep = c_ep[best_k]
                sup_ep = bool(at_ep and (meta.get("lo_support") or meta.get("hi_support")))
                man_ep = bool(at_ep and (meta.get("lo_manual") or meta.get("hi_manual")))
                t_out[row] = c_t[best_k]
                d_out[row] = c_d[best_k]
                gd_out[row] = c_gd[best_k]
                at_ep_out[row] = at_ep
                ep_clip_out[row] = c_clip[best_k]
                comp_out[row] = meta.get("component_id")
                iv_idx_out[row] = int(meta.get("support_interval_index", -1))
                sup_ep_out[row] = sup_ep
                man_ep_out[row] = man_ep
                valid_out[row] = True
                infeas_out[row] = False
                viol_out[row] = 0.0
                obj_out[row] = c_d[best_k]

        imp_out[bp.rows] = ellipse_implicit(bp.pts, branch_geometry)

    signed_distance = np.copysign(obj_out, imp_out)
    signed_distance = np.nan_to_num(signed_distance, nan=1.0e12, posinf=1.0e12, neginf=-1.0e12)
    objective_distance = np.nan_to_num(obj_out, nan=1.0e12, posinf=1.0e12, neginf=1.0e12)
    return {
        "t": t_out,
        "distance": d_out,
        "global_distance": gd_out,
        "at_endpoint": at_ep_out,
        "endpoint_clipped": ep_clip_out,
        "support_endpoint_clipped": sup_ep_out,
        "manual_bound_clipped": man_ep_out,
        "projection_valid": valid_out,
        "support_infeasible": infeas_out,
        "support_violation_q": viol_out,
        "objective_distance": objective_distance,
        "support_component_id": comp_out,
        "support_interval_index": iv_idx_out,
        "implicit": imp_out,
        "signed_distance": signed_distance,
    }


def _parameter_set_for_arcs(
    points: np.ndarray,
    parameters: ParameterSet | Mapping[str, Any] | None,
    reference_axis: float,
) -> ParameterSet:
    result = _make_parameter_set(points, parameters)
    if parameters is None:
        # Re-express the data-derived orientation relative to the shared
        # reference axis.  Center and axis ratio remain free under their
        # physical bounds; the arc solver must not impose a hidden centered or
        # very-flat prior when callers selected the standard fit.
        relative = (result["theta"].value - reference_axis + _HALF_PI) % math.pi - _HALF_PI
        result["theta"].set_value(relative)

    theta_spec = result["theta"]
    lower = max(0.0, theta_spec.min if theta_spec.min is not None else 0.0)
    upper = min(_HALF_PI, theta_spec.max if theta_spec.max is not None else _HALF_PI)
    if lower > upper:
        raise ValueError("symmetric arc theta bounds must overlap [0, pi/2]")
    if theta_spec.expr is None:
        canonical = abs((float(theta_spec.value) + _HALF_PI) % math.pi - _HALF_PI)
        result["theta"] = theta_spec.copy(
            value=float(np.clip(canonical, lower, upper)),
            min=lower,
            max=upper,
            name="theta",
        )
    else:
        result["theta"] = theta_spec.copy(min=lower, max=upper, name="theta")
    return result


def _wrap_half_turn(value: float) -> float:
    return (float(value) + _HALF_PI) % math.pi - _HALF_PI


def _algebraic_arc_seed(
    points: np.ndarray,
    labels: np.ndarray,
    parameters: ParameterSet,
    reference_axis: float,
) -> ParameterSet:
    """Seed free axes from the fixed-centre quadratic ellipse equation.

    Very flat, short arcs can make the covariance initial guess follow the
    local tangent rather than the ellipse's major axis.  Each labelled branch
    supplies a small linear conic problem; with a free centre the linear and
    quadratic terms also recover a centre seed.  Positive eigenvalues provide
    deterministic axis and orientation seeds.  This is an initialization only.
    The bounded closest-point fit remains the sole nonlinear optimizer and all
    user bounds/fixed/tied states are preserved.
    """

    if points.shape[0] < 10 or any(np.count_nonzero(labels == branch) < 5 for branch in (0, 1)):
        return parameters
    values = parameters.resolve()
    centre = np.asarray((values["cx"], values["cy"]), dtype=float)
    fixed_center = parameters["cx"].is_fixed and parameters["cy"].is_fixed
    branch_axes: list[tuple[np.ndarray, float, float, float]] = []
    for branch in (0, 1):
        centered = points[labels == branch] - centre
        if fixed_center:
            design = np.column_stack(
                (centered[:, 0] ** 2, 2.0 * centered[:, 0] * centered[:, 1], centered[:, 1] ** 2)
            )
        else:
            design = np.column_stack(
                (
                    centered[:, 0] ** 2,
                    2.0 * centered[:, 0] * centered[:, 1],
                    centered[:, 1] ** 2,
                    centered[:, 0],
                    centered[:, 1],
                )
            )
        required_rank = 3 if fixed_center else 5
        if np.linalg.matrix_rank(design) < required_rank:
            return parameters
        try:
            coefficients, _, _, singular_values = np.linalg.lstsq(
                design, np.ones(centered.shape[0], dtype=float), rcond=None
            )
        except np.linalg.LinAlgError:
            return parameters
        if singular_values.size < 3 or singular_values[-1] <= 0.0:
            return parameters
        condition = float(singular_values[0] / singular_values[-1])
        if not np.isfinite(condition) or condition > 1.0e12:
            return parameters
        matrix = np.asarray(
            ((coefficients[0], coefficients[1]), (coefficients[1], coefficients[2])),
            dtype=float,
        )
        if fixed_center:
            branch_centre = centre.copy()
            normalization = 1.0
        else:
            linear = np.asarray(coefficients[3:5], dtype=float)
            try:
                branch_offset = -0.5 * np.linalg.solve(matrix, linear)
            except np.linalg.LinAlgError:
                return parameters
            branch_centre = centre + branch_offset
            normalization = 1.0 + float(branch_offset @ matrix @ branch_offset)
        if not np.isfinite(normalization) or abs(normalization) <= np.finfo(float).tiny:
            return parameters
        matrix = matrix / normalization
        eigenvalues, eigenvectors = np.linalg.eigh(matrix)
        if (
            not np.all(np.isfinite(eigenvalues))
            or np.any(eigenvalues <= 0.0)
            or not np.all(np.isfinite(eigenvectors))
        ):
            return parameters
        major_index = int(np.argmin(eigenvalues))
        axes = 1.0 / np.sqrt(eigenvalues)
        a_seed = float(axes[major_index])
        ratio_seed = float(np.min(axes) / np.max(axes))
        angle = math.atan2(
            float(eigenvectors[1, major_index]),
            float(eigenvectors[0, major_index]),
        )
        branch_axes.append((np.asarray(branch_centre, dtype=float), a_seed, ratio_seed, angle))

    centre_seed = np.mean([item[0] for item in branch_axes], axis=0)
    a_seed = float(np.mean([item[1] for item in branch_axes]))
    ratio_seed = float(np.mean([item[2] for item in branch_axes]))
    relative_angles = [
        _wrap_half_turn(branch_axes[0][3] - reference_axis),
        _wrap_half_turn(branch_axes[1][3] - reference_axis),
    ]
    theta_seed = float(np.mean(np.abs(relative_angles)))
    if not all(np.isfinite((a_seed, ratio_seed, theta_seed))):
        return parameters
    seeded = parameters.copy()
    for name, value in (
        ("cx", float(centre_seed[0])),
        ("cy", float(centre_seed[1])),
        ("a", a_seed),
        ("axis_ratio", ratio_seed),
        ("theta", theta_seed),
    ):
        spec = seeded[name]
        if spec.expr is not None or not spec.vary:
            continue
        if spec.min is not None:
            value = max(float(spec.min), value)
        if spec.max is not None:
            value = min(float(spec.max), value)
        try:
            spec.set_value(value)
        except ValueError:
            return parameters
    return seeded


def _observed_radius_seed(points: np.ndarray, parameters: ParameterSet) -> ParameterSet:
    """Replace the chord-length ``a`` guess with the observed |q-c| envelope.

    Butterfly wings sit near the major-axis tips.  The covariance / algebraic
    seeds can follow the upper–lower chord (~2a).  When the centre is fixed,
    the high quantile of observed radii is the physically consistent scale.
    When the caller left ``a`` unbounded, a tight envelope around the
    outer-radius quantile is applied.  Short-arc closest-point fits otherwise
    wander to a larger-a family.  Caller-supplied finite bounds are preserved.
    """

    if points.shape[0] < 5:
        return parameters
    spec = parameters["a"]
    if spec.expr is not None or not spec.vary:
        return parameters
    values = parameters.resolve()
    try:
        cx, cy = float(values["cx"]), float(values["cy"])
    except (KeyError, TypeError, ValueError):
        return parameters
    if not (parameters["cx"].is_fixed and parameters["cy"].is_fixed):
        return parameters
    if not np.isfinite(cx) or not np.isfinite(cy):
        return parameters
    radii = np.hypot(points[:, 0] - cx, points[:, 1] - cy)
    finite = radii[np.isfinite(radii) & (radii > 0.0)]
    if finite.size < 5:
        return parameters
    r_hi = float(np.quantile(finite, 0.90))
    r_max = float(np.max(finite))
    if not all(np.isfinite((r_hi, r_max))) or r_hi <= 0.0 or r_max <= 0.0:
        return parameters
    a_seed = r_hi
    default_min = spec.min is None or float(spec.min) <= 10.0 * np.finfo(float).eps
    default_max = spec.max is None or not np.isfinite(float(spec.max))
    lower = float(spec.min) if not default_min else max(0.97 * r_hi, np.finfo(float).eps)
    upper = float(spec.max) if not default_max else None
    if default_max:
        # Short-arc closest-point costs decrease as a grows, so any loose
        # envelope is saturated.  Pin a to the observed outer-radius
        # quantile; that is the origin-centred tip scale.
        upper = 1.03 * r_hi
    if upper is not None and lower > upper:
        return parameters
    value = float(a_seed if upper is None else np.clip(a_seed, lower, upper))
    try:
        seeded = parameters.copy()
        seeded["a"] = spec.copy(value=value, min=lower, max=upper, name="a")
    except ValueError:
        return parameters
    return seeded


def _select_candidate(
    candidates: list[tuple[int, EllipseFitResult, dict[str, Any]]],
) -> tuple[int, EllipseFitResult, tuple[dict[str, Any], ...]]:
    finite_candidates = [item for item in candidates if np.isfinite(item[1].cost)]
    pool = finite_candidates if finite_candidates else candidates
    selected_index, selected, _ = min(
        pool,
        key=lambda item: (
            float(item[1].cost) if np.isfinite(item[1].cost) else float("inf"),
            not bool(item[1].success),
            item[0],
        ),
    )
    return selected_index, selected, tuple(item[2] for item in candidates)


def _mirror_point(point: np.ndarray, center: np.ndarray, reference_axis: float) -> np.ndarray:
    axis = np.asarray([math.cos(reference_axis), math.sin(reference_axis)], dtype=float)
    normal = np.asarray([-axis[1], axis[0]], dtype=float)
    delta = point - center
    return center + axis * float(np.dot(delta, axis)) - normal * float(np.dot(delta, normal))


def _update_mirror_evidence(
    point_diagnostics: list[dict[str, Any]],
    arc_records: dict[int, dict[str, Any]],
    reference_axis: float,
    *,
    reference_center: Sequence[float] | None = None,
) -> None:
    """Pair observed source arcs using fixed labels and q-space reflection."""

    center: np.ndarray | None = None
    if reference_center is not None:
        try:
            candidate = np.asarray([float(reference_center[0]), float(reference_center[1])], dtype=float)
            if np.all(np.isfinite(candidate)):
                center = candidate
        except (TypeError, ValueError, IndexError):
            center = None
    if center is None:
        centers = [
            (float(item["center_qx"]), float(item["center_qy"]))
            for item in point_diagnostics
            if item.get("center_qx") is not None and item.get("center_qy") is not None
        ]
        if centers:
            candidate = np.asarray(centers, dtype=float)
            if candidate.size and np.all(np.isfinite(candidate)):
                center = np.median(candidate, axis=0)
    by_arc: dict[int, list[dict[str, Any]]] = {}
    for item in point_diagnostics:
        if not item.get("accepted") or not np.isfinite(item.get("qx", np.nan)) or not np.isfinite(item.get("qy", np.nan)):
            continue
        arc_id = item.get("arc_id")
        if isinstance(arc_id, Integral) and not isinstance(arc_id, (bool, np.bool_)):
            by_arc.setdefault(int(arc_id), []).append(item)
    for arc_id, arc in arc_records.items():
        if center is None:
            arc.update(
                {
                    "mirror_symmetry_status": "unavailable",
                    "mirror_symmetry_reason": "tracer_center_unavailable",
                    "mirror_partner_arc_ids": [],
                    "mirror_pair_fraction": None,
                    "mirror_deviation_q_median": None,
                    "mirror_deviation_q_rms": None,
                    "mirror_deviation_q_p95": None,
                }
            )
            continue
        branch = arc.get("branch_id")
        side = arc.get("side")
        if branch not in (0, 1) or side not in ("upper", "lower"):
            arc.update(
                {
                    "mirror_symmetry_status": "unavailable",
                    "mirror_symmetry_reason": "source_branch_or_side_unresolved",
                    "mirror_partner_arc_ids": [],
                    "mirror_pair_fraction": None,
                    "mirror_deviation_q_median": None,
                    "mirror_deviation_q_rms": None,
                    "mirror_deviation_q_p95": None,
                }
            )
            continue
        source = by_arc.get(int(arc_id), [])
        partner_side = "lower" if side == "upper" else "upper"
        partner_arcs = [
            other_id
            for other_id, other in arc_records.items()
            if other_id != arc_id and other.get("branch_id") == 1 - branch and other.get("side") == partner_side
        ]
        partners = [item for other_id in partner_arcs for item in by_arc.get(other_id, [])]
        if not source or not partners:
            arc.update(
                {
                    "mirror_symmetry_status": "unpaired",
                    "mirror_symmetry_reason": "opposite_fixed_label_arc_unavailable",
                    "mirror_partner_arc_ids": sorted(int(item) for item in partner_arcs),
                    "mirror_pair_fraction": 0.0,
                    "mirror_deviation_q_median": None,
                    "mirror_deviation_q_rms": None,
                    "mirror_deviation_q_p95": None,
                }
            )
            continue
        deviations: list[float] = []
        ambiguous = False
        for item in source:
            source_q = np.asarray([float(item["qx"]), float(item["qy"])], dtype=float)
            target = _mirror_point(source_q, center, reference_axis)
            distances = []
            for partner in partners:
                partner_q = np.asarray([float(partner["qx"]), float(partner["qy"])], dtype=float)
                distance = float(np.linalg.norm(partner_q - target))
                scale = max(
                    _as_finite(item.get("support_padding_q")) or 0.0,
                    _as_finite(partner.get("support_padding_q")) or 0.0,
                    1.0e-12,
                )
                if distance <= 2.0 * scale:
                    distances.append((distance, partner))
            distances.sort(key=lambda pair: (pair[0], str(pair[1].get("point_id", ""))))
            if not distances:
                continue
            if len(distances) > 1 and abs(distances[1][0] - distances[0][0]) <= 1.0e-12:
                ambiguous = True
                continue
            deviations.append(float(distances[0][0]))
        fraction = float(len(deviations) / len(source)) if source else 0.0
        status = "ambiguous" if ambiguous else "observed" if deviations else "unpaired"
        arc.update(
            {
                "mirror_symmetry_status": status,
                "mirror_symmetry_reason": "multiple_equal_nearest_pairs" if ambiguous else None if deviations else "no_partner_within_observed_padding",
                "mirror_partner_arc_ids": sorted(int(item) for item in partner_arcs),
                "mirror_pair_fraction": fraction,
                "mirror_deviation_q_median": float(np.median(deviations)) if deviations else None,
                "mirror_deviation_q_rms": float(np.sqrt(np.mean(np.square(deviations)))) if deviations else None,
                "mirror_deviation_q_p95": float(np.percentile(deviations, 95.0)) if deviations else None,
            }
        )


def _update_diagnostics(
    point_diagnostics: list[dict[str, Any]],
    arc_records: dict[int, dict[str, Any]],
    valid_original_indices: list[int],
    projection: Mapping[str, np.ndarray],
    signed_residuals: np.ndarray,
    global_labels: np.ndarray,
    values: Mapping[str, float],
    reference_axis: float,
    reference_center: Sequence[float] | None = None,
) -> list[dict[str, Any]]:
    base_geometry = EllipseGeometry.from_values(values)
    for row, original_index in enumerate(valid_original_indices):
        diagnostic = point_diagnostics[original_index]
        branch = int(global_labels[row])
        valid = bool(projection["projection_valid"][row])
        t_raw = projection["t"][row]
        distance_raw = projection["distance"][row]
        sign = 1.0 if branch == 0 else -1.0
        branch_geometry = EllipseGeometry(
            base_geometry.cx,
            base_geometry.cy,
            base_geometry.a,
            base_geometry.axis_ratio,
            reference_axis + sign * base_geometry.theta,
        )
        t_value = float(t_raw) if valid and np.isfinite(t_raw) else None
        distance = float(distance_raw) if valid and np.isfinite(distance_raw) else None
        projected = np.asarray(branch_geometry.point(t_value), dtype=float).reshape(2) if t_value is not None else None
        normal_residual = float(
            ellipse_sampson_residuals(
                np.asarray([[diagnostic.get("qx", np.nan), diagnostic.get("qy", np.nan)]], dtype=float),
                branch_geometry,
            )[0]
        ) if valid and "qx" in diagnostic and "qy" in diagnostic else None
        support_violation = float(projection["support_violation_q"][row])
        diagnostic.update(
            {
                "fit_branch_id": branch,
                "projection_valid": valid,
                "projection_t": t_value,
                "projected_qx": float(projected[0]) if projected is not None else None,
                "projected_qy": float(projected[1]) if projected is not None else None,
                "projection_distance_q": distance,
                "distance_q": distance,
                "projection_residual_q": float(signed_residuals[row]) if valid else None,
                "normal_residual_q": normal_residual,
                "global_distance_oracle_q": float(projection["global_distance"][row]) if valid and np.isfinite(projection["global_distance"][row]) else None,
                "projection_at_endpoint": bool(projection["at_endpoint"][row]) if valid else False,
                "endpoint_clipped": bool(projection["endpoint_clipped"][row]) if valid else False,
                "support_component_id": projection["support_component_id"][row],
                "support_interval_index": int(projection["support_interval_index"][row]),
                "support_endpoint_clipped": bool(projection["support_endpoint_clipped"][row]),
                "manual_bound_clipped": bool(projection["manual_bound_clipped"][row]),
                "support_infeasible": bool(projection["support_infeasible"][row]),
                "support_violation_q": support_violation if np.isfinite(support_violation) else None,
                "projection_reason": "valid_observed_support_projection" if valid else "observed_support_infeasible",
            }
        )
        arc_id = int(diagnostic["arc_id"])
        arc = arc_records[arc_id]
        arc.setdefault("_projection_t", [])
        arc.setdefault("_distances", [])
        arc.setdefault("_normal_residuals", [])
        arc.setdefault("_normal_ratios", [])
        arc.setdefault("_valid_count", 0)
        arc.setdefault("_invalid_count", 0)
        arc.setdefault("_endpoint_count", 0)
        arc.setdefault("_support_endpoint_count", 0)
        arc.setdefault("_manual_endpoint_count", 0)
        arc.setdefault("_support_violations", [])
        if valid:
            arc["_projection_t"].append(float(t_value))
            arc["_distances"].append(float(distance))
            if normal_residual is not None and np.isfinite(normal_residual):
                arc["_normal_residuals"].append(float(normal_residual))
                sigma = _as_finite(diagnostic.get("localization_sigma_q"))
                if sigma is not None and sigma > 0.0:
                    arc["_normal_ratios"].append(float(abs(normal_residual) / sigma))
            arc["_valid_count"] += 1
            if bool(projection["at_endpoint"][row]):
                arc["_endpoint_count"] += 1
            if bool(projection["support_endpoint_clipped"][row]):
                arc["_support_endpoint_count"] += 1
            if bool(projection["manual_bound_clipped"][row]):
                arc["_manual_endpoint_count"] += 1
        else:
            arc["_invalid_count"] += 1
            if np.isfinite(support_violation):
                arc["_support_violations"].append(support_violation)

    for arc in arc_records.values():
        t_values = np.asarray(arc.pop("_projection_t", ()), dtype=float)
        distances = np.asarray(arc.pop("_distances", ()), dtype=float)
        normal_residuals = np.asarray(arc.pop("_normal_residuals", ()), dtype=float)
        normal_ratios = np.asarray(arc.pop("_normal_ratios", ()), dtype=float)
        support_violations = np.asarray(arc.pop("_support_violations", ()), dtype=float)
        valid_count = int(arc.pop("_valid_count", 0))
        invalid_count = int(arc.pop("_invalid_count", 0))
        endpoint_count = int(arc.pop("_endpoint_count", 0))
        support_endpoint_count = int(arc.pop("_support_endpoint_count", 0))
        manual_endpoint_count = int(arc.pop("_manual_endpoint_count", 0))
        arc["projection_t_min"] = float(np.min(t_values)) if t_values.size else None
        arc["projection_t_max"] = float(np.max(t_values)) if t_values.size else None
        arc["projection_span"] = float(np.ptp(t_values)) if t_values.size else 0.0
        arc["endpoint_fraction"] = float(endpoint_count / t_values.size) if t_values.size else 0.0
        arc["support_endpoint_fraction"] = float(support_endpoint_count / t_values.size) if t_values.size else 0.0
        arc["manual_endpoint_fraction"] = float(manual_endpoint_count / t_values.size) if t_values.size else 0.0
        arc["valid_projection_count"] = valid_count
        arc["infeasible_projection_count"] = invalid_count
        arc["projection_rmse_q"] = (
            float(np.sqrt(np.mean(np.square(distances)))) if distances.size else None
        )
        arc["normal_residual_q_median"] = float(np.median(normal_residuals)) if normal_residuals.size else None
        arc["normal_residual_q_rms"] = float(np.sqrt(np.mean(np.square(normal_residuals)))) if normal_residuals.size else None
        arc["normal_residual_q_p95"] = float(np.percentile(np.abs(normal_residuals), 95.0)) if normal_residuals.size else None
        arc["normal_residual_localization_ratio_median"] = float(np.median(normal_ratios)) if normal_ratios.size else None
        arc["normal_residual_localization_ratio_rms"] = float(np.sqrt(np.mean(np.square(normal_ratios)))) if normal_ratios.size else None
        arc["normal_residual_localization_ratio_p95"] = float(np.percentile(normal_ratios, 95.0)) if normal_ratios.size else None
        arc["support_violation_q_median"] = float(np.median(support_violations)) if support_violations.size else None
        arc["support_violation_q_max"] = float(np.max(support_violations)) if support_violations.size else None
        arc["support_infeasible"] = bool(invalid_count > 0)
        arc.setdefault("support_gap_count", 0)
        arc.setdefault("support_status", "unavailable")
        arc["evidence_status"] = "incomplete" if invalid_count or not normal_residuals.size else "observed"
    _update_mirror_evidence(
        point_diagnostics,
        arc_records,
        reference_axis,
        reference_center=reference_center,
    )
    return point_diagnostics


def fit_arc_ellipses(
    points: list[dict[str, Any]],
    *,
    parameters: ParameterSet | Mapping[str, Any] | None = None,
    reference_axis_deg: float = 0.0,
    multistart: int = 7,
    max_nfev: int = 800,
    cancel_event: Any = None,
    observed_support: Mapping[Any, Any] | None = None,
    reference_center: Sequence[float] | None = None,
    observed_tip_constraint: bool = True,
) -> dict[str, Any]:
    """Fit a shared-centre mirror pair to labelled bounded ellipse arcs.

    ``branch_id=0`` is the ellipse at ``reference_axis + theta`` and
    ``branch_id=1`` is the ellipse at ``reference_axis - theta``.  Within
    either ellipse, ``upper`` means local parameter ``t`` in ``[0, pi]`` and
    ``lower`` means ``t`` in ``[pi, 2*pi]``.  Manual arc bounds are intersected
    with that side interval; points without manual bounds require a frozen
    observed q-space support corridor.
    """

    reference_axis = math.radians(float(reference_axis_deg))
    if not np.isfinite(reference_axis):
        raise ValueError("reference_axis_deg must be finite")
    if not isinstance(observed_tip_constraint, (bool, np.bool_)):
        raise ValueError("observed_tip_constraint must be boolean")
    if isinstance(max_nfev, (bool, np.bool_)) or not isinstance(max_nfev, Integral) or int(max_nfev) < 1:
        raise ValueError("max_nfev must be an integer >= 1")
    multistart_count = _validate_multistart_count(multistart)
    (
        xy,
        source_labels,
        sides,
        _arc_ids,
        sigmas,
        point_diagnostics,
        arc_records,
        parsed_rows,
    ) = _parse_points(points, support_registry=observed_support)
    if xy.shape[0] == 0:
        for diagnostic in point_diagnostics:
            arc_id = diagnostic.get("arc_id")
            if diagnostic.get("excluded") and isinstance(arc_id, int) and arc_id in arc_records:
                arc_records[arc_id].setdefault("excluded_reasons", []).append(
                    diagnostic.get("excluded_reason")
                )
        return {
            "fit": None,
            "point_diagnostics": point_diagnostics,
            "points": point_diagnostics,
            "rows": point_diagnostics,
            "arc_diagnostics": [arc_records[key] for key in sorted(arc_records)],
            "error": "no accepted points with valid branch, side, and arc labels",
            "message": "no accepted points with valid branch, side, and arc labels",
            "branch_swap_applied": False,
        }

    valid_original_indices = [
        index for index, diagnostic in enumerate(point_diagnostics) if diagnostic.get("used")
    ]
    interval_specs = [
        {
            "manual_intervals": row.get("manual_intervals"),
            "rectangles": row.get("rectangles", ()),
            "support_status": row.get("support_status"),
        }
        for row in parsed_rows
    ]
    parameter_set = _parameter_set_for_arcs(xy, parameters, reference_axis)
    parameter_set = _algebraic_arc_seed(xy, source_labels, parameter_set, reference_axis)
    if observed_tip_constraint:
        parameter_set = _observed_radius_seed(xy, parameter_set)
    sigma_weights = 1.0 / sigmas
    projection_plan = _ArcProjectionPlan(xy, sides, interval_specs)

    def objective(candidate: ParameterSet, labels: np.ndarray) -> np.ndarray:
        raise_if_cancelled(cancel_event, "ellipse:arc:residual")
        projection = _symmetric_arc_projection(
            xy,
            candidate.resolve(),
            labels,
            sides,
            interval_specs,
            reference_axis,
            include_global_oracle=False,
            _plan=projection_plan,
        )
        return projection["signed_distance"] * sigma_weights

    label_options = [source_labels]
    if np.any(source_labels == 0) and np.any(source_labels == 1):
        # Branch IDs identify the observed components, while the mirror pair
        # itself is invariant under a global component swap.  Trying this one
        # deterministic alternative handles that equivalence without ever
        # inferring a label for an individual point.
        label_options.append(1 - source_labels)

    all_candidates: list[tuple[int, EllipseFitResult, dict[str, Any], np.ndarray]] = []
    candidate_index = 0
    for option_index, labels in enumerate(label_options):
        starts = _multistart_parameter_sets(parameter_set, multistart_count)
        for start_index, start in enumerate(starts):
            raise_if_cancelled(cancel_event, "ellipse:arc:multistart")
            result = _run_fit(
                xy,
                start,
                lambda candidate, labels=labels: objective(candidate, labels),
                loss="soft_l1",
                f_scale=1.0,
                max_nfev=int(max_nfev),
                model="bounded_arc_symmetric_double_ellipse",
                components=2,
                labels=labels,
                reference_axis=reference_axis,
                residual="geometric",
                cancel_event=cancel_event,
            )
            record = {
                "start_index": int(start_index),
                "label_option": int(option_index),
                "start_values": dict(start.resolve()),
                "values": dict(result.values),
                "success": bool(result.success),
                "finite_cost": bool(np.isfinite(result.cost)),
                "cost": float(result.cost),
                "message": str(result.message),
            }
            all_candidates.append((candidate_index, result, record, labels))
            candidate_index += 1

    selected_index, selected, _ = _select_candidate(
        [(index, result, record) for index, result, record, _ in all_candidates]
    )
    selected_item = next(item for item in all_candidates if item[0] == selected_index)
    selected_labels = selected_item[3]
    # Preserve the canonical result type and attach the complete deterministic
    # audit trail, including the optional global branch swap.
    fit = EllipseFitResult(
        **{
            field_name: getattr(selected, field_name)
            for field_name in EllipseFitResult.__dataclass_fields__
            if field_name not in {"candidate_solutions", "selected_start_index", "multistart_count"}
        },
        candidate_solutions=tuple(item[2] for item in all_candidates),
        selected_start_index=int(selected_item[2]["start_index"]),
        multistart_count=multistart_count,
    )

    projection = _symmetric_arc_projection(
        xy,
        fit.values,
        selected_labels,
        sides,
        interval_specs,
        reference_axis,
        include_global_oracle=True,
        _plan=projection_plan,
    )
    signed_residuals = np.asarray(projection["signed_distance"], dtype=float)
    _update_diagnostics(
        point_diagnostics,
        arc_records,
        valid_original_indices,
        projection,
        signed_residuals,
        selected_labels,
        fit.values,
        reference_axis,
        reference_center,
    )
    valid_projection = np.asarray(projection["projection_valid"], dtype=bool)
    # ``fit.residuals`` remains the sigma-weighted optimizer objective.  The
    # public coverage metric is deliberately rebuilt from valid, unweighted
    # q-space projection distances so its units cannot be mistaken for sigma
    # units.  Invalid support rows never enter the RMS.
    coverage_points = xy[valid_projection]
    coverage_distances = np.asarray(projection["distance"], dtype=float)[valid_projection]
    coverage_labels = np.asarray(selected_labels, dtype=int)[valid_projection]
    fit.coverage = _coverage(
        coverage_points,
        coverage_distances,
        fit.parameters,
        components=2,
        labels=coverage_labels,
        reference_axis=reference_axis,
        radial_rms_definition="unweighted_q_space_projection_distance",
        radial_rms_units="q",
    )
    for diagnostic in point_diagnostics:
        if diagnostic.get("excluded"):
            arc_id = diagnostic.get("arc_id")
            if isinstance(arc_id, int) and arc_id in arc_records:
                arc_records[arc_id].setdefault("excluded_reasons", []).append(
                    diagnostic.get("excluded_reason")
                )
    arc_diagnostics = [arc_records[key] for key in sorted(arc_records)]
    return {
        "fit": fit,
        "point_diagnostics": point_diagnostics,
        "points": point_diagnostics,
        "rows": point_diagnostics,
        "arc_diagnostics": arc_diagnostics,
        "branch_swap_applied": bool(selected_item[2]["label_option"] == 1),
    }


def _projection_values(values: Mapping[str, Any] | ParameterSet) -> dict[str, float]:
    if isinstance(values, ParameterSet):
        source = dict(values.resolve())
    elif isinstance(values, Mapping):
        source = dict(values)
    else:
        raise TypeError("values must be an ellipse mapping or ParameterSet")
    def scalar(value: Any) -> Any:
        return value.get("value", value.get("initial")) if isinstance(value, Mapping) else value

    if "axis_ratio" not in source and source.get("a") is not None and source.get("b") is not None:
        source["axis_ratio"] = float(scalar(source["b"])) / float(scalar(source["a"]))
    if "theta" not in source and source.get("theta_deg") is not None:
        source["theta"] = math.radians(float(scalar(source["theta_deg"])))
    source.setdefault("theta", 0.0)
    required = ("cx", "cy", "a", "axis_ratio", "theta")
    missing = [name for name in required if name not in source]
    if missing:
        raise ValueError("missing ellipse projection values: " + ", ".join(missing))
    normalized = {}
    for name in required:
        normalized[name] = float(scalar(source[name]))
    return normalized


def project_arc_points(
    records: Sequence[Mapping[str, Any]],
    values: Mapping[str, Any] | ParameterSet,
    *,
    reference_axis_deg: float = 0.0,
    branch_swap_applied: bool = False,
) -> dict[str, Any]:
    """Project labelled records with frozen support without refitting.

    The return envelope is source-order and JSON-safe: ``point_diagnostics``
    contains one row per input record, valid rows expose a bounded
    ``projection_t`` and projected q coordinates, and infeasible or malformed
    rows expose ``projection_valid=False``, missing projection coordinates, a
    finite ``support_violation_q`` when applicable, and an explicit
    ``projection_reason``/``excluded_reason``.  This is intended for held-out
    prediction diagnostics; it never enforces the two-branch fit requirement.
    """

    if isinstance(records, (str, bytes)) or not isinstance(records, Sequence):
        raise TypeError("records must be a sequence of point mappings")
    reference_axis = math.radians(float(reference_axis_deg))
    if not np.isfinite(reference_axis):
        raise ValueError("reference_axis_deg must be finite")
    projection_values = _projection_values(values)
    rows = list(records)
    (
        xy,
        source_labels,
        sides,
        _arc_ids,
        _sigmas,
        point_diagnostics,
        arc_records,
        parsed_rows,
    ) = _parse_points(rows)
    if xy.shape[0] == 0:
        for diagnostic in point_diagnostics:
            diagnostic.setdefault("projection_valid", False)
            diagnostic.setdefault("projection_reason", diagnostic.get("excluded_reason", "observed_support_unavailable"))
            diagnostic.setdefault("projection_t", None)
            diagnostic.setdefault("projected_qx", None)
            diagnostic.setdefault("projected_qy", None)
            diagnostic.setdefault("support_violation_q", None)
        return {
            "projection_version": "observed_arc_projection_v1",
            "values": projection_values,
            "reference_axis_deg": float(reference_axis_deg),
            "branch_swap_applied": bool(branch_swap_applied),
            "branch_label_mapping": {
                "fit_branch_to_observed": {
                    "0": 1 if branch_swap_applied else 0,
                    "1": 0 if branch_swap_applied else 1,
                }
            },
            "point_diagnostics": point_diagnostics,
            "points": point_diagnostics,
            "rows": point_diagnostics,
            "arc_diagnostics": [arc_records[key] for key in sorted(arc_records)],
            "n_input": len(rows),
            "n_valid": 0,
            "n_invalid": len(rows),
            "error": "no projectable observed arc points",
        }
    interval_specs = [
        {
            "manual_intervals": row.get("manual_intervals"),
            "rectangles": row.get("rectangles", ()),
            "support_status": row.get("support_status"),
        }
        for row in parsed_rows
    ]
    labels = 1 - source_labels if branch_swap_applied else source_labels
    projection = _symmetric_arc_projection(
        xy,
        projection_values,
        labels,
        sides,
        interval_specs,
        reference_axis,
        include_global_oracle=True,
    )
    signed_residuals = np.asarray(projection["signed_distance"], dtype=float)
    valid_original_indices = [
        index for index, diagnostic in enumerate(point_diagnostics) if diagnostic.get("used")
    ]
    _update_diagnostics(
        point_diagnostics,
        arc_records,
        valid_original_indices,
        projection,
        signed_residuals,
        labels,
        projection_values,
        reference_axis,
        reference_center=None,
    )
    for diagnostic in point_diagnostics:
        if diagnostic.get("excluded"):
            diagnostic.setdefault("projection_valid", False)
            diagnostic.setdefault("projection_reason", diagnostic.get("excluded_reason", "observed_support_unavailable"))
            diagnostic.setdefault("projection_t", None)
            diagnostic.setdefault("projected_qx", None)
            diagnostic.setdefault("projected_qy", None)
            diagnostic.setdefault("support_violation_q", None)
    valid_count = sum(bool(item.get("projection_valid")) for item in point_diagnostics)
    return {
        "projection_version": "observed_arc_projection_v1",
        "values": projection_values,
        "reference_axis_deg": float(reference_axis_deg),
        "branch_swap_applied": bool(branch_swap_applied),
        "branch_label_mapping": {
            "fit_branch_to_observed": {
                "0": 1 if branch_swap_applied else 0,
                "1": 0 if branch_swap_applied else 1,
            }
        },
        "point_diagnostics": point_diagnostics,
        "points": point_diagnostics,
        "rows": point_diagnostics,
        "arc_diagnostics": [arc_records[key] for key in sorted(arc_records)],
        "n_input": len(rows),
        "n_valid": int(valid_count),
        "n_invalid": int(len(rows) - valid_count),
    }


__all__ = ["fit_arc_ellipses", "project_arc_points"]
