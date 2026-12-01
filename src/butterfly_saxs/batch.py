"""Batch orchestration primitives for LamellarSAXS2D.

The batch layer deliberately knows very little about the scientific fitting
implementation.  A caller supplies an ``analyze_frame`` callable and gets a
stable, serialisable record for every input frame.  This keeps the UI, CLI and
in-situ workflows on the same seam and also makes it possible to test the
orchestration with a small fake analyser.
"""

from __future__ import annotations

import copy
import hashlib
import inspect
import json
import math
import os
import pickle
import re
import tempfile
import traceback as traceback_module
from collections import OrderedDict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, fields, is_dataclass
from datetime import datetime, timezone
from functools import wraps
from pathlib import Path
from typing import Any, Callable, Literal, ParamSpec, TypeVar

from .cancellation import AnalysisCancelled
from .csv_utils import read_csv_rows
from .file_identity import file_version as _input_file_version, stream_digest
from .settings import strict_int
from .path_utils import IMAGE_SUFFIXES, filter_supported_image_paths
from .serialization import json_safe as _canonical_json_safe


_NATURAL_PART = re.compile(r"(\d+)")
_MISSING = object()
_PATH_NAMES = {"source", "path", "file", "filename", "filepath", "input", "input_path"}
_CONFIG_NAMES = {"config", "analysis_config", "settings", "options"}
_INITIAL_NAMES = {
    "initial",
    "initial_parameters",
    "initial_result",
    "previous",
    "previous_result",
    "prior",
    "prior_result",
    "warm_start",
    "warm_start_result",
    "seed",
    "seed_result",
}
# Compatibility alias for callers that imported the old private registry.
_IMAGE_SUFFIXES = IMAGE_SUFFIXES


def _json_safe(value: Any) -> Any:
    """Return a JSON-compatible copy without losing nested scientific flags."""
    return _canonical_json_safe(value)


def _named_value(value: Any, name: str) -> Any:
    """Read one public result field without invoking mapping conversion."""

    if isinstance(value, Mapping):
        return value.get(name, _MISSING)
    try:
        return getattr(value, name)
    except (AttributeError, KeyError, TypeError):
        return _MISSING


def _checkpoint_safe(value: Any) -> Any:
    """Serialize restart state without embedding detector-sized arrays.

    A checkpoint is control state, not the scientific evidence archive.  Full
    image/model/residual/q-map arrays are written by :mod:`butterfly_saxs.export`;
    here they are represented by a small shape/dtype/range descriptor so an
    in-situ run cannot grow the checkpoint by several images per frame.
    """

    # Profiles restored from JSON (or compacted after publication) consist
    # mostly of plain scalar lists. Copy those leaves directly: repeating
    # recursive dispatch/array introspection for every historical scalar is
    # unnecessary. Containers are still copied on every snapshot, so later
    # callback/seed mutations remain visible; this is not an identity cache.
    if type(value) is list:
        return [
            (item if math.isfinite(item) else None) if type(item) is float
            else item if item is None or type(item) in (str, bool, int)
            else _checkpoint_safe(item)
            for item in value
        ]
    if type(value) is dict:
        return {str(key): _checkpoint_safe(item) for key, item in value.items()}
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Path):
        return str(value)
    shape = getattr(value, "shape", None)
    dtype = getattr(value, "dtype", None)
    if shape is not None and dtype is not None:
        summary: dict[str, Any] = {
            "array_omitted": True,
            "array_omission_reason": "detector_array_not_stored_in_checkpoint",
            "shape": [int(item) for item in shape],
            "dtype": str(dtype),
        }
        try:
            import numpy as np

            array = np.asarray(value)
            finite = array[np.isfinite(array)] if array.dtype.kind in "fciu" else np.asarray([])
            if finite.size:
                for name, scalar in (("min", np.min(finite)), ("max", np.max(finite))):
                    number = float(scalar)
                    summary[name] = number if math.isfinite(number) else None
        except Exception:  # pragma: no cover - optional diagnostics only
            pass
        return summary
    if isinstance(value, Mapping):
        return {str(key): _checkpoint_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_checkpoint_safe(item) for item in value]
    if is_dataclass(value):
        converted = {
            item.name: _checkpoint_safe(getattr(value, item.name))
            for item in fields(value)
        }
        # PipelineResult exposes the longitudinal parameters as a property,
        # not as a dataclass field.  Keep that property in the restart state
        # alongside the nested full2d parameters.
        parameters = _named_value(value, "parameters")
        if parameters is not _MISSING and "parameters" not in converted:
            converted["parameters"] = _checkpoint_safe(parameters)
        return converted
    # Prefer a public mapping method for result objects, but merge back public
    # restart/array attributes that a compact mapping may intentionally omit.
    for method_name in ("to_mapping", "to_dict", "as_dict"):
        method = getattr(value, method_name, None)
        if not callable(method):
            continue
        try:
            if method_name == "to_mapping":
                converted = method(include_arrays=False)
            else:
                converted = method(include_specs=True)
        except TypeError:
            try:
                converted = method()
            except Exception:  # pragma: no cover
                continue
        except Exception:  # pragma: no cover
            continue
        if converted is value:
            continue
        if isinstance(converted, Mapping):
            merged = dict(converted)
            parameters = _named_value(value, "parameters")
            if parameters is _MISSING:
                parameters = _named_value(value, "params")
            if parameters is not _MISSING and "parameters" not in merged:
                merged["parameters"] = parameters
            # Compact result mappings often contain only array summaries.  If
            # the original object exposes the payload, replace that summary
            # with the explicit omission descriptor generated above.
            for name in (
                "image",
                "qmap",
                "valid_mask",
                "model",
                "residual",
                "model_image",
                "residual_image",
                "full2d",
            ):
                original = _named_value(value, name)
                if original is not _MISSING:
                    merged[name] = original
            return _checkpoint_safe(merged)
    if hasattr(value, "__dict__"):
        return _checkpoint_safe(
            {key: item for key, item in vars(value).items() if not key.startswith("_")}
        )
    return repr(value)


def _canonical_json(value: Any) -> str:
    return json.dumps(
        _json_safe(value),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def _hash_json(value: Any) -> str:
    return hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()


_CONFIG_FILE_KEYS = frozenset(
    {
        "poni",
        "poni_path",
        "calibration",
        "calibration_path",
        "geometry",
        "geometry_path",
        "mask",
        "mask_path",
        "external_mask",
        "valid_mask",
        "valid_mask_path",
        "sigma",
        "sigma_path",
        "weights",
        "weights_path",
        "uncertainty",
        "uncertainty_path",
    }
)


def _file_content_fingerprint(value: Any) -> dict[str, Any] | None:
    """Return an auditable content identity for one configured file path."""

    if not isinstance(value, (str, os.PathLike, Path)):
        return None
    candidate = Path(value).expanduser()
    record: dict[str, Any] = {"path": _canonical_path(candidate), "exists": candidate.is_file()}
    if not candidate.is_file():
        record["sha256"] = None
        record["error"] = "missing_or_not_a_file"
        return record
    try:
        stat = candidate.stat()
        digest = hashlib.sha256()
        with candidate.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        record.update({"size": stat.st_size, "sha256": digest.hexdigest()})
    except OSError as exc:
        record.update({"sha256": None, "error": f"unreadable:{type(exc).__name__}"})
    return record


def _config_with_file_fingerprints(
    value: Any,
    *,
    key: str | None = None,
    require_content_hash: bool = False,
) -> Any:
    """Copy config while binding geometry/mask/uncertainty file contents."""

    return _config_with_file_fingerprints_cached(
        value,
        key=key,
        cache={},
        require_content_hash=require_content_hash,
    )


def _config_with_file_fingerprints_cached(
    value: Any,
    *,
    key: str | None = None,
    cache: dict[str, dict[str, Any] | None],
    require_content_hash: bool = False,
) -> Any:
    """Recursive implementation with one bounded digest per canonical path."""

    # Bind in-memory q maps/masks/weights by content as well as by shape.  A
    # compact descriptor avoids copying a 2.48 Mpx detector array into every
    # checkpoint while still making resume fail closed when its values change.
    geometry_fingerprint = getattr(value, "fingerprint", None)
    if (
        isinstance(geometry_fingerprint, str)
        and geometry_fingerprint
        and hasattr(value, "q_nm_inv")
    ):
        return {
            "geometry_maps": True,
            "fingerprint": geometry_fingerprint,
            "q_unit": getattr(value, "q_unit", None),
        }
    shape = getattr(value, "shape", None)
    dtype = getattr(value, "dtype", None)
    tobytes = getattr(value, "tobytes", None)
    if shape is not None and dtype is not None and callable(tobytes):
        try:
            raw = tobytes(order="C")
            digest = hashlib.sha256(raw).hexdigest()
            return {
                "array": True,
                "shape": [int(item) for item in shape],
                "dtype": str(dtype),
                "sha256": digest,
            }
        except Exception:  # pragma: no cover - unusual array proxy
            pass

    if key is not None and key.casefold() in _CONFIG_FILE_KEYS:
        candidate = value
        if isinstance(value, Mapping):
            candidate = value.get("path", value.get("file", value.get("source", value)))
        cache_key = _canonical_path(candidate) if isinstance(candidate, (str, os.PathLike, Path)) else None
        if cache_key is not None and cache_key in cache:
            fingerprint = cache[cache_key]
        else:
            fingerprint = _file_content_fingerprint(candidate)
            if cache_key is not None:
                cache[cache_key] = fingerprint
        candidate_is_file_path = (
            isinstance(candidate, (str, os.PathLike, Path))
            and str(candidate).strip().casefold() not in {"in-memory", "in_memory"}
        )
        if (
            require_content_hash
            and candidate_is_file_path
            and (fingerprint is None or fingerprint.get("sha256") is None)
        ):
            raise ValueError(
                "configured analysis file SHA-256 is unavailable; "
                f"refusing checkpoint/resume for {candidate!s}"
            )
        if fingerprint is not None:
            return {"value": _json_safe(value), "content": fingerprint}
    if isinstance(value, Mapping):
        return {
            str(name): _config_with_file_fingerprints_cached(
                item,
                key=str(name),
                cache=cache,
                require_content_hash=require_content_hash,
            )
            for name, item in value.items()
        }
    if is_dataclass(value):
        return _config_with_file_fingerprints_cached(
            {item.name: getattr(value, item.name) for item in fields(value)},
            cache=cache,
            require_content_hash=require_content_hash,
        )
    if isinstance(value, (list, tuple, set, frozenset)):
        return [
            _config_with_file_fingerprints_cached(
                item,
                cache=cache,
                require_content_hash=require_content_hash,
            )
            for item in value
        ]
    return _json_safe(value)


def _missing_config_files(value: Any, *, key: str | None = None) -> list[str]:
    """Find configured file paths that cannot be read at batch start."""

    if is_dataclass(value):
        return _missing_config_files(
            {item.name: getattr(value, item.name) for item in fields(value)}
        )
    if key is not None and key.casefold() in _CONFIG_FILE_KEYS:
        candidate = value
        if isinstance(value, Mapping):
            candidate = value.get("path", value.get("file", value.get("source", value)))
        if isinstance(candidate, (str, os.PathLike, Path)):
            path = Path(candidate).expanduser()
            if str(path).strip().casefold() in {"in-memory", "in_memory"}:
                return []
            if not path.is_file():
                return [str(path)]
        return []
    if isinstance(value, Mapping):
        missing: list[str] = []
        for name, item in value.items():
            missing.extend(_missing_config_files(item, key=str(name)))
        return missing
    if isinstance(value, (list, tuple, set, frozenset)):
        missing: list[str] = []
        for item in value:
            missing.extend(_missing_config_files(item))
        return missing
    return []


def _resolve_config_paths(value: Any, *, base_dir: Path | None = None, key: str | None = None) -> Any:
    """Resolve direct mapping file controls before validation/fingerprinting."""

    if is_dataclass(value):
        return value
    if isinstance(value, Mapping):
        local_base = base_dir
        declared = value.get("base_dir")
        if declared is not None and isinstance(declared, (str, os.PathLike, Path)):
            candidate = Path(declared).expanduser()
            local_base = candidate if candidate.is_absolute() else Path.cwd() / candidate
            local_base = local_base.resolve(strict=False)
        return {
            str(name): _resolve_config_paths(
                item,
                base_dir=local_base,
                key=str(name),
            )
            for name, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        converted = [
            _resolve_config_paths(item, base_dir=base_dir, key=key)
            for item in value
        ]
        return type(value)(converted)
    if (
        key is not None
        and key.casefold() in _CONFIG_FILE_KEYS
        and base_dir is not None
        and isinstance(value, (str, os.PathLike, Path))
        and str(value).strip().casefold() not in {"in-memory", "in_memory"}
    ):
        path = Path(value).expanduser()
        if not path.is_absolute():
            return os.fspath((base_dir / path).resolve(strict=False))
    return value


def natural_sort_key(value: str | os.PathLike[str]) -> tuple[Any, ...]:
    """Build a case-insensitive natural-sort key (``frame2`` before ``frame10``)."""

    text = str(value)
    parts: list[tuple[int, Any]] = []
    for part in _NATURAL_PART.split(text):
        if not part:
            continue
        if part.isdigit():
            parts.append((0, int(part)))
        else:
            parts.append((1, part.casefold()))
    return tuple(parts)


def _canonical_path(value: str | os.PathLike[str] | Path) -> str:
    """Return a stable, case-normalised path for identity/fingerprint use."""

    try:
        path = Path(value).expanduser().resolve(strict=False)
    except (OSError, RuntimeError):
        path = Path(os.path.abspath(os.fspath(value)))
    return os.path.normcase(path.as_posix()).replace("\\", "/")


def _coerce_order(value: Any | None) -> int | float | None:
    """Convert an input order to a finite numeric value at the boundary."""

    if value is None:
        return None
    if isinstance(value, str) and not value.strip():
        return None
    if isinstance(value, bool):
        raise ValueError("order must be a finite number")
    try:
        numeric = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("order must be a finite number") from exc
    if not math.isfinite(numeric):
        raise ValueError("order must be a finite number")
    if numeric.is_integer():
        return int(numeric)
    return numeric


def _as_ref(value: Any, *, order: int | float | None = None) -> "FrameRef":
    if isinstance(value, FrameRef):
        if order is None or value.order is not None:
            return value
        return FrameRef(
            value.path,
            time=value.time,
            frame_id=value.frame_id,
            metadata=value.metadata,
            order=order,
            source=value.source,
            dataset=value.dataset,
            frame=value.frame,
        )
    if isinstance(value, Mapping):
        path = value.get("path")
        if path is None:
            path = value.get("input_path", value.get("file", value.get("filename")))
        if path is None:
            raise ValueError("manifest frame entry is missing path")
        known = {
            "path",
            "input_path",
            "file",
            "filename",
            "time",
            "timestamp",
            "frame_id",
            "id",
            "metadata",
            "order",
            "source",
            "dataset",
            "dataset_id",
            "dataset_name",
            "frame",
            "frame_index",
        }
        metadata = dict(value.get("metadata") or {})
        metadata.update({str(k): v for k, v in value.items() if k not in known})
        entry_order = value.get("order", order)
        return FrameRef(
            path,
            time=value.get("time", value.get("timestamp")),
            frame_id=value.get("frame_id", value.get("id")),
            metadata=metadata,
            order=entry_order,
            source=value.get("source"),
            dataset=value.get("dataset", value.get("dataset_id", value.get("dataset_name"))),
            frame=value.get("frame", value.get("frame_index")),
        )
    return FrameRef(value, order=order)


@dataclass(frozen=True, init=False)
class FrameRef:
    """Reference to one detector frame and its optional acquisition metadata."""

    path: Path | str
    time: float | int | str | None = None
    frame_id: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)
    order: int | float | None = None
    source: str | None = None
    dataset: str | None = None
    frame: int | None = None

    def __init__(
        self,
        path: Path | str | None = None,
        time: float | int | str | None = None,
        frame_id: str | None = None,
        metadata: Mapping[str, Any] | None = None,
        order: int | float | str | None = None,
        source: str | None = None,
        dataset: str | None = None,
        frame: int | None = None,
        *,
        input_path: Path | str | None = None,
        timestamp: float | int | str | None = None,
        id: str | None = None,
        index: int | None = None,
        frame_index: int | None = None,
    ) -> None:
        """Create a frame reference, accepting common timestamp/index aliases."""

        if path is None:
            path = input_path
        if path is None:
            raise TypeError("FrameRef requires path or input_path")
        if time is None:
            time = timestamp
        if frame_id is None:
            frame_id = id
        if order is None:
            order = index
        order = _coerce_order(order)
        if frame is None:
            frame = frame_index
        if frame is not None:
            if isinstance(frame, bool):
                raise ValueError("frame selector must be a non-negative integer")
            try:
                numeric_frame = int(frame)
                numeric_value = float(frame)
            except (TypeError, ValueError) as exc:
                raise ValueError("frame selector must be a non-negative integer") from exc
            if not math.isfinite(numeric_value) or numeric_value != numeric_frame:
                raise ValueError("frame selector must be a non-negative integer")
            frame = numeric_frame
            if frame < 0:
                raise ValueError("frame selector must be a non-negative integer")
        object.__setattr__(self, "path", Path(path).expanduser())
        object.__setattr__(self, "time", time)
        object.__setattr__(
            self,
            "frame_id",
            frame_id if frame_id is not None else Path(path).stem,
        )
        object.__setattr__(self, "metadata", dict(metadata or {}))
        object.__setattr__(self, "order", order)
        object.__setattr__(self, "source", source)
        object.__setattr__(self, "dataset", dataset)
        object.__setattr__(self, "frame", frame)

    def __post_init__(self) -> None:
        object.__setattr__(self, "path", Path(self.path).expanduser())
        if self.frame_id is None:
            object.__setattr__(self, "frame_id", self.path.stem)
        object.__setattr__(self, "metadata", dict(self.metadata or {}))

    @property
    def input_path(self) -> Path:
        return self.path

    @property
    def timestamp(self) -> float | int | str | None:
        return self.time

    @property
    def id(self) -> str:
        return str(self.frame_id)

    @property
    def index(self) -> int | float | None:
        return self.order

    @property
    def frame_selector(self) -> int | str | None:
        """Return the selector understood by the service for this frame."""

        value = self.frame
        if value is None:
            for name in ("frame", "frame_index"):
                candidate = self.metadata.get(name)
                if candidate is not None:
                    value = candidate
                    break
        if value is None or (isinstance(value, str) and not value.strip()):
            return None
        try:
            numeric = int(value)
            numeric_value = float(value)
        except (TypeError, ValueError):
            # The service will report malformed metadata when it is used; keep
            # its raw identity here rather than collapsing two requests.
            return str(value)
        if not math.isfinite(numeric_value) or numeric_value != numeric:
            return str(value)
        return numeric

    @property
    def dataset_id(self) -> str:
        value = self.dataset
        if value is None:
            for name in ("dataset", "dataset_id", "dataset_name"):
                candidate = self.metadata.get(name)
                if candidate is not None:
                    value = candidate
                    break
        return "" if value is None else str(value)

    @property
    def key(self) -> str:
        return _canonical_json(
            {
                "path": _canonical_path(self.path),
                "frame": self.frame_selector,
                "frame_id": self.id,
                "dataset": self.dataset_id,
            }
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": str(self.path),
            "frame_id": self.frame_id,
            "time": self.time,
            "metadata": _json_safe(self.metadata),
            "order": self.order,
            "source": self.source,
            "dataset": self.dataset,
            "frame": self.frame,
        }


def _inherit_manifest_time_unit(rows: Sequence[Any], time_unit: Any) -> list[Any]:
    """Copy a root acquisition-time unit onto entries that do not define one."""

    if time_unit is None or not str(time_unit).strip():
        return list(rows)
    inherited: list[Any] = []
    for row in rows:
        if isinstance(row, FrameRef):
            metadata = dict(row.metadata or {})
            if "time_unit" in metadata and metadata["time_unit"] is not None:
                inherited.append(row)
                continue
            metadata["time_unit"] = time_unit
            inherited.append(
                FrameRef(
                    row.path,
                    time=row.time,
                    frame_id=row.frame_id,
                    metadata=metadata,
                    order=row.order,
                    source=row.source,
                    dataset=row.dataset,
                    frame=row.frame,
                )
            )
            continue
        if isinstance(row, Mapping):
            entry = dict(row)
            metadata_value = entry.get("metadata")
            if metadata_value is not None and not isinstance(metadata_value, Mapping):
                inherited.append(row)
                continue
            metadata = dict(metadata_value or {})
            if (entry.get("time_unit") is not None
                    or ("time_unit" in metadata and metadata["time_unit"] is not None)):
                inherited.append(row)
                continue
            metadata["time_unit"] = time_unit
            entry["metadata"] = metadata
            inherited.append(entry)
            continue
        if isinstance(row, (str, os.PathLike)):
            inherited.append({"path": os.fspath(row), "metadata": {"time_unit": time_unit}})
            continue
        inherited.append(row)
    return inherited


def _manifest_rows(manifest: Any) -> list[Any]:
    if manifest is None:
        return []
    if isinstance(manifest, (str, os.PathLike)):
        path = Path(manifest)
        if path.suffix.casefold() == ".csv":
            with path.open("r", encoding="utf-8-sig", newline="") as handle:
                loaded_manifest: Any = read_csv_rows(handle)
        else:
            with path.open("r", encoding="utf-8-sig") as handle:
                loaded_manifest = json.load(handle)
        rows = _manifest_rows(loaded_manifest)
        resolved_rows: list[Any] = []
        for row in rows:
            if not isinstance(row, Mapping):
                resolved_rows.append(row)
                continue
            resolved = dict(row)
            for key in ("path", "input_path", "file", "filename"):
                candidate = resolved.get(key)
                if candidate is None or not isinstance(candidate, (str, os.PathLike)):
                    continue
                candidate_path = Path(candidate)
                if not candidate_path.is_absolute():
                    resolved[key] = os.fspath(path.parent / candidate_path)
                break
            resolved_rows.append(resolved)
        return resolved_rows
    if isinstance(manifest, Mapping):
        common_time_unit = manifest.get("time_unit")
        metadata = manifest.get("metadata")
        if (common_time_unit is None or not str(common_time_unit).strip()) and isinstance(metadata, Mapping):
            common_time_unit = metadata.get("time_unit")
        for key in ("frames", "frame_manifest", "manifest", "data", "items"):
            if key in manifest and isinstance(manifest[key], Sequence) and not isinstance(
                manifest[key], (str, bytes)
            ):
                return _inherit_manifest_time_unit(manifest[key], common_time_unit)
        # A mapping from filename to metadata is a convenient manifest form.
        rows: list[dict[str, Any]] = []
        for path, metadata in manifest.items():
            if isinstance(metadata, Mapping):
                row = dict(metadata)
            else:
                row = {"time": metadata}
            row.setdefault("path", path)
            rows.append(row)
        return rows
    if isinstance(manifest, Sequence) and not isinstance(manifest, (str, bytes)):
        return list(manifest)
    raise TypeError("manifest must be a path, mapping, or sequence")


def _expand_inputs(inputs: Any) -> list[Any]:
    if isinstance(inputs, (str, os.PathLike, Path)):
        path = Path(inputs)
        if path.is_dir():
            return filter_supported_image_paths(path.iterdir())
        # A wildcard is useful for CLI callers; a literal missing path is kept
        # so a loader/analyser can report the failure per frame.
        if any(char in str(path) for char in "*?["):
            return filter_supported_image_paths(path.parent.glob(path.name))
        return [path]
    paths: list[Any] = []
    for item in inputs or []:
        if isinstance(item, (str, os.PathLike, Path)):
            paths.append(Path(item))
        elif isinstance(item, FrameRef):
            paths.append(item)
        elif isinstance(item, Mapping):
            paths.append(_as_ref(item))
        else:
            raise TypeError(f"unsupported frame input: {type(item)!r}")
    return paths


def select_frame_refs(
    refs: Sequence[FrameRef],
    *,
    series: str | None = None,
    start: int | None = None,
    stop: int | None = None,
    stride: int = 1,
) -> list[FrameRef]:
    """Apply explicit series and inclusive sequence-range selection.

    ``start``/``stop`` index the already naturally ordered manifest sequence;
    the stop value is inclusive so ``--range 60:120:2`` includes frame 120.
    A manifest's container ``frame`` selector is left untouched.  This keeps
    sequence selection independent from selecting a page inside a TIFF/HDF5
    container.
    """

    step = strict_int(stride, "stride", minimum=1)
    selected = list(refs)
    if series is not None and str(series).strip():
        wanted = str(series).strip().casefold()

        def matches(ref: FrameRef) -> bool:
            values = [
                ref.source,
                ref.metadata.get("series"),
                ref.metadata.get("series_id"),
                ref.metadata.get("group"),
                ref.metadata.get("sample"),
                ref.frame_id,
            ]
            return any(value is not None and str(value).strip().casefold() == wanted for value in values)

        selected = [ref for ref in selected if matches(ref)]
        if not selected:
            raise ValueError(f"series selection matched no frames: {series!r}")
    if start is None:
        start_value = 0
    else:
        start_value = strict_int(start, "start", minimum=0)
    if start_value < 0:
        raise ValueError("start must be >= 0")
    if stop is None:
        stop_value = len(selected) - 1
    else:
        stop_value = strict_int(stop, "stop", minimum=0)
    if stop_value < start_value:
        raise ValueError("stop must be >= start")
    result = selected[start_value : stop_value + 1 : step]
    if (start is not None or stop is not None) and not result:
        raise ValueError(
            f"frame selection matched no frames (start={start_value}, stop={stop_value}, available={len(selected)})"
        )
    return result


def parse_frame_range(value: Any) -> tuple[int, int, int]:
    """Parse ``START:STOP[:STEP]`` with an inclusive stop bound."""

    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        pieces = list(value)
    else:
        pieces = str(value).replace("-", ":").split(":")
    if len(pieces) not in {2, 3}:
        raise ValueError("frame range must be START:STOP[:STEP]")
    try:
        start = strict_int(pieces[0], "range start", minimum=0)
        stop = strict_int(pieces[1], "range stop", minimum=0)
        step = strict_int(pieces[2], "range step", minimum=1) if len(pieces) == 3 else 1
    except ValueError as exc:
        raise ValueError("frame range must be START:STOP[:STEP]") from exc
    if start < 0 or stop < start or step <= 0:
        raise ValueError("frame range requires 0 <= start <= stop and step > 0")
    return start, stop, step


def build_frame_refs(
    inputs: Iterable[Any] | Any,
    manifest: Any = None,
    *,
    allow_mixed_series: bool = False,
) -> list[FrameRef]:
    """Resolve frames using manifest order/time, otherwise natural filename order.

    A manifest is authoritative: entries in it are returned in explicit
    ``order`` order when supplied, otherwise by numeric ``time`` when present,
    and otherwise in manifest order.  Without a manifest paths use natural
    sorting.  This policy prevents lexical ordering from silently scrambling
    in-situ kinetics while retaining the convenient ``frame2``/``frame10``
    behaviour for directory scans.
    """

    rows = _manifest_rows(manifest)
    if manifest is not None and not rows:
        raise ValueError("explicit manifest contains no frame entries")
    if rows:
        # Track whether each row explicitly supplied an ``order`` value so rows
        # without an explicit order always sort after explicitly ordered rows in
        # their original manifest order (instead of colliding via row index).
        indexed_refs: list[tuple[int, bool, FrameRef]] = []
        for index, row in enumerate(rows):
            row_has_order = (
                (
                    isinstance(row, Mapping)
                    and row.get("order") is not None
                    and not (
                        isinstance(row.get("order"), str)
                        and not str(row.get("order")).strip()
                    )
                )
                or (isinstance(row, FrameRef) and row.order is not None)
            )
            indexed_refs.append((index, row_has_order, _as_ref(row, order=index)))

        has_explicit_order = any(has_ord for _, has_ord, _ in indexed_refs)
        has_time = any(item.time is not None for _, _, item in indexed_refs)
        if has_explicit_order:
            indexed_refs.sort(
                key=lambda entry: (
                    not entry[1],
                    entry[2].order if entry[1] and entry[2].order is not None else entry[0],
                    entry[0],
                )
            )
        elif has_time:
            def time_key(entry: tuple[int, bool, FrameRef]) -> tuple[int, float, int]:
                idx, _has_ord, item = entry
                try:
                    numeric = float(item.time)  # type: ignore[arg-type]
                    if math.isfinite(numeric):
                        return (0, numeric, idx)
                except (TypeError, ValueError):
                    pass
                return (1, float("inf"), idx)

            indexed_refs.sort(key=time_key)
        refs = [item for _, _, item in indexed_refs]
        if not allow_mixed_series:
            declared = {
                str(value).strip().casefold()
                for ref in refs
                for value in (
                    ref.source,
                    ref.metadata.get("series"),
                    ref.metadata.get("series_id"),
                )
                if value is not None and str(value).strip()
            }
            if len(declared) > 1:
                raise ValueError(
                    "manifest contains multiple declared series; select one with series= or "
                    "set allow_mixed_series=True for an explicitly independent run"
                )
        return refs

    refs: list[FrameRef] = []
    for item in (inputs if isinstance(inputs, Sequence) and not isinstance(inputs, (str, bytes, Path)) else _expand_inputs(inputs)):
        # Source-list position is not part of natural ordering or resume
        # identity; preserving it would make an equivalent reordered input
        # list produce a spurious checkpoint hash mismatch.
        refs.append(_as_ref(item))
    refs.sort(key=lambda item: natural_sort_key(item.path.name))
    return refs


def _reject_duplicate_selector_identities(refs: Sequence[FrameRef]) -> None:
    seen: dict[str, int] = {}
    for index, ref in enumerate(refs):
        if ref.key in seen:
            previous = seen[ref.key]
            raise ValueError(
                "duplicate frame selector identity at entries "
                f"{previous} and {index}: {ref.key}"
            )
        seen[ref.key] = index


# Public aliases used by the CLI and by older prototype notebooks.
make_frame_refs = build_frame_refs
resolve_frame_refs = build_frame_refs
discover_frames = build_frame_refs


def _is_cancelled(cancel_event: Any) -> bool:
    """Return True when a batch cancel Event, flag, or callback is set."""

    if cancel_event is None:
        return False
    if callable(cancel_event):
        return bool(cancel_event())
    checker = getattr(cancel_event, "is_set", None)
    if callable(checker):
        return bool(checker())
    return bool(getattr(cancel_event, "cancelled", False))


def input_fingerprint(
    refs: Iterable[FrameRef],
    *,
    progress: Callable[[Mapping[str, Any]], Any] | None = None,
    cancel_event: Any = None,
    require_content_hash: bool = False,
) -> str:
    """SHA-256 identity of every selected frame file.

    Optional ``progress`` receives ``{phase, completed, total}`` before each
    file so a long in-situ series is not silent while hashing.  ``cancel_event``
    is checked between files and between 1 MiB chunks.
    Multiple selectors of an unchanged container share one streamed digest
    within this call. Every new call (including resume) reads content afresh.
    """

    items = list(refs)
    records: list[dict[str, Any]] = []
    unavailable: list[str] = []
    total = len(items)
    file_digests: dict[tuple[Any, ...], str] = {}

    def check_cancel() -> None:
        if _is_cancelled(cancel_event):
            raise AnalysisCancelled("batch cancelled while hashing inputs")

    def read_digest(path: Path) -> str:
        with path.open("rb") as handle:
            return stream_digest(handle, check_cancel=check_cancel)[1]

    for index, ref in enumerate(items):
        if _is_cancelled(cancel_event):
            raise AnalysisCancelled("batch cancelled while hashing inputs")
        if progress is not None:
            progress(
                {
                    "phase": "input_fingerprint",
                    "completed": index,
                    "total": total,
                }
            )
        if _is_cancelled(cancel_event):
            raise AnalysisCancelled("batch cancelled while hashing inputs")
        path = Path(ref.path)
        canonical_path = _canonical_path(path)
        stat: dict[str, Any] = {"exists": path.exists()}
        if stat["exists"]:
            try:
                info = path.stat()
                stat.update({"size": info.st_size, "mtime_ns": info.st_mtime_ns})
                file_version = _input_file_version(path, info)
                version = (canonical_path, *file_version)
                content_digest = file_digests.get(version) if file_version[-1] is not None else None
                if content_digest is None:
                    content_digest = read_digest(path)
                    after = _input_file_version(path, path.stat())
                    cacheable = file_version[-1] is not None and after[-1] is not None
                    if not cacheable:
                        # Without a write-sensitive token the first digest
                        # alone cannot prove that content stayed stable.
                        check_cancel()
                        if read_digest(path) != content_digest:
                            raise ValueError(f"input changed while hashing; retry with stable inputs: {path}")
                        after = _input_file_version(path, path.stat())
                    if (
                        after[:-1] != file_version[:-1]
                        or (
                            after[-1] is not None and file_version[-1] is not None
                            and after[-1] != file_version[-1]
                        )
                    ):
                        raise ValueError(f"input changed while hashing; retry with stable inputs: {path}")
                    if cacheable:
                        file_digests[version] = content_digest
                stat.update(
                    {
                        "content_hash_algorithm": "sha256",
                        "content_sha256": content_digest,
                    }
                )
            except AnalysisCancelled:
                raise
            except OSError:
                # Keep the stat identity when content access is unavailable;
                # the explicit marker makes the reduced guarantee auditable.
                stat["content_hash_algorithm"] = "sha256"
                stat["content_sha256"] = None
                stat["content_hash_unavailable"] = True
        else:
            stat.update(
                {
                    "content_hash_algorithm": "sha256",
                    "content_sha256": None,
                    "content_hash_unavailable": True,
                }
            )
        if require_content_hash and stat.get("content_sha256") is None:
            unavailable.append(str(path))
        ref_record = ref.to_dict()
        ref_record["path"] = canonical_path
        records.append({"ref": ref_record, "file": stat})
    if progress is not None:
        progress(
            {
                "phase": "input_fingerprint",
                "completed": total,
                "total": total,
            }
        )
    if unavailable:
        raise ValueError(
            "input content SHA-256 is unavailable; refusing checkpoint/resume for: "
            + ", ".join(unavailable[:5])
        )
    return _hash_json(records)


def config_fingerprint(
    config: Any = None,
    *,
    mode: str = "independent",
    require_content_hash: bool = False,
) -> str:
    return _hash_json(
        {
            "mode": mode,
            "config": _config_with_file_fingerprints(
                config,
                require_content_hash=require_content_hash,
            ),
        }
    )


_QUALITY_FAILURE_STATUSES = {
    "error",
    "fail",
    "failed",
    "failure",
    "invalid",
    "insufficient_data",
}
_QUALITY_FAILURE_FLAG_PREFIXES = (
    "intensity_fit_failed:",
    "analysis_validation_failed:",
)
_EMPTY_OBSERVATION_FLAGS = {"no_observed"}


def _is_explicit_false(value: Any) -> bool:
    if isinstance(value, bool):
        return value is False
    # Avoid importing numpy solely for a scalar bool while still handling
    # numpy.bool_(False) returned by scientific result objects.
    if type(value).__name__ == "bool_":
        try:
            return not bool(value)
        except Exception:  # pragma: no cover - unusual scalar proxy
            return False
    return False


def _is_failure_status(value: Any) -> bool:
    return isinstance(value, str) and value.strip().casefold() in _QUALITY_FAILURE_STATUSES


def _quality_failure_flag(value: Any) -> str | None:
    """Return the first explicit batch-failing flag in a flag container."""

    if isinstance(value, str):
        flag = value.strip()
        if flag.casefold() in _EMPTY_OBSERVATION_FLAGS:
            return flag
        if any(flag.startswith(prefix) for prefix in _QUALITY_FAILURE_FLAG_PREFIXES):
            return flag
        return None
    if isinstance(value, Mapping):
        for key, item in value.items():
            key_text = str(key).strip()
            if key_text.casefold() in _EMPTY_OBSERVATION_FLAGS and item is True:
                return key_text
            if key_text in {prefix.rstrip(":") for prefix in _QUALITY_FAILURE_FLAG_PREFIXES}:
                if item is True:
                    return key_text
                if isinstance(item, str) and item.strip():
                    return f"{key_text}:{item.strip()}"
            failure = _quality_failure_flag(item)
            if failure is not None:
                return failure
        return None
    if isinstance(value, (list, tuple, set, frozenset)):
        for item in value:
            failure = _quality_failure_flag(item)
            if failure is not None:
                return failure
    return None


def _observed_array_failure(name: str, observed: Any) -> str | None:
    """Reject empty/all-NaN observed arrays, including compact checkpoints."""

    # ``_checkpoint_safe`` replaces arrays with a shape/dtype/range summary.
    # Keep enough information in that summary to reject a legacy checkpoint
    # that mislabeled an empty or all-NaN observed array as successful.
    if isinstance(observed, Mapping) and observed.get("array_omitted") is True:
        shape = observed.get("shape")
        if isinstance(shape, (list, tuple)):
            try:
                if any(int(dimension) == 0 for dimension in shape):
                    return f"{name}.observed.size=0"
            except (TypeError, ValueError, OverflowError):
                pass
        dtype = observed.get("dtype")
        if isinstance(dtype, str) and "min" not in observed and "max" not in observed:
            try:
                import numpy as np

                if np.dtype(dtype).kind in "fc":
                    return f"{name}.observed.all_nan"
            except (TypeError, ValueError):
                pass

    size = getattr(observed, "size", _MISSING)
    if size is _MISSING:
        return None
    try:
        if int(size) == 0:
            return f"{name}.observed.size=0"
    except (TypeError, ValueError, OverflowError):
        return None

    try:
        import numpy as np

        array = np.asarray(observed)
        if array.dtype.kind in "fc" and bool(np.isnan(array).all()):
            return f"{name}.observed.all_nan"
    except (ImportError, TypeError, ValueError):
        # The batch layer stays import-light when numpy is unavailable or a
        # third-party array proxy does not support numpy's NaN predicate.
        pass
    return None


def _empty_observation_failure(name: str, result: Any) -> str | None:
    """Return explicit empty-observation signals from one result stage."""

    for field_name in ("ndata", "n_data"):
        value = _named_value(result, field_name)
        if value is _MISSING or value is None or isinstance(value, bool):
            continue
        try:
            numeric_value = float(value)
        except (TypeError, ValueError):
            continue
        if math.isfinite(numeric_value) and numeric_value == 0:
            return f"{name}.{field_name}=0"
    observed = _named_value(result, "observed")
    if observed is _MISSING:
        return None
    if observed is None:
        return f"{name}.observed=None"
    return _observed_array_failure(name, observed)


def _nested_quality_failure(name: str, result: Any) -> str | None:
    """Check one named result stage for explicit failure signals."""

    if result is _MISSING or result is None:
        return None
    success = _named_value(result, "success")
    if _is_explicit_false(success):
        return f"{name}.success=False"
    status = _named_value(result, "status")
    if _is_failure_status(status):
        return f"{name}.status={status}"
    quality_status = _named_value(result, "quality_status")
    if _is_failure_status(quality_status) or (
        isinstance(quality_status, str) and quality_status.strip().casefold() == "fail"
    ):
        return f"{name}.quality_status={quality_status}"
    quality = _named_value(result, "quality")
    nested_quality_status = _named_value(quality, "status")
    if _is_failure_status(nested_quality_status) or (
        isinstance(nested_quality_status, str)
        and nested_quality_status.strip().casefold() == "fail"
    ):
        return f"{name}.quality.status={nested_quality_status}"
    flag = _quality_failure_flag(_named_value(result, "flags"))
    if flag is not None:
        return f"{name}.flags={flag}"
    empty_observation = _empty_observation_failure(name, result)
    if empty_observation is not None:
        return empty_observation
    return None


_BUTTERFLY_WARM_PARAMETER_NAMES = ("a", "b", "axis_ratio", "theta_deg")


def _butterfly_payload(result: Any) -> Any:
    """Return a new-method payload from either wrapped or root result shapes."""

    explicit_nested: list[Any] = []
    nested = _named_value(result, "butterfly")
    if nested is not _MISSING and nested is not None:
        explicit_nested.append(nested)
    observables = _named_value(result, "observables")
    nested = _named_value(observables, "butterfly")
    if nested is not _MISSING and nested is not None:
        explicit_nested.append(nested)
    # A public ``butterfly`` field is itself the new-method discriminator,
    # even when a lightweight adapter omits method/settings metadata.
    for candidate in explicit_nested:
        if isinstance(candidate, Mapping) or hasattr(candidate, "__dict__"):
            return candidate
    candidates = [result]
    seen: set[int] = set()
    for candidate in candidates:
        if candidate is None or id(candidate) in seen:
            continue
        seen.add(id(candidate))
        settings = _named_value(candidate, "settings")
        stage = _named_value(settings, "stage")
        method_version = _named_value(candidate, "method_version")
        points = _named_value(candidate, "points")
        candidate_fit = _named_value(candidate, "candidate_fit")
        if (
            isinstance(stage, str)
            and stage.strip().casefold() in {"trace", "evaluate"}
        ) or (
            isinstance(method_version, str)
            and method_version.startswith("butterfly-")
        ) or (
            isinstance(points, (list, tuple))
            and candidate_fit is not _MISSING
        ):
            return candidate
    return None


def _numeric_butterfly_seed(payload: Any) -> dict[str, float] | None:
    """Validate the explicit geometry candidate used by a new-method seed."""

    if _named_value(payload, "warm_start_eligible") is not True:
        return None
    candidate = _named_value(payload, "candidate_fit")
    if candidate is _MISSING or candidate is None:
        candidate = payload
    parameters = _named_value(candidate, "parameters")
    if parameters is _MISSING or not isinstance(parameters, Mapping):
        parameters = _named_value(candidate, "parameter_values")
    if not isinstance(parameters, Mapping) and isinstance(candidate, Mapping):
        # Lightweight adapters may expose the public candidate fields directly
        # instead of repeating a nested ``parameters`` mapping.
        parameters = candidate
    if not isinstance(parameters, Mapping):
        return None
    seed: dict[str, float] = {}
    for name in _BUTTERFLY_WARM_PARAMETER_NAMES:
        value = parameters.get(name, _MISSING)
        if value is _MISSING or isinstance(value, bool):
            return None
        try:
            numeric = float(value)
        except (TypeError, ValueError):
            return None
        if not math.isfinite(numeric):
            return None
        seed[name] = numeric
    for name in ("center_qx", "center_qy"):
        value = parameters.get(name, _MISSING)
        if value is _MISSING or isinstance(value, bool):
            continue
        try:
            numeric = float(value)
        except (TypeError, ValueError):
            continue
        if math.isfinite(numeric):
            seed[name] = numeric
    return seed


def _quality_failure_reason(result: Any) -> str | None:
    """Return an explicit result failure, without inventing numeric cutoffs."""

    if result is None:
        return "result=None"
    quality_status = _named_value(result, "quality_status")
    if _is_failure_status(quality_status):
        return f"quality_status={quality_status}"
    quality = _named_value(result, "quality")
    nested_quality_status = _named_value(quality, "status")
    if _is_failure_status(nested_quality_status):
        return f"quality.status={nested_quality_status}"
    butterfly = _butterfly_payload(result)
    if butterfly is None:
        butterfly = _named_value(result, "butterfly")
    recipe = _named_value(butterfly, "settings")
    if _named_value(recipe, "stage") == "trace":
        points = _named_value(butterfly, "points")
        if isinstance(points, (list, tuple)) and any(
            _named_value(point, "accepted") is True for point in points
        ):
            # An explicitly requested trace has no ellipse optimizer result.
            # It is usable for correction, never as a quantitative warm start.
            return None
        return "butterfly.trace has no supported observed points"
    if butterfly is not None:
        candidate_failure = _nested_quality_failure(
            "butterfly.candidate_fit", _named_value(butterfly, "candidate_fit")
        )
        if candidate_failure is not None:
            return candidate_failure
    success = _named_value(result, "success")
    if _is_explicit_false(success):
        return "success=False"
    status = _named_value(result, "status")
    if _is_failure_status(status):
        return f"status={status}"

    for name in ("metrics", "ellipse_fit", "full2d"):
        failure = _nested_quality_failure(name, _named_value(result, name))
        if failure is not None:
            return failure
    flag = _quality_failure_flag(_named_value(result, "flags"))
    if flag is not None:
        return f"flags={flag}"
    empty_observation = _empty_observation_failure("result", result)
    if empty_observation is not None:
        return empty_observation
    return None


def _quality_warning_reason(result: Any) -> str | None:
    """Report a completed WARN without reclassifying its frame as failed."""

    for name, value in (
        ("quality_status", _named_value(result, "quality_status")),
        ("quality.status", _named_value(_named_value(result, "quality"), "status")),
    ):
        if isinstance(value, str) and value.strip().casefold() == "warn":
            return f"{name}=WARN"
    butterfly = _butterfly_payload(result)
    quality = _named_value(butterfly, "quality")
    for name in ("status", "engineering_status"):
        value = _named_value(quality, name)
        if isinstance(value, str) and value.strip().casefold() == "warn":
            return f"butterfly.quality.{name}=WARN"
    return None


def _finite_value(value: Any) -> bool:
    """Return whether one scalar is a finite, non-boolean estimate."""

    if value is None or isinstance(value, bool):
        return False
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError, OverflowError):
        return False


def _has_parameter_estimate(value: Any) -> bool:
    """Inspect parameter containers for an estimate, excluding uncertainty-only fields."""

    if isinstance(value, Mapping):
        for name, spec in value.items():
            if str(name).casefold() in {
                "stderr", "uncertainty", "sigma", "error", "std", "fixed", "unit",
                "flags", "bound_flags", "vary", "expr", "status", "success",
                "ndata", "n_data", "nfev", "sampled_n", "min", "max", "mean",
                "median", "rmse", "weighted_rmse", "sample_rmse", "condition",
                "condition_number", "confidence", "confidence_level", "reason",
            }:
                continue
            if _finite_value(spec):
                return True
            if isinstance(spec, Mapping):
                for candidate_name in ("candidate_value", "value", "estimate", "val"):
                    if candidate_name in spec and _finite_value(spec[candidate_name]):
                        return True
                if _has_parameter_estimate(spec):
                    return True
        return False
    if isinstance(value, (list, tuple)):
        return any(_has_parameter_estimate(item) for item in value)
    candidate = _named_value(value, "candidate_value")
    if _finite_value(candidate):
        return True
    estimate = _named_value(value, "value")
    return _finite_value(estimate)


def _has_finite_observation(value: Any) -> bool:
    """Check an explicitly supplied observation array without inferring data."""

    if value is _MISSING or value is None:
        return False
    if isinstance(value, Mapping) and value.get("array_omitted") is True:
        shape = value.get("shape")
        if not isinstance(shape, (list, tuple)):
            return False
        try:
            if any(int(dimension) <= 0 for dimension in shape):
                return False
        except (TypeError, ValueError, OverflowError):
            return False
        return _finite_value(value.get("min")) and _finite_value(value.get("max"))
    try:
        import numpy as np

        array = np.asarray(value)
        if array.size == 0 or array.dtype.kind not in "biufc":
            return False
        return bool(np.isfinite(array).any())
    except (ImportError, TypeError, ValueError):
        return False


def _has_measurement_records(value: Any) -> bool:
    """Recognize observed peak/ridge records without counting summary statistics."""

    if isinstance(value, Mapping):
        for key in ("qx", "qy", "q", "q_star", "intensity", "pixel_x", "pixel_y"):
            if _finite_value(value.get(key)):
                return True
        return any(
            _has_measurement_records(item)
            for key, item in value.items()
            if str(key).casefold()
            not in {
                "status", "success", "ndata", "n_data", "nfev", "min", "max",
                "mean", "median", "rmse", "weighted_rmse", "condition_number",
                "confidence", "reason", "flags",
            }
        )
    if isinstance(value, (list, tuple)):
        if _has_finite_observation(value):
            return True
        return any(_has_measurement_records(item) for item in value)
    return False


def _has_candidate_or_observation(result: Any) -> bool:
    """Keep an analyzable partial result when it contains actual estimates/data."""

    for name in (
        "parameters", "params", "geometry_parameters", "values",
    ):
        if _has_parameter_estimate(_named_value(result, name)):
            return True
    if _has_measurement_records(_named_value(result, "observables")):
        return True

    for name in ("ellipse_fit", "ellipse", "full2d", "metrics"):
        stage = _named_value(result, name)
        if stage is _MISSING or stage is None:
            continue
        for parameter_name in ("parameters", "params", "quantitative_parameters", "values"):
            if _has_parameter_estimate(_named_value(stage, parameter_name)):
                return True
        if _has_finite_observation(_named_value(stage, "observed")):
            return True

    butterfly = _butterfly_payload(result)
    if butterfly is not None:
        candidate = _named_value(butterfly, "candidate_fit")
        if candidate is _MISSING:
            candidate = butterfly
        for parameter_name in ("parameters", "parameter_values", "values"):
            if _has_parameter_estimate(_named_value(candidate, parameter_name)):
                return True
        if _has_finite_observation(_named_value(candidate, "observed")):
            return True
        points = _named_value(butterfly, "points")
        if isinstance(points, (list, tuple)) and any(
            _named_value(point, "accepted") is True
            or _finite_value(_named_value(point, "q"))
            for point in points
        ):
            return True

    for name in ("observed",):
        if _has_finite_observation(_named_value(result, name)):
            return True
    for name in ("ridge_points", "ridges", "lobe_radial_peaks", "lobe_radial_profiles"):
        if _has_measurement_records(_named_value(result, name)):
            return True

    # Common directly exposed observables are legitimate partial outputs even
    # when the ellipse optimizer did not converge.
    for name in (
        "q_star", "q_star_from_arcs", "L_from_observed_radius_nm", "a", "b",
        "axis_ratio", "theta_deg", "ellipticity", "eccentricity",
    ):
        if _finite_value(_named_value(result, name)):
            return True
    return False


def _has_independent_observations(result: Any) -> bool:
    """Find measured data that remains useful when one fit stage has no support."""

    if _has_measurement_records(_named_value(result, "observables")):
        return True
    if _has_finite_observation(_named_value(result, "observed")):
        return True

    for name in ("ridge_points", "ridges", "lobe_radial_peaks", "lobe_radial_profiles"):
        if _has_measurement_records(_named_value(result, name)):
            return True

    for name in ("q_star", "q_star_from_arcs", "L_from_observed_radius_nm"):
        if _finite_value(_named_value(result, name)):
            return True
    geometry = _named_value(result, "geometry_parameters")
    for name in ("q_star", "q_star_from_arcs", "L_from_observed_radius_nm"):
        if _finite_value(_named_value(geometry, name)):
            return True

    # Detector observations exposed by a different analysis stage are also
    # independent of a sibling stage's empty input. Do not count parameters
    # from the failed optimizer here; those alone cannot prove observed data.
    for name in ("metrics", "ellipse_fit", "ellipse", "full2d", "butterfly"):
        stage = _named_value(result, name)
        if stage is _MISSING or stage is None:
            continue
        if _has_finite_observation(_named_value(stage, "observed")):
            return True
        if _has_measurement_records(_named_value(stage, "observables")):
            return True
        points = _named_value(stage, "points")
        if isinstance(points, (list, tuple)) and any(
            _named_value(point, "accepted") is True
            or _finite_value(_named_value(point, "q"))
            for point in points
        ):
            return True
    return False


def _has_empty_observation(result: Any) -> bool:
    """Reject a frame with no observations, without discarding sibling-stage data."""

    # A frame-level empty signal is authoritative even if a malformed result
    # also carries stale values from a previous stage.
    if _empty_observation_failure("result", result) is not None:
        return True
    if _quality_failure_flag(_named_value(result, "flags")) in _EMPTY_OBSERVATION_FLAGS:
        return True

    # A fit stage can legitimately have no support while other measurements
    # from the same frame remain usable (for example q* alongside an
    # underdetermined ellipse). Only treat stage-level emptiness as a frame
    # failure when there is no independent measured evidence.
    has_empty_stage = False
    for stage_name in ("metrics", "ellipse_fit", "ellipse", "full2d", "butterfly"):
        stage = _named_value(result, stage_name)
        if stage is _MISSING or stage is None:
            continue
        if _empty_observation_failure(stage_name, stage) is not None:
            has_empty_stage = True
        if _quality_failure_flag(_named_value(stage, "flags")) in _EMPTY_OBSERVATION_FLAGS:
            has_empty_stage = True
    return has_empty_stage and not _has_independent_observations(result)


def _batch_result_status(result: Any) -> tuple[Literal["ok", "warning", "failed"], str | None]:
    """Separate completed candidate results from failures and quality diagnostics."""

    reason = _quality_failure_reason(result)
    if reason is None:
        reason = _quality_warning_reason(result)
    if reason is None:
        return "ok", None
    if not _has_empty_observation(result) and _has_candidate_or_observation(result):
        return "warning", reason
    return "failed", reason


def _warm_start_optimizer_failed(result: Any) -> bool:
    """Reject explicit optimizer failures while leaving quality assessments advisory."""

    if _quality_failure_flag(_named_value(result, "flags")) is not None:
        return True
    if _is_explicit_false(_named_value(result, "success")):
        return True
    if _is_failure_status(_named_value(result, "status")):
        return True
    for name in ("metrics", "ellipse_fit", "ellipse", "full2d"):
        stage = _named_value(result, name)
        if stage is _MISSING or stage is None:
            continue
        if _quality_failure_flag(_named_value(stage, "flags")) is not None:
            return True
        if _is_explicit_false(_named_value(stage, "success")):
            return True
        if _is_failure_status(_named_value(stage, "status")):
            return True
    return False


def _warm_start_seed(result: Any) -> Any:
    """Extract the parameter state expected by an analyzer when available."""

    if result is None or _has_empty_observation(result):
        return None
    butterfly = _butterfly_payload(result)
    if butterfly is not None:
        # New butterfly results are correction/evidence envelopes.  They may
        # seed a later frame only when the payload explicitly certifies the
        # candidate and all required geometry values are finite numbers.
        return _numeric_butterfly_seed(butterfly)

    if _warm_start_optimizer_failed(result):
        return None

    ellipse = _named_value(result, "ellipse_fit")
    if _named_value(ellipse, "warm_start_eligible") is False:
        return None
    for name in ("parameters", "params"):
        parameters = _named_value(result, name)
        if parameters is not _MISSING and parameters is not None:
            return parameters
    full2d = _named_value(result, "full2d")
    if full2d is not _MISSING and full2d is not None:
        parameters = _named_value(full2d, "parameters")
        if parameters is not _MISSING and parameters is not None:
            return parameters
    # Keep compatibility with lightweight analyzers whose result is already
    # the warm-start state rather than a result envelope.
    return result


@dataclass(init=False)
class FrameFitResult:
    """One isolated frame outcome, including failures and warm-start lineage."""

    frame: FrameRef
    result: Any = None
    status: Literal["ok", "warning", "failed", "skipped"] = "ok"
    error: str | None = None
    diagnostic: str | None = None
    traceback: str | None = None
    warm_start_from: str | None = None
    elapsed_s: float | None = None
    resumed: bool = False
    is_duplicate_frame: bool = False
    duplicate_of_frame_id: str | None = None
    pixel_sha256: str | None = None

    def __init__(
        self,
        frame: FrameRef | str | os.PathLike[str] | None = None,
        result: Any = None,
        status: Literal["ok", "warning", "failed", "skipped"] = "ok",
        error: str | None = None,
        diagnostic: str | None = None,
        traceback: str | None = None,
        warm_start_from: str | None = None,
        elapsed_s: float | None = None,
        resumed: bool = False,
        *,
        is_duplicate_frame: bool = False,
        duplicate_of_frame_id: str | None = None,
        pixel_sha256: str | None = None,
        frame_ref: FrameRef | str | os.PathLike[str] | None = None,
        ref: FrameRef | str | os.PathLike[str] | None = None,
        fit_result: Any = _MISSING,
        fit: Any = _MISSING,
        lineage: str | None = None,
        path: str | os.PathLike[str] | None = None,
    ) -> None:
        if frame is None:
            frame = frame_ref if frame_ref is not None else ref
        if frame is None:
            frame = path
        if frame is None:
            raise TypeError("FrameFitResult requires frame/frame_ref/ref/path")
        if not isinstance(frame, FrameRef):
            frame = FrameRef(frame)
        if fit_result is not _MISSING:
            result = fit_result
        elif fit is not _MISSING:
            result = fit
        if lineage is not None and warm_start_from is None:
            warm_start_from = lineage
        self.frame = frame
        self.result = result
        self.status = status
        self.error = error
        self.diagnostic = diagnostic
        self.traceback = traceback
        self.warm_start_from = warm_start_from
        self.elapsed_s = elapsed_s
        self.resumed = bool(resumed)
        self.is_duplicate_frame = bool(is_duplicate_frame)
        self.duplicate_of_frame_id = (
            None if duplicate_of_frame_id is None else str(duplicate_of_frame_id)
        )
        self.pixel_sha256 = None if pixel_sha256 is None else str(pixel_sha256)

    @property
    def frame_ref(self) -> FrameRef:
        return self.frame

    @property
    def fit_result(self) -> Any:
        return self.result

    @property
    def ref(self) -> FrameRef:
        return self.frame

    @property
    def fit(self) -> Any:
        return self.result

    @property
    def analysis_result(self) -> Any:
        return self.result

    @property
    def lineage(self) -> str | None:
        return self.warm_start_from

    @property
    def ok(self) -> bool:
        return self.status == "ok"

    @property
    def success(self) -> bool:
        return self.ok

    @property
    def failed(self) -> bool:
        return self.status == "failed"

    @property
    def parameters(self) -> Any:
        value = self.result
        if isinstance(value, Mapping):
            return value.get("parameters", value.get("params", value))
        return getattr(value, "parameters", getattr(value, "params", None))

    def to_record(self, *, include_result: bool = True) -> dict[str, Any]:
        record: dict[str, Any] = {
            "frame": self.frame.to_dict(),
            "status": self.status,
            "error": self.error,
            "diagnostic": self.diagnostic,
            "traceback": self.traceback,
            "warm_start_from": self.warm_start_from,
            "elapsed_s": self.elapsed_s,
            "resumed": self.resumed,
            "result": _json_safe(self.result) if include_result else None,
        }
        if (
            self.is_duplicate_frame
            or self.duplicate_of_frame_id is not None
            or self.pixel_sha256 is not None
        ):
            record["is_duplicate_frame"] = bool(self.is_duplicate_frame)
            record["duplicate_of_frame_id"] = self.duplicate_of_frame_id
            record["pixel_sha256"] = self.pixel_sha256
        return record

    @classmethod
    def from_record(cls, record: Mapping[str, Any]) -> "FrameFitResult":
        frame_value = record.get("frame", record)
        return cls(
            frame=_as_ref(frame_value),
            result=record.get("result"),
            status=record.get("status", "ok"),
            error=record.get("error"),
            diagnostic=record.get("diagnostic"),
            traceback=record.get("traceback"),
            warm_start_from=record.get("warm_start_from", record.get("lineage")),
            elapsed_s=record.get("elapsed_s"),
            resumed=bool(record.get("resumed", False)),
            is_duplicate_frame=bool(record.get("is_duplicate_frame", False)),
            duplicate_of_frame_id=record.get("duplicate_of_frame_id"),
            pixel_sha256=record.get("pixel_sha256"),
        )


@dataclass
class BatchRunResult:
    frame_results: list[FrameFitResult]
    mode: str = "independent"
    input_hash: str | None = None
    config_hash: str | None = None
    checkpoint: Path | None = None
    manifest: Any = None
    cancelled: bool = False
    elapsed_s: float | None = None
    processed_count: int = 0
    total_count: int = 0
    selection: Mapping[str, Any] = field(default_factory=dict)
    resolved_config: Any = None
    producer_identity: Any = None
    compute_runtime: dict[str, Any] | None = None

    # Sequence behaviour makes this object drop-in compatible with the early
    # prototype API, which returned ``list[FrameFitResult]``.
    def __iter__(self):
        return iter(self.frame_results)

    def __len__(self) -> int:
        return len(self.frame_results)

    def __getitem__(self, index: int) -> FrameFitResult:
        return self.frame_results[index]

    @property
    def results(self) -> list[FrameFitResult]:
        return self.frame_results

    @property
    def successful(self) -> list[FrameFitResult]:
        # A warning frame is a completed analysis with a candidate/evidence
        # record; retain it for the series while its status remains explicit.
        return [item for item in self.frame_results if item.status in {"ok", "warning"}]

    @property
    def warnings(self) -> list[FrameFitResult]:
        return [item for item in self.frame_results if item.status == "warning"]

    @property
    def failures(self) -> list[FrameFitResult]:
        return [item for item in self.frame_results if item.failed]

    def to_records(self) -> list[dict[str, Any]]:
        return [item.to_record() for item in self.frame_results]


def _call_analyzer(
    analyze_frame: Callable[..., Any],
    frame: FrameRef,
    initial: Any,
    *,
    warm_start: bool,
    config: Any = None,
) -> Any:
    """Call analyzers with a small, explicit compatibility seam.

    Supported signatures include ``fn(frame)``, ``fn(path)``,
    ``fn(frame, initial)``, and keyword forms such as
    ``fn(frame, warm_start=...)``.  Signature inspection avoids catching a
    TypeError raised *inside* the user analyser and accidentally running it a
    second time.
    """

    try:
        signature = inspect.signature(analyze_frame)
    except (TypeError, ValueError):
        return analyze_frame(frame)

    parameters = list(signature.parameters.values())
    positional = [
        item
        for item in parameters
        if item.kind
        in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    accepts_var_keyword = any(
        item.kind == inspect.Parameter.VAR_KEYWORD for item in parameters
    )
    first_name = positional[0].name.casefold() if positional else "frame"
    first_value = frame.path if first_name in _PATH_NAMES else frame
    args: list[Any] = [first_value]
    kwargs: dict[str, Any] = {}
    supplied_initial = False
    supplied_config = False
    for parameter in parameters[1:]:
        name = parameter.name.casefold()
        if name in _CONFIG_NAMES:
            value = config
            supplied_config = True
        elif name in _INITIAL_NAMES:
            value = initial
            supplied_initial = True
        else:
            continue
        if parameter.kind == inspect.Parameter.POSITIONAL_ONLY:
            args.append(value)
        elif parameter.kind in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        ):
            kwargs[parameter.name] = value
    # A generic second positional argument is conventionally the warm-start
    # state.  This keeps ``fn(frame, initial=None)`` concise while named
    # config/initial arguments above remain unambiguous.
    if warm_start and not supplied_initial:
        unknown_positional = [
            item
            for item in positional[1:]
            if item.name.casefold() not in _CONFIG_NAMES
        ]
        if unknown_positional:
            parameter = unknown_positional[0]
            if parameter.kind == inspect.Parameter.POSITIONAL_ONLY:
                args.append(initial)
            else:
                kwargs[parameter.name] = initial
            supplied_initial = True
        elif any(item.kind == inspect.Parameter.VAR_POSITIONAL for item in parameters):
            args.append(initial)
            supplied_initial = True
    if accepts_var_keyword:
        if config is not None and not supplied_config:
            kwargs["config"] = config
        if warm_start and not supplied_initial:
            kwargs["initial_parameters"] = initial
    return analyze_frame(*args, **kwargs)


class _CheckpointPayload(dict):
    """Internal snapshot whose frame records already passed both JSON boundaries.

    Never used for arbitrary public write_checkpoint inputs. No records survive
    between snapshots: mutations by analyzers or sinks remain observable.
    """


def _checkpoint_payload(
    run: BatchRunResult,
    refs: Sequence[FrameRef],
    *,
    config: Any,
) -> dict[str, Any]:
    frame_records: list[dict[str, Any]] = []
    for item in run.frame_results:
        record = _json_safe(item.to_record(include_result=False))
        safe_result = _checkpoint_safe(item.result)
        if isinstance(safe_result, Mapping):
            safe_result = dict(safe_result)
            # Preserve both the public top-level parameters and the nested
            # full2d parameters used by longitudinal fitting.  Some result
            # classes expose the former as a property rather than a mapping
            # field, so it must be copied explicitly at this boundary.
            parameters = _named_value(item.result, "parameters")
            if parameters is _MISSING:
                parameters = _named_value(item.result, "params")
            if parameters is not _MISSING and "parameters" not in safe_result:
                safe_result["parameters"] = _checkpoint_safe(parameters)
        record["result"] = safe_result
        frame_records.append(record)
    config_files = _config_with_file_fingerprints(config)
    payload = _CheckpointPayload(_json_safe({
        "version": 1,
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "mode": run.mode,
        "input_hash": run.input_hash,
        "config_hash": run.config_hash,
        "producer_identity": run.producer_identity,
        "config": config_files,
        "config_file_fingerprints": config_files,
        "selection": _json_safe(run.selection),
        "cancelled": bool(run.cancelled),
        "processed_count": int(run.processed_count),
        "total_count": int(run.total_count),
        "elapsed_s": run.elapsed_s,
        "frame_count": len(refs),
    }))
    payload["frames"] = frame_records
    return payload


def write_checkpoint(path: str | os.PathLike[str], payload: Mapping[str, Any]) -> Path:
    """Synchronously replace a checkpoint with lossless compact JSON.

    Indentation repeats for every scalar in the accumulated restart profiles.
    Besides writing those spaces on every frame, ``indent`` selects Python's
    slower recursive encoder. Keep the same JSON values and durability boundary
    while letting the compact encoder serialize them without that extra work.
    """

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    # NamedTemporaryFile is used in the target directory so os.replace remains
    # atomic on Windows as well as POSIX filesystems.
    fd, temporary = tempfile.mkstemp(
        prefix=f".{target.name}.", suffix=".tmp", dir=target.parent
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(payload if isinstance(payload, _CheckpointPayload) else _json_safe(payload), ensure_ascii=False,
                                    separators=(",", ":"), sort_keys=True, allow_nan=False))
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, target)
    except BaseException:
        try:
            os.unlink(temporary)
        except OSError:
            pass
        raise
    return target


def read_checkpoint(path: str | os.PathLike[str]) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError("checkpoint must contain a JSON object")
    return value


_Call = ParamSpec("_Call")
_Return = TypeVar("_Return")


def _checkpoint_locked(function: Callable[_Call, _Return]) -> Callable[_Call, _Return]:
    @wraps(function)
    def locked(*args: _Call.args, **kwargs: _Call.kwargs) -> _Return:
        checkpoint = kwargs.get("checkpoint_path") or kwargs.get("checkpoint")
        if checkpoint is None:
            return function(*args, **kwargs)
        from .output_lock import output_lock

        with output_lock(Path(checkpoint).parent, create=True):
            return function(*args, **kwargs)
    return locked


def compute_frame_pixel_sha256(frame: FrameRef) -> str | None:
    """Compute exact SHA-256 over a frame's 2D pixel array (or raw file bytes fallback).

    Returns ``None`` when the source is missing or cannot be read cleanly so
    missing/corrupt frames are never deduplicated and always run through the
    analyzer to report their exact failure.
    """

    path = Path(frame.path)
    if not path.is_file():
        return None
    selector = frame.frame_selector
    dataset = frame.dataset_id or None
    frame_idx = selector if isinstance(selector, int) else None

    if path.suffix.casefold() in IMAGE_SUFFIXES:
        try:
            import numpy as np
            from .io import load_image

            loaded = load_image(
                path,
                frame=frame_idx,
                dataset=dataset,
                include_qmap=True,
                uncertainty_dataset="auto",
            )
            arr = np.ascontiguousarray(loaded.data)
            digest = hashlib.sha256()
            digest.update(f"pixels:{arr.shape}:{arr.dtype.str}:".encode("ascii"))
            digest.update(memoryview(arr))
            if loaded.valid_mask is not None:
                vm = np.ascontiguousarray(np.asarray(loaded.valid_mask, dtype=bool))
                digest.update(f"|valid_mask:{vm.shape}:{vm.dtype.str}:".encode("ascii"))
                digest.update(memoryview(vm))
            if isinstance(loaded.qmap, Mapping) and loaded.qmap:
                digest.update(b"|qmap:")
                for key in sorted(loaded.qmap):
                    value = loaded.qmap[key]
                    digest.update(f"{key}=".encode("utf-8"))
                    if isinstance(value, np.ndarray):
                        qarr = np.ascontiguousarray(value)
                        digest.update(f"{qarr.shape}:{qarr.dtype.str}:".encode("ascii"))
                        digest.update(memoryview(qarr))
                    else:
                        digest.update(str(value).encode("utf-8"))
                    digest.update(b";")
            if loaded.uncertainty is not None:
                unc = np.ascontiguousarray(np.asarray(loaded.uncertainty))
                digest.update(f"|uncertainty:{unc.shape}:{unc.dtype.str}:".encode("ascii"))
                digest.update(memoryview(unc))
            return digest.hexdigest()
        except Exception:
            # Fall back to raw file bytes only for single-frame mock files without
            # explicit container selectors (common in lightweight unit tests).
            if selector is not None or dataset is not None:
                return None

    try:
        digest = hashlib.sha256()
        digest.update(b"rawfile:")
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()
    except OSError:
        return None


def _attach_dedup_metadata(
    result: Any,
    frame: FrameRef,
    *,
    is_duplicate_frame: bool,
    duplicate_of_frame_id: str | None,
    pixel_sha256: str,
) -> Any:
    """Record deduplication provenance on a result object without mutating shared originals."""

    if is_dataclass(result) and hasattr(result, "metadata") and hasattr(result, "ellipse_fit"):
        # Shallow-copy heavy read-only detector arrays while deep-copying mutable
        # result payloads so per-frame identity/provenance stays isolated.
        kwargs: dict[str, Any] = {}
        heavy_fields = {"image", "qmap", "valid_mask", "analysis_domain", "analysis_arrays"}
        for item_field in fields(result):
            name = item_field.name
            value = getattr(result, name)
            if name in heavy_fields:
                kwargs[name] = value
            elif name == "output_paths" and is_duplicate_frame:
                kwargs[name] = []
            elif name == "metadata":
                meta = copy.deepcopy(dict(value)) if isinstance(value, Mapping) else {}
                meta["frame_id"] = frame.id
                meta["path"] = os.fspath(frame.path)
                if frame.frame_selector is not None:
                    meta["frame_selector"] = frame.frame_selector
                if frame.dataset_id:
                    meta["dataset_selector"] = frame.dataset_id
                if frame.source is not None:
                    meta["series"] = frame.source
                meta["is_duplicate_frame"] = bool(is_duplicate_frame)
                meta["duplicate_of_frame_id"] = duplicate_of_frame_id
                meta["pixel_sha256"] = pixel_sha256
                kwargs[name] = meta
            else:
                kwargs[name] = copy.deepcopy(value)
        return type(result)(**kwargs)

    if isinstance(result, Mapping):
        cloned = copy.deepcopy(dict(result))
        meta = cloned.get("metadata")
        if isinstance(meta, Mapping):
            meta_copy = dict(meta)
            meta_copy["frame_id"] = frame.id
            meta_copy["path"] = os.fspath(frame.path)
            meta_copy["is_duplicate_frame"] = bool(is_duplicate_frame)
            meta_copy["duplicate_of_frame_id"] = duplicate_of_frame_id
            meta_copy["pixel_sha256"] = pixel_sha256
            cloned["metadata"] = meta_copy
        return cloned

    return copy.deepcopy(result) if is_duplicate_frame else result


def _with_beamstop_radius_px(config: Any, beamstop_radius_px: float | str | None) -> Any:
    """Attach beamstop_radius_px to config without mutating the caller's object."""

    if beamstop_radius_px is None:
        return config
    if config is None:
        return {"beamstop_radius_px": beamstop_radius_px}
    if isinstance(config, Mapping):
        copied = dict(config)
        nested = copied.get("analysis")
        if isinstance(nested, Mapping):
            copied["analysis"] = {**nested, "beamstop_radius_px": beamstop_radius_px}
        else:
            copied["beamstop_radius_px"] = beamstop_radius_px
        return copied
    if is_dataclass(config) and hasattr(config, "analysis") and isinstance(getattr(config, "analysis"), Mapping):
        copied = copy.copy(config)
        copied.analysis = {**copied.analysis, "beamstop_radius_px": beamstop_radius_px}
        return copied
    return config


def _can_pickle_for_process_pool(analyze_frame: Any, config: Any) -> bool:
    import sys as _sys

    # If the CLI adapter is in use while butterfly_saxs.cli.analyze_frame is
    # monkeypatched (e.g. in unit tests), spawned processes would not inherit
    # the monkeypatch; use ThreadPoolExecutor instead.
    if type(analyze_frame).__name__ == "_BatchFrameAnalyzer":
        cli_mod = _sys.modules.get("butterfly_saxs.cli")
        if cli_mod is not None and getattr(cli_mod, "analyze_frame", None) is not None:
            return False
    try:
        pickle.dumps((analyze_frame, config))
        return True
    except Exception:
        return False


def _prefetch_frame_file(path: Path, *, max_bytes: int = 64 * 1024 * 1024) -> None:
    """Read-only OS page-cache warmer used by warm_start lookahead I/O prefetch."""

    try:
        candidate = Path(path).expanduser()
        if not candidate.is_file():
            return
        size = candidate.stat().st_size
        if size <= 0 or size > max_bytes:
            return
        with candidate.open("rb") as handle:
            while handle.read(1024 * 1024):
                pass
    except OSError:
        return


def _parallel_analyze_worker(
    analyze_frame: Callable[..., Any],
    frame: FrameRef,
    config: Any,
) -> tuple[bool, Any, str | None, str | None, float, dict[str, Any]]:
    """Top-level Windows spawn-safe worker for mode='independent' parallel batches."""

    from .compute import track_compute_execution

    started = __import__("time").perf_counter()
    with track_compute_execution(workers_used=1) as worker_tracker:
        try:
            result = _call_analyzer(
                analyze_frame,
                frame,
                None,
                warm_start=False,
                config=config,
            )
            ok_flag = True
            err_msg: str | None = None
            tb_text: str | None = None
        except Exception as exc:  # noqa: BLE001 - isolate worker failure per frame
            ok_flag = False
            result = None
            err_msg = f"{type(exc).__name__}: {exc}"
            tb_text = traceback_module.format_exc()
    elapsed_s = __import__("time").perf_counter() - started
    return ok_flag, result, err_msg, tb_text, elapsed_s, worker_tracker.summary(workers_used=1)


@_checkpoint_locked
def run_batch(
    frames: Iterable[Any] | Any = (),
    analyze_frame: Callable[..., Any] | None = None,
    *,
    mode: Literal["independent", "warm_start"] = "independent",
    config: Any = None,
    manifest: Any = None,
    checkpoint: str | os.PathLike[str] | None = None,
    checkpoint_path: str | os.PathLike[str] | None = None,
    resume: bool = False,
    strategy: Literal["independent", "warm_start"] | None = None,
    series: str | None = None,
    start: int | None = None,
    stop: int | None = None,
    stride: int = 1,
    frame_range: str | Sequence[int] | None = None,
    allow_mixed_series: bool = False,
    cancel_event: Any = None,
    progress: Callable[[Mapping[str, Any]], Any] | None = None,
    on_progress: Callable[[Mapping[str, Any]], Any] | None = None,
    result_sink: Callable[[FrameFitResult], Any] | None = None,
    retain_results: bool = True,
    analyzer_identity: Any = None,
    restore_frame: Callable[[FrameRef, int], bool] | None = None,
    deduplicate_identical_frames: bool = False,
    max_workers: int | str = 1,
    beamstop_radius_px: float | str | None = None,
) -> BatchRunResult:
    """Analyze a sequence of frames with failure isolation and optional resume.

    ``analyzer_identity`` is stable JSON-compatible caller evidence for an
    external analyzer (for example its source SHA and dependency versions).
    Built-in CLI/service callers supply their entry point explicitly. With
    None, compatibility resume remains caller-managed for the external
    callable and whole-bundle reuse is disabled; replacing a callback alone
    cannot establish whether its calculation is equivalent. ``restore_frame``
    lets a streaming consumer retry a checkpointed frame whose native array
    evidence was never published, without recomputing delivered frames.

    Optional ``deduplicate_identical_frames=True`` hashes each frame's exact
    pixel content (SHA-256) and reuses earlier completed results for exact
    pixel duplicates while preserving every ``FrameRef`` row, sequence order,
    and explicit provenance (``is_duplicate_frame``, ``duplicate_of_frame_id``,
    ``pixel_sha256``).  Optional ``max_workers > 1`` executes independent
    frames concurrently when ``mode="independent"`` (cleanly falling back to
    sequential execution for ``mode="warm_start"`` or ``max_workers <= 1``).
    """

    # A few callers naturally write run_batch(analyze_frame, frames).  Keep
    # that form harmlessly supported while retaining the documented order.
    if callable(frames) and analyze_frame is not None and not callable(analyze_frame):
        frames, analyze_frame = analyze_frame, frames
    if analyze_frame is None or not callable(analyze_frame):
        raise TypeError("analyze_frame callable is required")
    if strategy is not None:
        mode = strategy
    if mode not in {"independent", "warm_start"}:
        raise ValueError("mode must be 'independent' or 'warm_start'")
    from .compute import (
        ComputeExecutionTracker,
        _current_requested_backend,
        detect_compute_capabilities,
        resolve_compute_policy,
        resolve_workers,
        track_compute_execution,
        worker_process_initializer,
    )

    requested_compute = _current_requested_backend()
    auto_workers_requested = (
        max_workers is None
        or max_workers == 0
        or (isinstance(max_workers, str) and max_workers.strip().lower() in {"", "auto", "0"})
    )
    gpu_mem_mb: int | None = None
    if auto_workers_requested and requested_compute != "cpu":
        policy_for_workers = resolve_compute_policy()
        if policy_for_workers.uses_gpu and policy_for_workers.selected_device is not None:
            gpu_mem_mb = policy_for_workers.selected_device.memory_mb
    effective_workers = resolve_workers(
        max_workers, allow_zero_auto=True, gpu_memory_mb=gpu_mem_mb
    )
    batch_tracker = ComputeExecutionTracker(
        requested_backend=requested_compute,
        workers_used=1,
    )
    dedup_enabled = bool(deduplicate_identical_frames)
    if checkpoint is not None and checkpoint_path is not None and Path(checkpoint) != Path(checkpoint_path):
        raise ValueError("checkpoint and checkpoint_path refer to different files")
    checkpoint_file = Path(checkpoint_path or checkpoint) if (checkpoint_path or checkpoint) else None
    config = _with_beamstop_radius_px(config, beamstop_radius_px)
    config = _resolve_config_paths(config)
    missing_config_files = _missing_config_files(config)
    if missing_config_files:
        raise FileNotFoundError(
            "configured analysis file(s) do not exist or are not regular files: "
            + ", ".join(missing_config_files[:5])
        )

    config_mapping = config if isinstance(config, Mapping) else {}
    nested_config = config_mapping.get("analysis", {}) if isinstance(config_mapping, Mapping) else {}
    if not isinstance(nested_config, Mapping):
        nested_config = {}
    if not nested_config:
        candidate_analysis = getattr(config, "analysis", {})
        if isinstance(candidate_analysis, Mapping):
            nested_config = candidate_analysis
    allow_mixed_series = bool(
        allow_mixed_series
        or config_mapping.get("allow_mixed_series", config_mapping.get("independent_series", False))
        or nested_config.get("allow_mixed_series", nested_config.get("independent_series", False))
    )
    refs = build_frame_refs(
        frames,
        manifest=manifest,
        allow_mixed_series=allow_mixed_series or series is not None,
    )
    if frame_range is not None:
        range_start, range_stop, range_stride = parse_frame_range(frame_range)
        if start is not None or stop is not None or stride != 1:
            raise ValueError("frame_range cannot be combined with start/stop/stride")
        start, stop, stride = range_start, range_stop, range_stride
    refs = select_frame_refs(
        refs,
        series=series,
        start=start,
        stop=stop,
        stride=stride,
    )
    _reject_duplicate_selector_identities(refs)
    if not refs:
        raise ValueError("batch selection matched no frames")
    selection = {
        "series": series,
        "start": start,
        "stop": stop,
        "stride": stride,
    }
    fingerprint_config = (
        {"config": config, "selection": selection}
        if any(value not in (None, 1) for value in selection.values())
        else config
    )
    callback = progress if progress is not None else on_progress
    started_batch = __import__("time").perf_counter()
    from .producer import calculation_producers_compatible, producer_identity

    calculation_producer = {**producer_identity(), "analyzer": _json_safe(analyzer_identity)}
    # Checkpointed runs must carry content identities from the start.  A
    # resumed run repeats the same gate before comparing the stored hashes.
    require_content_hash = checkpoint_file is not None or resume

    def cancelled() -> bool:
        return _is_cancelled(cancel_event)

    def emit_phase(phase: str, *, hashed: int | None = None, completed: int = 0) -> None:
        if callback is None:
            return
        payload: dict[str, Any] = {
            "index": completed,
            "completed": completed,
            "total": len(refs),
            "fraction": float(completed / len(refs)) if refs else 1.0,
            "phase": phase,
            "frame": None,
            "status": None,
            "elapsed_s": __import__("time").perf_counter() - started_batch,
            "cancelled": cancelled(),
        }
        if hashed is not None:
            payload["hashed"] = hashed
        callback(payload)

    emit_phase("input_fingerprint", hashed=0)
    try:
        def hash_progress(payload: Mapping[str, Any]) -> None:
            emit_phase(
                "input_fingerprint",
                hashed=int(payload.get("completed", 0) or 0),
            )

        input_hash = input_fingerprint(
            refs,
            progress=hash_progress if callback is not None else None,
            cancel_event=cancelled,
            require_content_hash=require_content_hash,
        )
        if cancelled():
            raise AnalysisCancelled("batch cancelled while hashing inputs")
        emit_phase("config_fingerprint")
        config_hash = config_fingerprint(
            fingerprint_config,
            mode=mode,
            require_content_hash=require_content_hash,
        )
        if cancelled():
            raise AnalysisCancelled("batch cancelled while hashing config")
        emit_phase("analyze")
    except AnalysisCancelled:
        cancelled_items = [
            FrameFitResult(
                frame=frame,
                status="skipped",
                error="analysis cancelled before frame processing",
            )
            for frame in refs
        ]
        run = BatchRunResult(
            frame_results=cancelled_items,
            mode=mode,
            input_hash="",
            config_hash="",
            checkpoint=checkpoint_file,
            manifest=manifest,
            total_count=len(refs),
            selection=selection,
            resolved_config=config,
        )
        run.cancelled = True
        run.elapsed_s = __import__("time").perf_counter() - started_batch
        run.compute_runtime = batch_tracker.summary(workers_used=1)
        if result_sink is not None:
            for item in cancelled_items:
                result_sink(item)
        emit_phase("cancelled")
        return run

    run = BatchRunResult(
        frame_results=[],
        mode=mode,
        input_hash=input_hash,
        config_hash=config_hash,
        checkpoint=checkpoint_file,
        manifest=manifest,
        total_count=len(refs),
        selection=selection,
        resolved_config=config,
        producer_identity=calculation_producer,
    )

    def emit_progress(index: int, item: FrameFitResult | None = None) -> None:
        if callback is None:
            return
        payload = {
            "index": index,
            "completed": len(run.frame_results),
            "total": len(refs),
            "fraction": float(len(run.frame_results) / len(refs)) if refs else 1.0,
            "phase": "cancelled" if cancelled() else "analyze",
            "frame": None if item is None else item.frame.to_dict(),
            "status": None if item is None else item.status,
            "elapsed_s": __import__("time").perf_counter() - started_batch,
            "cancelled": cancelled(),
        }
        # Callback errors are deliberately visible to callers; in particular,
        # a callback TypeError must not be mistaken for an analyzer signature
        # mismatch or silently retried.
        callback(payload)

    def publish(item: FrameFitResult) -> None:
        """Publish a frame before optional in-memory result compaction."""

        if result_sink is not None:
            result_sink(item)
        if not retain_results:
            item.result = _checkpoint_safe(item.result)

    def mark_cancelled_tail(start_index: int) -> None:
        """Represent every selected but unprocessed frame in its original position."""

        for index, frame in enumerate(refs[start_index:], start_index):
            # A cancellation does not invalidate an earlier verified fit.
            # Keep that evidence in the checkpoint instead of replacing it
            # with a skipped placeholder. No new analysis is started here.
            item = restore_checkpoint_item(frame, index)
            if item is None:
                item = FrameFitResult(
                    frame=frame,
                    status="skipped",
                    error="analysis cancelled before frame processing",
                )
            run.frame_results.append(item)
            publish(item)

    prior_records: dict[str, Mapping[str, Any]] = {}
    if resume:
        if checkpoint_file is None or not checkpoint_file.exists():
            raise FileNotFoundError("resume requested but checkpoint does not exist")
        payload = read_checkpoint(checkpoint_file)
        if payload.get("input_hash") != input_hash:
            raise ValueError("checkpoint input hash mismatch; refusing resume")
        if payload.get("config_hash") != config_hash:
            raise ValueError("checkpoint config hash mismatch; refusing resume")
        if payload.get("mode", mode) != mode:
            raise ValueError("checkpoint mode mismatch; refusing resume")
        if not calculation_producers_compatible(payload.get("producer_identity"), calculation_producer):
            raise ValueError(
                "checkpoint calculation producer/dependency identity is missing or changed; "
                "use its original software environment to resume, or choose a separate output for a new run"
            )
        for record in payload.get("frames", []):
            if isinstance(record, Mapping):
                frame_record = record.get("frame", record)
                if isinstance(frame_record, Mapping):
                    try:
                        prior_ref = _as_ref(frame_record)
                    except (TypeError, ValueError):
                        prior_ref = None
                    if prior_ref is not None:
                        prior_records[prior_ref.key] = record

    def restore_checkpoint_item(
        frame: FrameRef, frame_index: int, *, require_artifacts: bool = True
    ) -> FrameFitResult | None:
        restored = prior_records.get(frame.key)
        # Completed frames with usable estimates restore regardless of their
        # quality assessment. Legacy ``failed`` rows may have been written by
        # older quality gates; reclassify result-bearing rows before retrying.
        # Exception rows retain a traceback and are always retried.
        restore_candidate = restored is not None and restored.get("status") in {
            "ok", "warning"
        }
        if restored is not None and restored.get("status") == "failed":
            legacy_error = restored.get("error")
            looks_like_exception = (
                isinstance(legacy_error, str)
                and ": " in legacy_error
                and legacy_error.split(": ", 1)[0].replace(".", "").isidentifier()
            )
            if (
                restored.get("traceback") is None
                and not looks_like_exception
                and restored.get("result") is not None
            ):
                restore_candidate = True
        if restore_candidate and (not require_artifacts or restore_frame is None or restore_frame(frame, frame_index)):
            restored_status, restored_reason = _batch_result_status(
                restored.get("result")
            )
            if restored_status in {"ok", "warning"}:
                item = FrameFitResult.from_record(restored)
                item.frame = frame
                item.status = restored_status
                if restored_status == "warning" and item.diagnostic is None:
                    item.diagnostic = restored_reason
                if item.error is not None and restored_status != "failed":
                    item.diagnostic = item.diagnostic or item.error
                    item.error = None
                item.resumed = True
                return item
        return None

    def save_checkpoint() -> None:
        payload = _checkpoint_payload(run, refs, config=config)
        if prior_records:
            # A resume checkpoint may already contain successful later fits.
            # Preserve them on every durable write, including cancellation
            # and crashes before their native arrays have been published.
            records = payload["frames"]
            for index, frame in enumerate(refs):
                if index < len(records) and records[index]["status"] != "skipped":
                    continue
                retained = restore_checkpoint_item(frame, index, require_artifacts=False)
                if retained is None and index < len(records):
                    continue
                if retained is None:
                    retained = FrameFitResult(frame=frame, status="skipped")
                record = _json_safe(retained.to_record(include_result=False))
                record["result"] = _checkpoint_safe(retained.result)
                if index < len(records):
                    records[index] = record
                else:
                    records.append(record)
            payload["processed_count"] = sum(record["status"] != "skipped" for record in records)
        write_checkpoint(checkpoint_file, payload)

    # Bounded LRU dedup cache when retain_results=False (streaming); unbounded
    # when retain_results=True (run.frame_results already holds the objects).
    dedup_cache: OrderedDict[str, tuple[str, Literal["ok", "warning"], str | None, Any]] = OrderedDict()
    dedup_cache_limit = None if retain_results else 32

    def _has_omitted_arrays(value: Any) -> bool:
        if isinstance(value, Mapping):
            if value.get("array_omitted") is True:
                return True
            return any(_has_omitted_arrays(item) for item in value.values())
        if isinstance(value, (list, tuple)):
            return any(_has_omitted_arrays(item) for item in value)
        return False

    def remember_dedup_result(
        pixel_hash: str | None,
        item: FrameFitResult,
        raw_result: Any,
    ) -> None:
        if not dedup_enabled or not pixel_hash:
            return
        if item.status not in {"ok", "warning"} or raw_result is None:
            return
        if item.resumed and _has_omitted_arrays(raw_result):
            # Never populate dedup_cache from a checkpoint-restored stub whose
            # detector arrays were omitted; an un-resumed duplicate frame must
            # compute real arrays rather than inheriting omitted-array dicts.
            return
        if pixel_hash in dedup_cache:
            return
        dedup_cache[pixel_hash] = (item.frame.id, item.status, item.diagnostic, raw_result)
        if dedup_cache_limit is not None and len(dedup_cache) > dedup_cache_limit:
            dedup_cache.popitem(last=False)

    def make_duplicate_item(
        frame: FrameRef,
        pixel_hash: str,
        *,
        lineage: str | None = None,
        started_t: float,
    ) -> FrameFitResult | None:
        cached = dedup_cache.get(pixel_hash)
        if cached is None:
            return None
        if dedup_cache_limit is not None:
            dedup_cache.move_to_end(pixel_hash)
        first_frame_id, cached_status, cached_diagnostic, cached_result = cached
        cloned_result = _attach_dedup_metadata(
            cached_result,
            frame,
            is_duplicate_frame=True,
            duplicate_of_frame_id=first_frame_id,
            pixel_sha256=pixel_hash,
        )
        return FrameFitResult(
            frame=frame,
            result=cloned_result,
            status=cached_status,
            diagnostic=cached_diagnostic,
            warm_start_from=lineage,
            elapsed_s=__import__("time").perf_counter() - started_t,
            is_duplicate_frame=True,
            duplicate_of_frame_id=first_frame_id,
            pixel_sha256=pixel_hash,
        )

    use_parallel = effective_workers > 1 and mode == "independent" and len(refs) > 1
    actual_workers_used = 1

    if use_parallel:
        from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, ThreadPoolExecutor, wait

        resumed_items: dict[int, FrameFitResult] = {}
        pending_indices: list[int] = []
        for idx, frame in enumerate(refs):
            restored_item = restore_checkpoint_item(frame, idx)
            if restored_item is not None:
                resumed_items[idx] = restored_item
                if dedup_enabled and restored_item.pixel_sha256:
                    remember_dedup_result(
                        restored_item.pixel_sha256, restored_item, restored_item.result
                    )
            else:
                pending_indices.append(idx)

        pixel_hashes: dict[int, str | None] = {}
        canonical_for_index: dict[int, int] = {}
        first_index_for_hash: dict[str, int] = {}
        if dedup_enabled:
            # Record hashes of already-resumed frames only when their result is
            # complete (no checkpoint-omitted array stubs).
            for idx, restored_item in resumed_items.items():
                if (
                    restored_item.pixel_sha256
                    and not _has_omitted_arrays(restored_item.result)
                    and restored_item.pixel_sha256 not in first_index_for_hash
                ):
                    first_index_for_hash[restored_item.pixel_sha256] = idx
            for idx in pending_indices:
                if cancelled():
                    break
                ph = compute_frame_pixel_sha256(refs[idx])
                pixel_hashes[idx] = ph
                if ph is not None:
                    if ph in first_index_for_hash:
                        canonical_for_index[idx] = first_index_for_hash[ph]
                    else:
                        first_index_for_hash[ph] = idx

        work_queue = [idx for idx in pending_indices if idx not in canonical_for_index]
        completed_outcomes: dict[int, tuple[FrameFitResult, Any]] = {}
        next_emit_idx = 0

        def drain_ready() -> bool:
            """Emit all contiguous ready frames in exact deterministic order."""
            nonlocal next_emit_idx
            while next_emit_idx < len(refs):
                if cancelled():
                    return False
                if next_emit_idx in resumed_items:
                    emit_progress(len(run.frame_results), None)
                    item = resumed_items[next_emit_idx]
                    run.frame_results.append(item)
                    publish(item)
                    run.processed_count = len(run.frame_results)
                    emit_progress(len(run.frame_results) - 1, item)
                    next_emit_idx += 1
                    continue
                if next_emit_idx in canonical_for_index:
                    frame = refs[next_emit_idx]
                    ph = pixel_hashes.get(next_emit_idx)
                    emit_progress(len(run.frame_results), None)
                    started_dup = __import__("time").perf_counter()
                    dup_item = (
                        make_duplicate_item(frame, ph, started_t=started_dup)
                        if ph is not None
                        else None
                    )
                    if dup_item is None:
                        # Canonical frame failed or was evicted from streaming cache:
                        # run this frame directly so no frame is ever skipped/fabricated.
                        ok_flag, raw_res, err_msg, tb_text, elapsed_s, worker_telemetry = (
                            _parallel_analyze_worker(analyze_frame, frame, config)
                        )
                        batch_tracker.merge(worker_telemetry, propagate=False)
                        if not ok_flag:
                            dup_item = FrameFitResult(
                                frame=frame,
                                status="failed",
                                error=err_msg,
                                traceback=tb_text,
                                elapsed_s=elapsed_s,
                                pixel_sha256=ph,
                            )
                        else:
                            result_status, quality_reason = _batch_result_status(raw_res)
                            if ph is not None:
                                raw_res = _attach_dedup_metadata(
                                    raw_res,
                                    frame,
                                    is_duplicate_frame=False,
                                    duplicate_of_frame_id=None,
                                    pixel_sha256=ph,
                                )
                            dup_item = FrameFitResult(
                                frame=frame,
                                result=raw_res,
                                status=result_status,
                                error=quality_reason if result_status == "failed" else None,
                                diagnostic=quality_reason if result_status == "warning" else None,
                                elapsed_s=elapsed_s,
                                is_duplicate_frame=False,
                                duplicate_of_frame_id=None,
                                pixel_sha256=ph,
                            )
                            remember_dedup_result(ph, dup_item, raw_res)
                    run.frame_results.append(dup_item)
                    publish(dup_item)
                    run.processed_count = len(run.frame_results)
                    emit_progress(len(run.frame_results) - 1, dup_item)
                    if checkpoint_file is not None:
                        save_checkpoint()
                    next_emit_idx += 1
                    continue
                if next_emit_idx in completed_outcomes:
                    emit_progress(len(run.frame_results), None)
                    item, raw_res = completed_outcomes.pop(next_emit_idx)
                    if dedup_enabled:
                        remember_dedup_result(pixel_hashes.get(next_emit_idx), item, raw_res)
                    run.frame_results.append(item)
                    publish(item)
                    run.processed_count = len(run.frame_results)
                    emit_progress(len(run.frame_results) - 1, item)
                    if checkpoint_file is not None:
                        save_checkpoint()
                    next_emit_idx += 1
                    continue
                break
            return True

        def _record_parallel_outcome(
            idx: int,
            ok_flag: bool,
            raw_res: Any,
            err_msg: str | None,
            tb_text: str | None,
            elapsed_s: float,
        ) -> None:
            frame = refs[idx]
            ph = pixel_hashes.get(idx) if dedup_enabled else None
            if not ok_flag:
                item = FrameFitResult(
                    frame=frame,
                    status="failed",
                    error=err_msg,
                    traceback=tb_text,
                    elapsed_s=elapsed_s,
                    pixel_sha256=ph,
                )
                completed_outcomes[idx] = (item, None)
            else:
                result_status, quality_reason = _batch_result_status(raw_res)
                if dedup_enabled and ph is not None:
                    raw_res = _attach_dedup_metadata(
                        raw_res,
                        frame,
                        is_duplicate_frame=False,
                        duplicate_of_frame_id=None,
                        pixel_sha256=ph,
                    )
                item = FrameFitResult(
                    frame=frame,
                    result=raw_res,
                    status=result_status,
                    error=quality_reason if result_status == "failed" else None,
                    diagnostic=quality_reason if result_status == "warning" else None,
                    elapsed_s=elapsed_s,
                    is_duplicate_frame=False,
                    duplicate_of_frame_id=None,
                    pixel_sha256=ph,
                )
                completed_outcomes[idx] = (item, raw_res)

        if len(work_queue) <= 1:
            # Avoid spawning a Windows worker pool for 0 or 1 unique un-resumed frames.
            actual_workers_used = 1
            for idx in work_queue:
                if cancelled():
                    break
                ok_flag, raw_res, err_msg, tb_text, elapsed_s, worker_telemetry = (
                    _parallel_analyze_worker(analyze_frame, refs[idx], config)
                )
                batch_tracker.merge(worker_telemetry, propagate=False)
                _record_parallel_outcome(idx, ok_flag, raw_res, err_msg, tb_text, elapsed_s)
            if not drain_ready():
                run.cancelled = True
                emit_progress(len(run.frame_results), None)
                mark_cancelled_tail(len(run.frame_results))
        else:
            use_process_pool = _can_pickle_for_process_pool(analyze_frame, config)
            executor_cls = ProcessPoolExecutor if use_process_pool else ThreadPoolExecutor
            pool_workers = max(1, min(effective_workers, len(work_queue)))
            actual_workers_used = pool_workers
            # Keep 2x pool_workers in flight so workers stay saturated without
            # over-buffering large 2D PipelineResult pickles in Windows pipes.
            max_in_flight = max(pool_workers * 2, 4)
            queue_pos = 0

            executor_kwargs: dict[str, Any] = {"max_workers": pool_workers}
            if use_process_pool:
                pool_policy = resolve_compute_policy()
                cached_caps = (
                    detect_compute_capabilities()
                    if pool_policy.requested_backend != "cpu"
                    else None
                )
                executor_kwargs["initializer"] = worker_process_initializer
                executor_kwargs["initargs"] = (
                    pool_policy.requested_backend,
                    pool_policy.device_spec,
                    cached_caps,
                )

            with executor_cls(**executor_kwargs) as executor:
                in_flight: dict[Any, int] = {}

                def fill_window() -> None:
                    nonlocal queue_pos
                    while (
                        queue_pos < len(work_queue)
                        and len(in_flight) < max_in_flight
                        and not cancelled()
                    ):
                        idx = work_queue[queue_pos]
                        queue_pos += 1
                        fut = executor.submit(_parallel_analyze_worker, analyze_frame, refs[idx], config)
                        in_flight[fut] = idx

                fill_window()
                while next_emit_idx < len(refs):
                    if not drain_ready():
                        run.cancelled = True
                        for fut in list(in_flight):
                            fut.cancel()
                        emit_progress(len(run.frame_results), None)
                        mark_cancelled_tail(len(run.frame_results))
                        break
                    if next_emit_idx >= len(refs):
                        break
                    if not in_flight:
                        fill_window()
                        if not in_flight:
                            if cancelled():
                                run.cancelled = True
                                emit_progress(len(run.frame_results), None)
                                mark_cancelled_tail(len(run.frame_results))
                            break
                    done, _ = wait(in_flight.keys(), return_when=FIRST_COMPLETED)
                    for fut in done:
                        idx = in_flight.pop(fut)
                        try:
                            ok_flag, raw_res, err_msg, tb_text, elapsed_s, worker_telemetry = (
                                fut.result()
                            )
                            batch_tracker.merge(worker_telemetry, propagate=True)
                        except Exception as exc:  # noqa: BLE001 - isolate pool crash per frame
                            ok_flag = False
                            raw_res = None
                            err_msg = f"{type(exc).__name__}: {exc}"
                            tb_text = traceback_module.format_exc()
                            elapsed_s = 0.0
                        _record_parallel_outcome(idx, ok_flag, raw_res, err_msg, tb_text, elapsed_s)
                    fill_window()
    else:
        previous_result: Any = None
        previous_frame_key: str | None = None
        prefetch_executor: Any = None
        prefetch_futures: dict[int, Any] = {}
        prefetch_lookahead = 2
        if mode == "warm_start" and len(refs) > 1:
            from concurrent.futures import ThreadPoolExecutor

            prefetch_executor = ThreadPoolExecutor(max_workers=2)

        def _schedule_prefetch(start_idx: int) -> None:
            if prefetch_executor is None or cancelled():
                return
            end_idx = min(len(refs), start_idx + prefetch_lookahead)
            for next_idx in range(start_idx, end_idx):
                if next_idx in prefetch_futures:
                    continue
                target_ref = refs[next_idx]
                if dedup_enabled:
                    prefetch_futures[next_idx] = prefetch_executor.submit(
                        compute_frame_pixel_sha256, target_ref
                    )
                else:
                    prefetch_futures[next_idx] = prefetch_executor.submit(
                        _prefetch_frame_file, target_ref.path
                    )

        try:
            for frame_index, frame in enumerate(refs):
                if cancelled():
                    run.cancelled = True
                    emit_progress(len(run.frame_results), None)
                    mark_cancelled_tail(len(run.frame_results))
                    break
                emit_progress(len(run.frame_results), None)
                if cancelled():
                    run.cancelled = True
                    emit_progress(len(run.frame_results), None)
                    mark_cancelled_tail(len(run.frame_results))
                    break
                _schedule_prefetch(frame_index + 1)
                item = restore_checkpoint_item(frame, frame_index)
                if item is not None:
                    prefetch_futures.pop(frame_index, None)
                    run.frame_results.append(item)
                    if dedup_enabled and item.pixel_sha256:
                        remember_dedup_result(item.pixel_sha256, item, item.result)
                    if mode == "warm_start":
                        seed = _warm_start_seed(item.result)
                        if seed is not None:
                            previous_result = seed
                            previous_frame_key = frame.key
                    publish(item)
                    emit_progress(len(run.frame_results) - 1, item)
                    continue

                initial = previous_result if mode == "warm_start" else None
                lineage = previous_frame_key if mode == "warm_start" and previous_frame_key else None
                started = __import__("time").perf_counter()

                pixel_hash: str | None = None
                if dedup_enabled:
                    pref_fut = prefetch_futures.pop(frame_index, None)
                    if pref_fut is not None:
                        try:
                            pixel_hash = pref_fut.result()
                        except Exception:
                            pixel_hash = compute_frame_pixel_sha256(frame)
                    else:
                        pixel_hash = compute_frame_pixel_sha256(frame)
                    if pixel_hash is not None:
                        dup_item = make_duplicate_item(
                            frame, pixel_hash, lineage=lineage, started_t=started
                        )
                        if dup_item is not None:
                            if mode == "warm_start":
                                seed = _warm_start_seed(dup_item.result)
                                if seed is not None:
                                    previous_result = seed
                                    previous_frame_key = frame.key
                            run.frame_results.append(dup_item)
                            publish(dup_item)
                            run.processed_count = len(run.frame_results)
                            emit_progress(len(run.frame_results) - 1, dup_item)
                            if checkpoint_file is not None:
                                save_checkpoint()
                            continue
                else:
                    prefetch_futures.pop(frame_index, None)

                try:
                    with track_compute_execution(workers_used=1) as frame_tracker:
                        try:
                            result = _call_analyzer(
                                analyze_frame,
                                frame,
                                initial,
                                warm_start=mode == "warm_start",
                                config=config,
                            )
                        finally:
                            batch_tracker.merge(frame_tracker, propagate=False)
                except AnalysisCancelled:
                    run.cancelled = True
                    emit_progress(len(run.frame_results), None)
                    mark_cancelled_tail(len(run.frame_results))
                    break
                except Exception as exc:
                    item = FrameFitResult(
                        frame=frame,
                        status="failed",
                        error=f"{type(exc).__name__}: {exc}",
                        traceback=traceback_module.format_exc(),
                        warm_start_from=lineage,
                        elapsed_s=__import__("time").perf_counter() - started,
                        pixel_sha256=pixel_hash,
                    )
                    # Crucially, previous_result is unchanged.  A failed frame must
                    # never seed the next warm-start fit.
                else:
                    result_status, quality_reason = _batch_result_status(result)
                    if dedup_enabled and pixel_hash is not None:
                        result = _attach_dedup_metadata(
                            result,
                            frame,
                            is_duplicate_frame=False,
                            duplicate_of_frame_id=None,
                            pixel_sha256=pixel_hash,
                        )
                    item = FrameFitResult(
                        frame=frame,
                        result=result,
                        status=result_status,
                        error=quality_reason if result_status == "failed" else None,
                        diagnostic=quality_reason if result_status == "warning" else None,
                        warm_start_from=lineage,
                        elapsed_s=__import__("time").perf_counter() - started,
                        is_duplicate_frame=False,
                        duplicate_of_frame_id=None,
                        pixel_sha256=pixel_hash,
                    )
                    if dedup_enabled:
                        remember_dedup_result(pixel_hash, item, result)
                    if mode == "warm_start":
                        seed = _warm_start_seed(result)
                        if seed is not None:
                            previous_result = seed
                            previous_frame_key = frame.key
                run.frame_results.append(item)
                publish(item)
                run.processed_count = len(run.frame_results)
                emit_progress(len(run.frame_results) - 1, item)
                if checkpoint_file is not None:
                    save_checkpoint()
        finally:
            if prefetch_executor is not None:
                prefetch_executor.shutdown(wait=False, cancel_futures=True)

    run.processed_count = sum(item.status != "skipped" for item in run.frame_results)
    run.elapsed_s = __import__("time").perf_counter() - started_batch
    run.compute_runtime = batch_tracker.summary(workers_used=actual_workers_used)
    if checkpoint_file is not None:
        save_checkpoint()
    return run


analyze_batch = run_batch
batch_analyze = run_batch


class BatchAnalyzer:
    """Reusable object wrapper for GUI/CLI dependency injection."""

    def __init__(
        self,
        analyze_frame: Callable[..., Any],
        *,
        mode: Literal["independent", "warm_start"] = "independent",
        config: Any = None,
    ) -> None:
        self.analyze_frame = analyze_frame
        self.mode = mode
        self.config = config

    def run(self, frames: Iterable[Any] | Any, **kwargs: Any) -> BatchRunResult:
        kwargs.setdefault("mode", self.mode)
        kwargs.setdefault("config", self.config)
        return run_batch(frames, self.analyze_frame, **kwargs)


BatchRunner = BatchAnalyzer


__all__ = [
    "BatchAnalyzer",
    "BatchRunResult",
    "BatchRunner",
    "FrameFitResult",
    "FrameRef",
    "analyze_batch",
    "batch_analyze",
    "build_frame_refs",
    "compute_frame_pixel_sha256",
    "config_fingerprint",
    "discover_frames",
    "input_fingerprint",
    "make_frame_refs",
    "natural_sort_key",
    "parse_frame_range",
    "read_checkpoint",
    "resolve_frame_refs",
    "run_batch",
    "select_frame_refs",
    "write_checkpoint",
]
