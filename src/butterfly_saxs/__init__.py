"""LamellarSAXS2D quantitative 2D SAXS refinement toolkit.

The package root is intentionally dependency-light.  Scientific modules are
imported when their public object is first requested, so ``bsaxs-doctor`` can
diagnose a missing NumPy/SciPy installation instead of failing during package
initialization.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

__version__ = "0.7.0"

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "build_analysis_report": (".report", "build_analysis_report"),
    "export_radial_1d_csv": (".export", "export_radial_1d_csv"),
    "export_frame_radial_1d_csv": (".export", "export_frame_radial_1d_csv"),
    "analyze_lamellar_morphology": (".lamellar_analysis", "analyze_lamellar_morphology"),
    "measure_point": (".local_measurement", "measure_point"),
    "extract_line_profile": (".local_measurement", "extract_line_profile"),
    "measure_roi_orientation": (".local_measurement", "measure_roi_orientation"),
    "measure_azimuthal_profile": (".azimuthal_analysis", "measure_azimuthal_profile"),
    "fit_azimuthal_peaks": (".azimuthal_analysis", "fit_azimuthal_peaks"),
    "simulate_projected_density_fft": (".lamellar_scattering", "simulate_projected_density_fft"),
    "export_lamellar_scattering": (".lamellar_scattering", "export_lamellar_scattering"),
    "analyze_density2d": (".density2d", "analyze_density2d"),
    "inspect_legacy_saxs": (".legacy_saxs", "inspect_legacy_saxs"),
    "PublicationStyle": (".publication_models", "PublicationStyle"),
    "PublicationFigureSpec": (".publication_models", "PublicationFigureSpec"),
    "export_publication_figure": (".publication", "export_publication_figure"),
    "render_publication_figure": (".publication", "render_publication_figure"),
    "LamellarSettings": (".lamellar", "LamellarSettings"),
    "LamellarScene": (".lamellar", "LamellarScene"),
    "build_lamellar_scene": (".lamellar", "build_lamellar_scene"),
    "load_lamellar_sources": (".lamellar", "load_lamellar_sources"),
    "export_lamellar_scene": (".lamellar_export", "export_lamellar_scene"),
    "export_lamellar_sequence": (".lamellar_export", "export_lamellar_sequence"),
    "analyze_butterfly": (".butterfly", "analyze_butterfly"),
    "trace_butterfly_ridges": (".butterfly_ridge", "trace_butterfly_ridges"),
    "fit_arc_ellipses": (".arc_geometry", "fit_arc_ellipses"),
    "AnalysisConfig": (".models", "AnalysisConfig"),
    "AnalysisResult": (".models", "AnalysisResult"),
    "ParameterSet": (".models", "ParameterSet"),
    "ParameterSpec": (".models", "ParameterSpec"),
    "RidgePoint": (".models", "RidgePoint"),
    "LoadedImage": (".io", "LoadedImage"),
    "GeometryMaps": (".geometry", "GeometryMaps"),
    "AnalysisDomain": (".validation", "AnalysisDomain"),
    "AnalysisDomainError": (".validation", "AnalysisDomainError"),
    "ResultSchemaError": (".validation", "ResultSchemaError"),
    "build_analysis_domain": (".validation", "build_analysis_domain"),
    "validate_result_schema": (".validation", "validate_result_schema"),
    "PreflightError": (".preflight", "PreflightError"),
    "run_preflight": (".preflight", "run_preflight"),
    "P3_GATE_SCHEMA_VERSION": (".p3_gate", "P3_GATE_SCHEMA_VERSION"),
    "evaluate_p3_gate": (".p3_gate", "evaluate_p3_gate"),
    "write_p3_gate_report": (".p3_gate", "write_p3_gate_report"),
    "AnalysisCancelled": (".cancellation", "AnalysisCancelled"),
}

_ALIASES: dict[str, str] = {"ImageFrame": "LoadedImage", "QMap": "GeometryMaps"}

__all__ = [
    "build_analysis_report",
    "export_radial_1d_csv",
    "export_frame_radial_1d_csv",
    "analyze_lamellar_morphology",
    "measure_point",
    "extract_line_profile",
    "measure_roi_orientation",
    "measure_azimuthal_profile",
    "fit_azimuthal_peaks",
    "simulate_projected_density_fft",
    "export_lamellar_scattering",
    "analyze_density2d",
    "inspect_legacy_saxs",
    "PublicationStyle",
    "PublicationFigureSpec",
    "export_publication_figure",
    "render_publication_figure",
    "LamellarSettings",
    "LamellarScene",
    "build_lamellar_scene",
    "load_lamellar_sources",
    "export_lamellar_scene",
    "export_lamellar_sequence",
    "analyze_butterfly",
    "trace_butterfly_ridges",
    "fit_arc_ellipses",
    "AnalysisConfig",
    "AnalysisResult",
    "ImageFrame",
    "ParameterSet",
    "ParameterSpec",
    "QMap",
    "RidgePoint",
    "LoadedImage",
    "GeometryMaps",
    "AnalysisDomain",
    "AnalysisDomainError",
    "ResultSchemaError",
    "build_analysis_domain",
    "validate_result_schema",
    "PreflightError",
    "run_preflight",
    "P3_GATE_SCHEMA_VERSION",
    "evaluate_p3_gate",
    "write_p3_gate_report",
    "AnalysisCancelled",
]


def __getattr__(name: str) -> Any:
    target = _ALIASES.get(name, name)
    export = _LAZY_EXPORTS.get(target)
    if export is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attribute = export
    value = getattr(import_module(module_name, __name__), attribute)
    globals()[target] = value
    if name != target:
        globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
