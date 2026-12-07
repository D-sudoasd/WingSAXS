"""Machine-readable CLI contract for agents and automation.

Scientific payloads keep their existing field names.  This module only adds
stable envelopes, error objects, and operator guidance.  It is standard-library
only so ``bsaxs describe`` and ``bsaxs doctor`` can start when NumPy/SciPy are
missing.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from . import __version__

INSPECT_SCHEMA = "lamellarsaxs2d.inspect.v1"
ANALYSIS_SUMMARY_SCHEMA = "lamellarsaxs2d.analysis_summary.v1"
BATCH_RUN_SCHEMA = "lamellarsaxs2d.batch_run.v1"
REPORT_SCHEMA = "wingsaxs.analysis_report.v1"
MANIFEST_INIT_SCHEMA = "wingsaxs.manifest_init.v1"
ADVISE_SCHEMA = "wingsaxs.advise.v1"
CAMPAIGN_RUN_SCHEMA = "wingsaxs.campaign_run.v1"
SYNTHETIC_SCHEMA = "lamellarsaxs2d.synthetic.v1"
PROJECT_RUN_SCHEMA = "lamellarsaxs2d.project_run.v2"
AGENT_MANIFEST_SCHEMA = "lamellarsaxs2d.agent_manifest.v1"
CLI_ERROR_SCHEMA = "lamellarsaxs2d.cli_error.v1"

EXIT_CODES = {
    "0": "Completed; required quality gates passed (or the command has no quality gate).",
    "1": "Completed with WARN, quality FAIL, partial batch failure, or cancellation; evidence kept.",
    "2": "Input, usage, selector, unit, mask, PONI, or output-overwrite error; do not treat as a result.",
}

INVARIANTS = (
    "success=True and solver_status=success are not scientific acceptance.",
    "pixel-q never becomes a physical period; load a PONI before reporting L in nm.",
    "Do not fabricate missing butterfly quadrants or opposite-side arcs.",
    "Keep bound-limited or extrapolated ellipse values as labelled candidates; do not copy ring L into Ln.",
    "Do not overwrite outputs without an explicit --force; --force never applies to raw inputs.",
    "Identify (trace) then Evaluate; --full2d is a separate empirical intensity model.",
    "geometry-only analysis must not silently start full2d.",
    "Lamellar reports use a parameterized geometry schematic: for observed direction beta, the matching fitted ellipse branch supplies the conditional period 2*pi/R(beta); keep Ln_from_minor_axis=2*pi/b as a separate global reference, and leave ambiguous branch matches without an invented directional period.",
    "JSON stdout is strict (no NaN/Infinity). Human diagnostics stay on stderr.",
)

_SCHEMA_BY_COMMAND = {
    "inspect": INSPECT_SCHEMA,
    "analyze": ANALYSIS_SUMMARY_SCHEMA,
    "batch": BATCH_RUN_SCHEMA,
    "report": REPORT_SCHEMA,
    "init-manifest": MANIFEST_INIT_SCHEMA,
    "advise": ADVISE_SCHEMA,
    "campaign": CAMPAIGN_RUN_SCHEMA,
    "synthetic": SYNTHETIC_SCHEMA,
    "project": PROJECT_RUN_SCHEMA,
}


def tool_info() -> dict[str, str]:
    return {
        "name": "WingSAXS",
        "distribution": "butterfly-saxs",
        "import": "butterfly_saxs",
        "version": str(__version__),
        "cli": "bsaxs",
    }


def error_code_for(exc: BaseException) -> str:
    name = type(exc).__name__
    mapping = {
        "FileExistsError": "output_exists",
        "FileNotFoundError": "input_not_found",
        "IsADirectoryError": "input_not_found",
        "NotADirectoryError": "input_not_found",
        "PermissionError": "os_error",
        "PipelineError": "pipeline_error",
        "ProjectConfigError": "project_config",
        "PreflightError": "preflight_error",
        "PathContractError": "path_contract",
        "AnalysisCancelled": "cancelled",
        "ValueError": "value_error",
        "OSError": "os_error",
    }
    return mapping.get(name, "error")


def cli_error_payload(
    exc: BaseException,
    *,
    exit_code: int,
    command: str | None = None,
    code: str | None = None,
) -> dict[str, Any]:
    """Strict JSON error envelope for stdout. Human text still goes to stderr."""

    return {
        "schema_version": CLI_ERROR_SCHEMA,
        "ok": False,
        "exit_code": int(exit_code),
        "command": command,
        "tool": tool_info(),
        "error": {
            "type": type(exc).__name__,
            "code": code or error_code_for(exc),
            "message": str(exc),
            "stage": getattr(exc, "stage", None),
        },
        "agent": {
            "scientific_acceptance": False,
            "next": [
                "Read error.code and error.message; do not retry with --force unless code is output_exists and the target is generated output.",
                "If the command contract is unknown, run `bsaxs describe COMMAND` or `bsaxs COMMAND --help`; reuse it for unchanged installed code.",
                "If the CLI cannot import, run `bsaxs-doctor --json` (or `bsaxs doctor --json`).",
            ],
        },
    }


def usage_error_payload(message: str) -> dict[str, Any]:
    return cli_error_payload(
        RuntimeError(message),
        exit_code=2,
        code="usage_error",
    )


def _mapping(value: Any) -> dict[str, Any]:
    return dict(value) if isinstance(value, Mapping) else {}


def _flag_map(report: Mapping[str, Any]) -> dict[str, Any]:
    flags = report.get("flags")
    return _mapping(flags)


def _pixel_q(report: Mapping[str, Any]) -> bool:
    flags = _flag_map(report)
    if flags.get("uncalibrated_pixel_q") is True:
        return True
    unit = str(report.get("q_unit") or "")
    if unit == "pixel-q":
        return True
    geometry = report.get("geometry")
    if isinstance(geometry, Mapping) and str(geometry.get("q_unit") or "") == "pixel-q":
        return True
    qmap = report.get("qmap")
    if isinstance(qmap, Mapping) and str(qmap.get("q_unit") or "") == "pixel-q":
        return True
    return False


def _publication_state(report: Mapping[str, Any]) -> str | None:
    for source in (
        report.get("butterfly"),
        report.get("ellipse_fit"),
        _mapping(report.get("observables")).get("butterfly"),
        _mapping(report.get("observables")).get("ellipse"),
    ):
        payload = _mapping(source)
        quality = payload.get("quality")
        if isinstance(quality, Mapping):
            publication = quality.get("publication") or quality.get("publication_state")
            if publication:
                return str(publication)
            status = str(quality.get("status") or "").upper()
            if status in {"FAIL", "FAILED", "INVALID"}:
                return "fail"
        status = str(payload.get("measurement_status") or payload.get("publication") or "")
        if status:
            return status
    return None


def agent_guidance(
    command: str,
    report: Mapping[str, Any],
    *,
    exit_code: int | None = None,
    quality_gate_reason: str | None = None,
) -> dict[str, Any]:
    """Operator hints derived from a completed JSON report. Never a scientific verdict."""

    pixel_q = _pixel_q(report)
    publication = _publication_state(report)
    next_steps: list[str] = []
    if command == "inspect":
        if pixel_q:
            next_steps.append("Provide --poni before interpreting q*, L ring, or any spacing as physical.")
        next_steps.append(
            "bsaxs analyze INPUT --ridge-method butterfly_curvature "
            "--ellipse-preset standard --butterfly-stage evaluate"
        )
        next_steps.append("Do not pass --full2d unless an empirical whole-pixel intensity model is explicitly requested.")
    elif command == "analyze":
        if quality_gate_reason:
            next_steps.append(f"Quality diagnostics: {quality_gate_reason}. Inspect retained estimates, confidence and reasons; refine the mask, q window or constraints where indicated.")
        if publication == "ring":
            next_steps.append("Use the independently measured ring period and inspect the constrained ellipse candidates separately.")
        if pixel_q:
            next_steps.append("Result is pixel-q; do not convert to nm without a PONI.")
        next_steps.append("Treat solver success as an engineering status, not scientific acceptance.")
    elif command == "batch":
        failed = report.get("n_failed")
        if isinstance(failed, int) and failed > 0:
            next_steps.append("Inspect failed frames in stdout JSON and the output directory; remaining frames were isolated.")
        if report.get("n_warning"):
            next_steps.append("Warning frames retain estimates and diagnostics; compare their candidate values and confidence across the sequence.")
        if report.get("blocked_stage") == "preflight":
            next_steps.append("Read preflight/preflight.json; fitting did not start.")
        elif report.get("unattended"):
            next_steps.append("Read preflight/preflight.json and frame_summary.csv; require complete NPZ metadata before using the batch evidence.")
        if report.get("cancelled"):
            next_steps.append("The batch was cancelled; resume only with the same inputs and scientific configuration.")
        next_steps.append("Keep PONI, mask, q-window, and config identical across the series.")
    elif command == "synthetic":
        next_steps.append("Synthetic arrays are empirical fixtures with pixel-q unless a PONI is supplied later.")
        next_steps.append("bsaxs analyze OUTPUT.npz --ridge-method butterfly_curvature; use inspect first only when its diagnostics inform the analysis settings.")
    elif command == "project":
        next_steps.append("Prefer `bsaxs batch` when you need streaming CSV/JSON/NPZ longitudinal exports.")
    elif command == "report":
        next_steps.append("Review the generated index, summary and figures alongside the source NPZ exports.")
    elif command == "init-manifest":
        next_steps.append("Inspect the generated manifest CSV; missing timestamps stay empty and are never fabricated.")
        next_steps.append("Pass the manifest to `bsaxs batch --manifest MANIFEST` or reference it in a campaign TOML.")
    elif command == "advise":
        if pixel_q:
            next_steps.append("Provide --poni so recommended q windows and spacing bounds use calibrated physical q.")
        next_steps.append("Advisor recommendations are pre-fit diagnostics, not scientific acceptance; apply validated q-window, beamstop mask, and workflow preset in `bsaxs analyze` or `bsaxs batch`.")
    elif command == "campaign":
        failed = report.get("n_failed")
        if isinstance(failed, int) and failed > 0:
            next_steps.append("Inspect failed sample records in campaign_summary.json; remaining samples were isolated.")
        if report.get("n_warning"):
            next_steps.append("Warning samples retain estimates and diagnostics; review each sample summary and QC remediation.")
        next_steps.append("Run `bsaxs report OUTPUT_ROOT --journal-style nature` to build cross-sample comparison reports without refitting.")
    else:
        next_steps.append("If the required command is unknown, use `bsaxs describe`; otherwise reuse its known contract.")

    return {
        "scientific_acceptance": False,
        "pixel_q": pixel_q,
        "publication": publication,
        "quality_gate_reason": quality_gate_reason,
        "exit_code": exit_code,
        "next": next_steps,
        "do_not": [
            "Treat success=True as scientific acceptance.",
            "Invent a physical period from pixel-q.",
            "Overwrite outputs without --force.",
            "Mirror missing quadrants into observed arcs.",
            "Copy ring L into the Ln column.",
        ],
    }


def annotate_report(
    report: Mapping[str, Any],
    *,
    command: str,
    exit_code: int | None = None,
    quality_gate_reason: str | None = None,
) -> dict[str, Any]:
    """Copy a scientific payload and add contract fields without dropping keys."""

    annotated = dict(report)
    annotated.setdefault("schema_version", _SCHEMA_BY_COMMAND.get(command, AGENT_MANIFEST_SCHEMA))
    annotated.setdefault("result_type", command)
    annotated.setdefault("tool", tool_info())
    annotated["agent"] = agent_guidance(
        command,
        annotated,
        exit_code=exit_code,
        quality_gate_reason=quality_gate_reason,
    )
    return annotated


def agent_manifest(command: str | None = None) -> dict[str, Any]:
    """Return the catalog, or one command's contract on demand."""

    report = {
        "schema_version": AGENT_MANIFEST_SCHEMA,
        "ok": True,
        "tool": tool_info(),
        "python": {">=": "3.11", "<": "3.14", "supported_range": ">=3.11,<3.14"},
        "entry_points": [
            "bsaxs",
            "python -m butterfly_saxs",
            "bsaxs-doctor",
            "bsaxs-gui",
        ],
        "exit_codes": EXIT_CODES,
        "invariants": list(INVARIANTS),
        "defaults": {
            "ridge_method": "radial_peak",
            "recommended_ridge_method": "butterfly_curvature",
            "recommended_ellipse_preset": "standard",
            "recommended_butterfly_stage": "evaluate",
            "workflow_presets": ["annular", "curvature", "sector", "butterfly_pub"],
            "journal_styles": ["default", "nature", "nature_comm", "science", "macromolecules"],
            "intensity_modes": ["calibrated", "raw"],
            "overwrite": False,
        },
        "recommended_agent_workflow": [
            "When the environment is new, dependencies changed, or imports fail: bsaxs doctor --json; reuse a successful check for the same environment.",
            "When a command contract is unknown: bsaxs describe COMMAND (or bsaxs COMMAND --help); reuse the contract for unchanged installed code.",
            "When a synthetic reproduction is needed: bsaxs synthetic --shape 128x128 -o synthetic.npz; a working real-data task does not require a synthetic rehearsal.",
            "When frame diagnostics are needed to choose settings: bsaxs inspect INPUT; otherwise analyze the selected input directly.",
            "For a single-frame measurement: bsaxs analyze INPUT --ridge-method butterfly_curvature "
            "--ellipse-preset standard --butterfly-stage evaluate --butterfly-resamples 0",
            "For an explicitly requested package audit: bsaxs preflight PACKAGE --manifest MANIFEST --poni PONI --mask MASK -o results/preflight; unattended batch already performs its own preflight.",
            "For unattended fitting: bsaxs batch 'PACKAGE/images/*.edf' --unattended PACKAGE --manifest PACKAGE/manifest.csv --poni PACKAGE/geometry.poni --mask PACKAGE/mask.npy -o results/unattended_001 --stream --report --package",
            "For an existing batch's figures or delivery: bsaxs report OUTPUT or bsaxs package OUTPUT; reuse exports without rerunning inspect, preflight or fitting.",
        ],
        "commands": [
            {
                "name": "package",
                "purpose": "Index/ZIP existing batch exports or a sample parent directory; --resume reuses unchanged archives without fitting or drawing.",
                "stdout": "wingsaxs.delivery.v1",
                "exit_codes": {"0": "Delivery completed.", "1": "Delivery completed with retained warnings or missing outputs; open its index.", "2": EXIT_CODES["2"]},
            },
            {
                "name": "report",
                "purpose": "Read existing batch exports without refitting to create intensity statistics, fit diagnostics, ellipse candidates, parameterized lamellar geometry summaries and frame/sequence figures; accepts one batch directory or a parent containing sample directories. Supports optional --journal-style {default,nature,nature_comm,science,macromolecules}. For each retained observed q-direction beta, ellipse mode reports conditional period 2*pi/R(beta) from the corresponding fitted branch; it keeps Ln_from_minor_axis=2*pi/b separate.",
                "stdout": REPORT_SCHEMA,
                "options": {
                    "journal_style": ["default", "nature", "nature_comm", "science", "macromolecules"],
                },
                "artifacts": {
                    "inputs": "Existing results.npz, frame_summary.csv and fit-detail exports; no refitting.",
                    "outputs": {
                        "tables": [
                            "radial_profiles.csv",
                            "angular_profiles.csv",
                            "normal_profiles.csv",
                            "stored_profile_samples.csv",
                            "array_catalog.csv",
                            "fit_diagnostics_long.csv",
                            "ellipse_candidates.csv",
                            "frame_measurements.csv",
                            "parameter_changes.csv",
                            "lamellar_parameters.csv",
                            "lamellar_directions.csv",
                            "lamellar_period_by_angle.csv",
                            "lamellar_radial_peaks.csv",
                            "lamellar_changes.csv",
                        ],
                        "figures": "Per-frame SAXS/lamellar geometry figures and sequence plots under the generated report folder; PNG/SVG/PDF or TIFF according to requested formats.",
                        "entry_points": "Index and report_summary.json paths are listed in the command outputs object.",
                        "frame_data": ["measurements.json", "polar_measurements.npz", "fit_details.json", "lamellar_analysis.json", "lamellar_geometry.npz when a scene is available"],
                        "collection_outputs": ["analysis_reports.html", "analysis_report_summary.json", "collection_parameters.csv", "collection_measurements.csv", "collection_lamellar_parameters.csv"],
                    },
                    "lamellar_morphology": {
                        "defaults": {"mode": "multi", "period_source": "ellipse"},
                        "settings": "Pass JSON/TOML with --lamellar-settings for report or --report-lamellar-settings for batch --report; thickness_ratio, width_ratio, depth_ratio and stack/layout controls are editable assumptions.",
                        "interpretation": "Each retained observed direction beta gets conditional period 2*pi/R(beta) from its corresponding fitted ellipse branch. Ln_from_minor_axis=2*pi/b remains a separate global reference. Lamellar-normal directions come from observed q-angle/support records and are not inferred from ellipse theta; ambiguous branch matches have no fabricated directional period. Uncalibrated q yields relative geometry units only.",
                        "limits": "Geometry is a parameter-driven schematic; assumed thickness and box dimensions are not fitted microstructure. It does not provide a unique microscopic or three-dimensional reconstruction and does not run full2d.",
                    },
                },
                "exit_codes": EXIT_CODES,
            },
            {
                "name": "verify-delivery",
                "purpose": "Read-only freshness check of the explicitly selected closeout receipt's top-level bindings; no historical recursion or scientific acceptance.",
                "stdout": "wingsaxs.delivery-bindings.v1",
                "exit_codes": {"0": "Selected bindings match current files.", "1": "A named file is missing, stale or changed during reading.", "2": EXIT_CODES["2"]},
            },
            {
                "name": "describe",
                "purpose": "Print the catalog, or use describe COMMAND for only that command's contract.",
                "stdout": AGENT_MANIFEST_SCHEMA,
                "exit_codes": {"0": EXIT_CODES["0"], "2": EXIT_CODES["2"]},
            },
            {
                "name": "doctor",
                "purpose": "Stdlib environment, CPU, and GPU/OpenCL/CUDA readiness diagnostics (+ optional --benchmark); same as bsaxs-doctor.",
                "stdout": "doctor JSON when --json, otherwise text",
                "options": {
                    "benchmark": "Measure live GPU vs CPU 2D SAXS speedup and float64 parity.",
                    "benchmark_repeats": "Number of timed repetitions per benchmark kernel (default 3).",
                    "compute": ["auto", "gpu", "opencl", "cuda", "cpu"],
                    "gpu_device": "auto|<platform>:<device>|<cuda_idx>|<name_substr>",
                },
                "exit_codes": {
                    "0": "Environment ready.",
                    "1": "Required dependency or Python version missing.",
                },
            },
            {
                "name": "inspect",
                "purpose": "Read-only frame/q-space diagnostics. Pass --recommend for advisor guidance and optional --beamstop-radius-px for an in-memory beamstop mask. No ellipse publication.",
                "stdout": INSPECT_SCHEMA,
                "options": {
                    "recommend": "Attach advisor diagnostics when butterfly_saxs.auto_advisor is available.",
                    "beamstop_radius_px": "Optional in-memory beamstop exclusion radius in pixels (non-negative float) or 'auto'; raw mask files stay unchanged.",
                },
                "exit_codes": {"0": EXIT_CODES["0"], "2": EXIT_CODES["2"]},
            },
            {
                "name": "advise",
                "purpose": "Read-only smart parameter, beamstop shadow, q-window, and Friedel symmetry advisor for one frame; does not fit or grant scientific acceptance.",
                "stdout": ADVISE_SCHEMA,
                "options": {
                    "image": "Input 2D frame path (--image or positional).",
                    "poni": "Optional PONI calibration path.",
                    "mask": "Optional external mask path.",
                    "image_dataset": "Optional HDF5/NPZ image dataset selector.",
                    "image_frame_index": "Optional zero-based frame index.",
                    "nominal_draw_axis_deg": "Nominal specimen draw axis in degrees (default 90.0).",
                    "bright_axis_convention": "Expected bright bridge axis convention: 'draw' (default) or 'reference' (perpendicular to draw axis).",
                },
                "exit_codes": {"0": EXIT_CODES["0"], "2": EXIT_CODES["2"]},
            },
            {
                "name": "init-manifest",
                "purpose": "Discover naturally sorted image frames or HDF5 stacks and write a validated manifest CSV without fabricating missing timestamps.",
                "stdout": MANIFEST_INIT_SCHEMA,
                "options": {
                    "input": "Source directory or HDF5/image file (--input).",
                    "output": "Destination manifest CSV path (--output; requires --force to overwrite).",
                    "dataset": "Optional HDF5/NPZ dataset path.",
                    "pattern": "Optional glob pattern for directory discovery (default '*').",
                    "recursive": "Recurse into subdirectories when set.",
                    "sha256": "Compute optional per-file SHA-256 content digests.",
                },
                "exit_codes": {"0": EXIT_CODES["0"], "2": EXIT_CODES["2"]},
            },
            {
                "name": "campaign",
                "purpose": "Orchestrate multi-sample batch analysis from a campaign TOML with per-sample failure isolation, optional --beamstop-radius-px, --deduplicate-frames, --workers (max_workers), and strict JSON summary.",
                "stdout": CAMPAIGN_RUN_SCHEMA,
                "options": {
                    "config": "Campaign TOML path (--config or positional).",
                    "output": "Campaign output root directory (--output; requires --force to overwrite non-empty directory).",
                    "force": "Allow overwriting existing campaign outputs.",
                    "continue_on_error": "Isolate per-sample failures by default; pass --fail-fast to stop after first failed sample.",
                    "journal_style": ["default", "nature", "nature_comm", "science", "macromolecules"],
                    "beamstop_radius_px": "Optional in-memory beamstop exclusion radius in pixels (non-negative float) or 'auto'; raw mask files stay unchanged.",
                    "deduplicate_frames": "Reuse computed results for exact SHA-256 pixel-identical frames while preserving source-frame identity and sequence order.",
                    "workers": "Parallel sample worker count (mapped to max_workers >= 1 or 'auto', default 'auto') with deterministic summary order.",
                    "compute": ["auto", "gpu", "opencl", "cuda", "cpu"],
                    "gpu_device": "auto|<platform>:<device>|<cuda_idx>|<name_substr>",
                },
                "presets": ["annular", "curvature", "sector", "butterfly_pub"],
                "exit_codes": EXIT_CODES,
            },
            {
                "name": "analyze",
                "purpose": "Single-frame geometry measurement; supports optional --preset {annular,curvature,sector,butterfly_pub}, --beamstop-radius-px, --uncertainty-dataset, --include-physics, --intensity-mode {calibrated,raw}, and --bright-axis-convention {draw,reference}; --full2d is optional and separate.",
                "stdout": ANALYSIS_SUMMARY_SCHEMA,
                "options": {
                    "preset": ["annular", "curvature", "sector", "butterfly_pub"],
                    "beamstop_radius_px": "Optional in-memory beamstop exclusion radius in pixels (non-negative float) or 'auto'; raw mask files stay unchanged.",
                    "uncertainty_dataset": "Optional HDF5/EDF-companion statistical uncertainty dataset path or 'auto' (e.g. /entry/data/uncertainty/statistical).",
                    "include_physics": "Attach additive 2D SAXS physics summary (azimuthal harmonics/C2-bridge + 4-lobe, radial coarsening, streak width, window-bounded Q_win).",
                    "intensity_mode": ["calibrated", "raw"],
                    "bright_axis_convention": ["draw", "reference"],
                    "compute": ["auto", "gpu", "opencl", "cuda", "cpu"],
                    "gpu_device": "auto|<platform>:<device>|<cuda_idx>|<name_substr>",
                },
                "exit_codes": EXIT_CODES,
            },
            {
                "name": "batch",
                "purpose": "Independent or quality-gated warm-start series; supports optional --preset, --beamstop-radius-px, --uncertainty-dataset, --include-physics, --intensity-mode {calibrated,raw}, --bright-axis-convention {draw,reference}, --deduplicate-frames, --workers (max_workers, default auto), --compute, --gpu-device, and --report-journal-style; --stream writes longitudinal exports, --report analyzes exports, and --package builds delivery ZIP.",
                "stdout": BATCH_RUN_SCHEMA,
                "options": {
                    "preset": ["annular", "curvature", "sector", "butterfly_pub"],
                    "beamstop_radius_px": "Optional in-memory beamstop exclusion radius in pixels (non-negative float) or 'auto'; raw mask files stay unchanged.",
                    "uncertainty_dataset": "Optional HDF5 statistical uncertainty dataset path or 'auto'.",
                    "include_physics": "Attach extended 2D saxs_physics observables (azimuthal harmonics, C2-bridge+4-lobe fit, radial coarsening, Q_win, and perpendicular streak width).",
                    "intensity_mode": ["calibrated", "raw"],
                    "bright_axis_convention": ["draw", "reference"],
                    "deduplicate_frames": "Reuse computed results for exact SHA-256 pixel-identical frames while preserving source-frame identity and sequence positions.",
                    "workers": "Parallel worker count (mapped to max_workers >= 1 or 'auto', default 'auto') for mode=independent; warm_start uses sequential fits with CPU I/O prefetch.",
                    "compute": ["auto", "gpu", "opencl", "cuda", "cpu"],
                    "gpu_device": "auto|<platform>:<device>|<cuda_idx>|<name_substr>",
                    "report_journal_style": ["default", "nature", "nature_comm", "science", "macromolecules"],
                },
                "exit_codes": EXIT_CODES,
            },
            {
                "name": "synthetic",
                "purpose": "Write a reproducible empirical butterfly fixture (pixel-q).",
                "stdout": SYNTHETIC_SCHEMA,
                "exit_codes": {"0": EXIT_CODES["0"], "2": EXIT_CODES["2"]},
            },
            {
                "name": "preflight",
                "purpose": "Read-only package/PONI/mask/unit gate. Does not fit.",
                "stdout": "lamellarsaxs2d.result.v1",
                "exit_codes": EXIT_CODES,
            },
            {
                "name": "project",
                "purpose": "Run a TOML project; default envelope is project_run.v2.",
                "stdout": PROJECT_RUN_SCHEMA,
                "exit_codes": EXIT_CODES,
            },
            {
                "name": "benchmark",
                "purpose": "Generate the explicitly selected synthetic T1/T2 benchmark evidence; not a prerequisite for an existing-data task.",
                "stdout": "JSON with suite and manifests",
                "exit_codes": {"0": EXIT_CODES["0"], "2": EXIT_CODES["2"]},
            },
            {
                "name": "annotation-pack",
                "purpose": "Prepare observed-frame annotation candidates for human review.",
                "stdout": "JSON with output_directory, candidate_count, status and human_consensus",
                "exit_codes": {"0": EXIT_CODES["0"], "2": EXIT_CODES["2"]},
            },
            {
                "name": "p3-status",
                "purpose": "Evaluate selected P3 evidence and thresholds without granting scientific acceptance.",
                "stdout": "P3 report with exit_code",
                "exit_codes": EXIT_CODES,
            },
            {
                "name": "p4-evaluate",
                "purpose": "Run explicitly requested P4 engineering validation; scientific review remains separate.",
                "stdout": "JSON with stage, engineering_status, scientific_status, p4_go_no_go and outputs",
                "exit_codes": EXIT_CODES,
            },
            {
                "name": "gui",
                "purpose": "Open the workbench. Prefer bsaxs-gui on Windows pythonw.",
                "stdout": "none",
                "exit_codes": {"0": "Window closed normally.", "1": "Start-up failure; see launcher.log."},
            },
        ],
        "documentation": {
            "agents": "AGENTS.md",
            "agent_workflow": "docs/agent_workflow_zh.md",
            "user_guide": "docs/user_guide_zh.md",
            "first_run": "docs/first_run_zh.md",
            "result_schema": "docs/validation/result_schema_v1.md",
            "scientific_scope": "docs/scientific_basis_zh.md",
        },
    }
    if command is not None:
        selected = [item for item in report["commands"] if item["name"] == command]
        if not selected:
            raise ValueError(f"unknown catalog command {command!r}; use bsaxs describe for available commands")
        report["commands"] = selected
        report.pop("recommended_agent_workflow")
    return report


__all__ = [
    "ADVISE_SCHEMA",
    "AGENT_MANIFEST_SCHEMA",
    "ANALYSIS_SUMMARY_SCHEMA",
    "BATCH_RUN_SCHEMA",
    "CAMPAIGN_RUN_SCHEMA",
    "CLI_ERROR_SCHEMA",
    "EXIT_CODES",
    "INSPECT_SCHEMA",
    "INVARIANTS",
    "MANIFEST_INIT_SCHEMA",
    "PROJECT_RUN_SCHEMA",
    "REPORT_SCHEMA",
    "SYNTHETIC_SCHEMA",
    "agent_guidance",
    "agent_manifest",
    "annotate_report",
    "cli_error_payload",
    "error_code_for",
    "tool_info",
    "usage_error_payload",
]
