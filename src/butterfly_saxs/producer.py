"""Content identities for calculation and presentation reuse, without a cache."""
from __future__ import annotations

from collections.abc import Mapping
import hashlib
from importlib import metadata
from pathlib import Path
import platform


# The reviewed compact writer and scalar-list copy specialization preserve
# checkpoint values and durability. Every accepted predecessor and current
# batch/builder is source-pinned; other sources, dependencies and analyzers
# must match exactly. Unknown later edits continue to fail closed.
_COMPACT_CHECKPOINT_BATCH_SHA256 = frozenset({
    "8c250c808b433d29f337060e23b2b7ae387223810c231bb8752109f8ba0b7dbc",
    "b9cebc04cdc0021de1fb202787e1be79e09318faa68b940d80c4f565cb2e4e05",
})
_PREVIOUS_COMPACT_CHECKPOINT_SOURCES = frozenset({
    # Before and after switching the process pool to spawn, LF and CRLF.
    # All other calculation hashes and dependency versions must still match.
    ("59d48e4eea99156778e16144d066a104779a49ef4c14acc2afeca48fc6a21496", "9d6f4dda5c891fd93b9969a3a141fc335c3ca627cbff73d31943ae0c95181383"),
    ("0ef6777655fbf447187434c6ddbd16271e5bafe97a04bfa067c35d64d9466c3c", "15e147e6000df2168127508b83a996411ef1f44e4e443054b7db81ccd8928ceb"),
    ("8c250c808b433d29f337060e23b2b7ae387223810c231bb8752109f8ba0b7dbc", "9d6f4dda5c891fd93b9969a3a141fc335c3ca627cbff73d31943ae0c95181383"),
    ("b9cebc04cdc0021de1fb202787e1be79e09318faa68b940d80c4f565cb2e4e05", "15e147e6000df2168127508b83a996411ef1f44e4e443054b7db81ccd8928ceb"),
    ('88db55573794b6f98ea0eedea998cbe12aafba0c4cdc7ab9be90931fe22af9e9', 'fa7bc9250dd8af849a0a45980e3537e651c1f4f68a66c50cd619a688701df145'),
    ('56e387c44681532539585d4051b7f8e61b4819276561dff5fa8009642ab21d77', '0ff804228c2cb7e06f00f759fd2b892aae5e1138b6dd03fd5fb13b8600859d35'),
    ('d7597a2daa437577c3bab935825405cde87d53642f782231031541cfe7341428', '869afa78dfa39e57f9a11b7612a6183a89fd42e154e028654884214890652cf1'),
    ('251a28278620099c46a0f6a28423faafb1ff6c9eb9d55307076622124eee599a', '8a9f78ef594741b8ae99aeefddc271a28cdd1608b2b46bb16176f4fe775434a4'),
    ("ef6238070ec330b5e585270692c60a74329e3752cc13582f31897be525237e0d", "ece30c4a0b985fb0f62b1d7b1bd580fc41c6f09de15af0f276c5dbc9544a655d"),
    ("4e424ac36a0006acdb1883aa11b3d4b571ff4284d26cf0fcaf05b52426d9b572", "e479cd669d4b3eb88c89dd5ff1caf972945f14aab0cb957c22752b6559bfe62a"),
    ("2c5aab4a065f3e1328eee1beccb8cbe918f13446f79657a7d81a5fecc856acfe", "81b94845dd17d7d71ac1e82a12b9d1f26079d5aeef9e938d58f6d11dc80a2b2c"),
    ("8647f887723d2bc4d9e6e425d95f896fcff9ae34314f2bf85a513823fdd610c4", "39440ba78e13379132cc0d05a03de8c831cf9f82f6ff2660d4ebc5259a002562"),
    ("24397a5b1e1a42dfa944e96f3bd3b7c806f6a72f4b294a6cdb31a18a0e46f696", "4a79ac625a5532324788e75c75eb48f1dc975b5ebf0ca0b1c1c7822fb3c3e584"),
    ("591075a8af41bc7a8147b96af6c1303e4ff85418b9d866eaf0cf4a6b04eac315", "8189d6c90654e5cb6777e8407b91c448a525bf10137c3bf0c4449cd891490cb7"),
    ("245a4d97c55ad028a69b8690422078465c6bd2153b2dffbddeedb85f211f01de", "6df7f1ba052cfef67b5a0bec027a78ed71c178ca55bfc2adc3dda3feea7987be"),
    ("2af9e72a526ee7a888f174a4ec83bcf66b5c16a3b3126e8751ddbe61bb9fc841", "dcdeb736798d129fed063d5dfd87e5e8146587904f8d9bd0bd03bae83168017d"),
    ("2af9e72a526ee7a888f174a4ec83bcf66b5c16a3b3126e8751ddbe61bb9fc841", "b6cf64dddd948a365865fda92db167895a3aa441c828b04e3c01650079c0c3c1"),
    ("245a4d97c55ad028a69b8690422078465c6bd2153b2dffbddeedb85f211f01de", "ea6218cc9d2eb7d2e1d6b195524b6a3d0bc2313e6ae90e212b39c5ded36dfc2f"),
    ("2af9e72a526ee7a888f174a4ec83bcf66b5c16a3b3126e8751ddbe61bb9fc841", "7784695603cc4c3b38b72bc7220bfbfddfeea0c08ac3e9188f2567295895e454"),
    ("a5023894dc74a02d371945b139960ff5464648e575a77c1e5a5d6b0577fc001d", "b9090eab160d7c61ee9d57120340d99aedea9747d99f980fc13c60ad52d27d38"),
    ("c3dba90df45a1542f78745858b12ee06266694e56d8d9f915a57f9f6e5d2f29b", "deaf8f965621826cc58ae978514c0e4a49a73e6bd4af4f0d2177f05e13eb587a"),
})
_PRETTY_CHECKPOINT_SOURCES = frozenset({
    ("9d2451115cdd219bf26118b62f930a9ba350dc6237ee408d6fd81fa0c7a3c0fa", "e87ce353aaf1b07ef85c13243a9e1ffc7fd60f0034d03582a160c787fa891544"),
    ("bb12be937d5b105fd81714923ae9413f3388ab45d97c1b7578461b489cb7c9e3", "ff5cc51d19ca4438b0073b83e0741cc43791ded7656556b70259e515fc713049"),
})
_CHECKPOINT_COMPATIBILITY_SOURCE_SHA256 = "76d2136427cf2953b599d5370304fb6be794176efaf4e4ccf55881888051ce30"

# Subpackages that never participate in detector/reciprocal-space calculation.
_NON_CALCULATION_PACKAGES = frozenset({
    "ui",
    "lamellar",
    "preflight",
    "delivery",
    "_cli",
    "__pycache__",
})

# Subpackages still excluded when computing headless report/presentation identity.
_PRESENTATION_EXCLUDED_PACKAGES = frozenset({
    "ui",
    "preflight",
    "delivery",
    "_cli",
    "__pycache__",
})

# Top-level presentation, export, CLI-contract, validation-gate, and I/O utility
# modules excluded from calculation identity (unknown/new core modules and
# calculation subpackages such as physics/ and tracing/ remain included).
_NON_CALCULATION_MODULES = frozenset({
    "__init__.py",
    "__main__.py",
    "cli_contract.py",
    "doctor.py",
    "service.py",
    "campaign.py",
    "project.py",
    "export.py",
    "_export_schema.py",
    "csv_utils.py",
    "output_lock.py",
    "path_contract.py",
    "path_utils.py",
    "file_identity.py",
    "serialization.py",
    "report.py",
    "report_figures.py",
    "report_measurements.py",
    "comparison_report.py",
    "publication.py",
    "publication_export.py",
    "publication_geometry.py",
    "publication_models.py",
    "publication_render.py",
    "visualization.py",
    "composite_figures.py",
    "figure_support.py",
    "fit_overlays.py",
    "font_support.py",
    "journal_style.py",
    "annotation_pack.py",
    "manual_evidence.py",
    "p3_gate.py",
    "p4_quality.py",
    "p4_validation.py",
    "benchmark_arcs.py",
    "benchmark_initialization.py",
    "benchmark_sequence.py",
    "benchmark_t1.py",
    "benchmark_t2.py",
    "sequence_diagnostics.py",
    "uncertainty_validation.py",
    "validation.py",
    "lamellar.py",
})

_NON_CALCULATION_PREFIXES = (
    "report",
    "delivery",
    "benchmark",
    "publication",
    "lamellar_",
    "preflight",
    "doctor",
)


def _reviewed_checkpoint_builder_hash(source: bytes) -> str | None:
    """Pin the compatibility builder without a self-referential source hash.

    Only the digest declaration is omitted. Any change to identity collection,
    compatibility rules, or their allowed source hashes disables the legacy
    upgrade until the new builder has been reviewed and pinned explicitly.
    """
    lines = source.replace(b"\r\n", b"\n").splitlines(keepends=True)
    prefix = b"_CHECKPOINT_COMPATIBILITY_SOURCE_SHA256 = "
    if sum(line.startswith(prefix) for line in lines) != 1:
        return None
    reviewed = b"".join(line for line in lines if not line.startswith(prefix))
    if hashlib.sha256(reviewed).hexdigest() != _CHECKPOINT_COMPATIBILITY_SOURCE_SHA256:
        return None
    return hashlib.sha256(source).hexdigest()


_REVIEWED_CHECKPOINT_BUILDER_SHA256 = _reviewed_checkpoint_builder_hash(Path(__file__).read_bytes())


def calculation_producers_compatible(previous: object, current: object) -> bool:
    """Accept an exact producer or the explicitly verified checkpoint-only upgrade.

    Actual source hashes remain in new receipts; this does not rewrite or
    pretend that new code has the old identity. ``producer.py`` itself only
    constructs/checks these identities and contains no scientific computation.
    Exporter/presentation identities keep their independent strict checks.
    """
    if previous == current:
        return True
    if not isinstance(previous, Mapping) or not isinstance(current, Mapping):
        return False
    old_sources, new_sources = previous.get("sources"), current.get("sources")
    if not isinstance(old_sources, Mapping) or not isinstance(new_sources, Mapping):
        return False
    if (_REVIEWED_CHECKPOINT_BUILDER_SHA256 is None
            or new_sources.get("producer.py") != _REVIEWED_CHECKPOINT_BUILDER_SHA256):
        return False
    new_batch = new_sources.get("batch.py")
    old_pair = (old_sources.get("batch.py"), old_sources.get("producer.py"))
    if not isinstance(new_batch, str) or new_batch not in _COMPACT_CHECKPOINT_BATCH_SHA256:
        return False
    if not all(isinstance(value, str) for value in old_pair) or old_pair not in (_PRETTY_CHECKPOINT_SOURCES | _PREVIOUS_COMPACT_CHECKPOINT_SOURCES):
        return False
    sources = dict(new_sources)
    for name in ("batch.py", "producer.py"):
        sources[name] = old_sources[name]
    return previous == {**current, "sources": sources}


def iter_calculation_source_files(
    package_root: Path | None = None,
    *,
    presentation: bool = False,
) -> list[tuple[str, Path]]:
    """Return deterministic ``(posix_relpath, path)`` pairs for calculation/presentation hashing."""
    folder = Path(__file__).parent if package_root is None else Path(package_root)
    excluded_packages = (
        _PRESENTATION_EXCLUDED_PACKAGES if presentation else _NON_CALCULATION_PACKAGES
    )
    entries: list[tuple[str, Path]] = []
    for path in folder.rglob("*.py"):
        if not path.is_file():
            continue
        rel_parts = path.relative_to(folder).parts
        if any(part == "__pycache__" or part.startswith(".") for part in rel_parts):
            continue
        if len(rel_parts) > 1 and rel_parts[0] in excluded_packages:
            continue
        if not presentation:
            if len(rel_parts) == 1 and (
                path.name in _NON_CALCULATION_MODULES
                or path.name.startswith(_NON_CALCULATION_PREFIXES)
            ):
                continue
            if "figure" in path.stem:
                continue
        entries.append((path.relative_to(folder).as_posix(), path))
    entries.sort(key=lambda item: item[0])
    return entries


def producer_identity(*, presentation: bool = False) -> dict:
    """Bind reuse to installed source bytes and relevant dependency versions.

    Presentation-only edits must not invalidate calculated detector results.
    Calculation subpackages (e.g. ``physics/``, ``tracing/``)
    and unknown/new modules are included conservatively in the calculation set.
    No identity is reused between calls or stored outside the existing receipts.
    """
    sources = {
        rel_posix: hashlib.sha256(path.read_bytes()).hexdigest()
        for rel_posix, path in iter_calculation_source_files(presentation=presentation)
    }
    versions = {"python": platform.python_version()}
    names = ("numpy", "scipy", "pyFAI", "fabio", "h5py", "tifffile", "PyYAML", "pillow")
    if presentation:
        names += ("matplotlib",)
    for name in names:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return {"sources": sources, "versions": versions}


def exporter_identity() -> dict:
    """Bind serialized artifacts and the native evolution plot to their writer.

    Keep this separate from calculation identity so a writer change can
    regenerate tables from verified fits without repeating scientific work.
    """
    identity = producer_identity()
    folder = Path(__file__).parent
    for name in (
        "export.py",
        "_export_schema.py",
        "visualization.py",
        "font_support.py",
        "figure_support.py",
    ):
        path = folder / name
        if path.is_file():
            identity["sources"][name] = hashlib.sha256(path.read_bytes()).hexdigest()
    for name in ("matplotlib", "pillow"):
        try:
            identity["versions"][name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            identity["versions"][name] = None
    return identity
