"""Raw dataset import: ENVI companion pairing + the one-file import routine.

The GUI copies the selected file(s) into the project and runs
``io.import_dataset``. ENVI datasets are *pairs* — a ``.hdr`` header plus a
data file (``.raw`` / ``.img`` / ``.bil`` / ``.bsq`` / extension-less) — so
importing the header alone would leave a dangling reference, while importing
both separately would produce two duplicate cubes. The helpers here make the
selection unambiguous before any work starts.
"""

from __future__ import annotations

import hashlib
import re
import shutil
from pathlib import Path
from typing import Any

from plant_hsi.core.artifact import ArtifactKind, ArtifactRef, compute_file_hash
from plant_hsi.core.project import Project

# Extensions an ENVI header may point at (``data file = scene.raw``).
_ENVI_DATA_SUFFIXES = (".raw", ".img", ".bil", ".bsq", ".dat", ".tif", ".tiff")
_ENVI_HEADER_SUFFIX = ".hdr"


def envi_companions(path: Path) -> list[Path]:
    """Return files that must sit next to ``path`` for ENVI to open it.

    For a ``.hdr`` header this reads the ``data file`` / ``filename`` entry
    and also falls back to conventional same-stem names. For a data file it
    returns the sibling ``.hdr``. Non-ENVI files return an empty list.
    """
    p = Path(path)
    suffix = p.suffix.lower()

    if suffix == _ENVI_HEADER_SUFFIX:
        stem = p.with_suffix("")
        candidates: list[Path] = []
        try:
            text = p.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            text = ""
        for match in re.finditer(
            r"^\s*(?:data\s*file|filename)\s*=\s*(.+)$", text, re.MULTILINE | re.IGNORECASE
        ):
            name = match.group(1).split("#")[0].strip().strip("{}").strip()
            if not name:
                continue
            declared = p.parent / name
            candidates.append(declared)
            if not declared.suffix:
                candidates.extend(Path(f"{declared}{ext}") for ext in _ENVI_DATA_SUFFIXES)
        candidates.extend(stem.with_suffix(ext) for ext in _ENVI_DATA_SUFFIXES)
        candidates.append(stem)  # extension-less ENVI data file

        out: list[Path] = []
        seen: set[Path] = set()
        for cand in candidates:
            resolved = cand.resolve()
            if resolved in seen or cand == p:
                continue
            seen.add(resolved)
            if cand.is_file():
                out.append(cand)
        return out

    for header in (Path(f"{p}{_ENVI_HEADER_SUFFIX}"), p.with_suffix(_ENVI_HEADER_SUFFIX)):
        if header.is_file():
            return [header]
    return []


def group_import_files(files: list[Path]) -> list[tuple[Path, list[Path]]]:
    """Collapse an ENVI header/data selection into one import per dataset.

    Returns ``[(primary, companions), ...]``. When the user selects both
    ``scene.hdr`` and ``scene.raw`` the header owns the pair, so only one
    import runs. Non-ENVI files are passed through untouched.
    """
    selected = {f.resolve() for f in files}
    consumed: set[Path] = set()
    groups: list[tuple[Path, list[Path]]] = []

    for path in files:
        resolved = path.resolve()
        if resolved in consumed:
            continue
        companions = envi_companions(path)
        if path.suffix.lower() != _ENVI_HEADER_SUFFIX:
            header = next(
                (c for c in companions if c.suffix.lower() == _ENVI_HEADER_SUFFIX), None
            )
            if header is not None and header.resolve() in selected:
                consumed.add(resolved)  # the header will import this pair
                continue
        group = [path, *companions]
        consumed.update(item.resolve() for item in group)
        groups.append((path, companions))

    return groups


def _group_destinations(
    src: Path, companions: list[Path], directory: Path, stem: str
) -> list[Path]:
    """Name every member of a dataset group after the same stem.

    Keeping one shared stem is essential for ENVI: ``spectral`` locates the
    data file next to the header by stem, not by the header's ``data file``
    entry.
    """
    destinations = [directory / f"{stem}{src.suffix}"]
    for companion in companions:
        if companion.name == src.stem or companion.name.startswith(f"{src.stem}."):
            name = f"{stem}{companion.name[len(src.stem):]}"
        else:
            name = f"{stem}{companion.suffix}"
        destinations.append(directory / name)
    return destinations


def _copy_dataset_group(
    prj: Project, src: Path, companions: list[Path]
) -> tuple[Path, list[Path], str]:
    """Copy a dataset group, disambiguating same-name, different-content files."""
    sources = [src, *companions]
    directory = prj.root / "datasets"
    directory.mkdir(parents=True, exist_ok=True)
    source_hashes = {source: compute_file_hash(source) for source in sources}
    if companions:
        combined = hashlib.sha256()
        for source in sources:
            combined.update(source_hashes[source].encode("ascii"))
        raw_hash = f"sha256:{combined.hexdigest()}"
    else:
        raw_hash = source_hashes[src]
    stem = src.stem

    def destinations() -> list[Path]:
        return _group_destinations(src, companions, directory, stem)

    def has_conflict(paths: list[Path]) -> bool:
        for source, destination in zip(sources, paths, strict=True):
            if not destination.exists():
                continue
            if destination.is_dir() or compute_file_hash(destination) != source_hashes[source]:
                return True
        return False

    targets = destinations()
    if has_conflict(targets):
        digest = raw_hash.split(":", 1)[-1]
        base = f"{src.stem}_{digest[:8]}"
        suffix = 0
        while has_conflict(targets):
            stem = base if suffix == 0 else f"{base}_{suffix}"
            suffix += 1
            targets = destinations()

    for source, destination in zip(sources, targets, strict=True):
        if not destination.exists():
            shutil.copy2(source, destination)
    return targets[0], targets[1:], raw_hash


def import_raw_file(
    prj: Project,
    src: Path,
    companions: list[Path] | None = None,
    wl_params: dict[str, Any] | None = None,
) -> int:
    """Copy one raw dataset (and its companions) into ``prj`` and import it.

    Returns 1 when a new CUBE was produced, 0 when the source was already
    imported (hash match on the primary file and any companions).
    """
    companions = companions or []
    dst, companion_dsts, raw_hash = _copy_dataset_group(prj, src, companions)
    existing = next(
        (
            a
            for a in prj.list_artifacts()
            if a.kind == ArtifactKind.RAW and a.hash == raw_hash
        ),
        None,
    )
    if existing is None:
        existing = ArtifactRef(
            id="",
            kind=ArtifactKind.RAW,
            name=src.name,
            uri=dst.relative_to(prj.root).as_posix(),
            hash=raw_hash,
            size=dst.stat().st_size,
            metadata={"companions": [c.name for c in companion_dsts]},
        )
        prj.add_artifact(existing)

    result = prj.run_step("io.import_dataset", [existing], params=wl_params or None)
    if result.skipped:
        return 0
    if not result.ok:
        raise RuntimeError(result.run.error)
    return 1
