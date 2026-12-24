"""回归：连通域步骤必须拒绝非掩膜输入，并给出可读错误。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("zarr")

from plant_hsi.core.artifact import ArtifactKind, ArtifactRef  # noqa: E402
from plant_hsi.core.project import Project  # noqa: E402
from plant_hsi.io.spec import DatasetSpec, write_zarr  # noqa: E402


def _project_with_cube(tmp_path: Path) -> tuple[Project, ArtifactRef]:
    prj = Project.create(tmp_path / "prj", "cc-guard")
    cube = (np.random.default_rng(0).random((6, 8, 5)) * 0.5 + 0.2).astype(np.float32)
    spec = DatasetSpec(
        source_path="synthetic",
        format="mat",
        shape=cube.shape,
        wavelength_nm=list(np.linspace(400, 900, cube.shape[2])),
    )
    write_zarr(cube, prj.root / "artifacts" / "demo.zarr", spec)
    art = prj.add_artifact(
        ArtifactRef(
            id="",
            kind=ArtifactKind.CUBE,
            name="demo",
            uri="artifacts/demo.zarr",
            metadata={"shape": list(cube.shape)},
        )
    )
    return prj, art


def test_connected_components_rejects_cube_as_mask(tmp_path: Path) -> None:
    prj, cube = _project_with_cube(tmp_path)
    res = prj.run_step("segment.connected_components", [cube], params={"min_area": 5})
    assert res.ok is False
    assert "MASK" in (res.run.error or "")


def test_connected_components_accepts_mask_plus_cube(tmp_path: Path) -> None:
    prj, cube = _project_with_cube(tmp_path)
    mask = np.zeros((6, 8), dtype=np.uint8)
    mask[1:3, 1:4] = 1
    import zarr

    arr = zarr.open_array(
        str(prj.root / "artifacts" / "demo_mask.zarr"),
        mode="w",
        shape=mask.shape,
        dtype="uint8",
    )
    arr[:] = mask
    mask_art = prj.add_artifact(
        ArtifactRef(
            id="",
            kind=ArtifactKind.MASK,
            name="demo_mask",
            uri="artifacts/demo_mask.zarr",
            metadata={"shape": list(mask.shape)},
        )
    )
    res = prj.run_step(
        "segment.connected_components", [mask_art, cube], params={"min_area": 5}
    )
    assert res.ok, res.run.error
    assert any(o.kind == ArtifactKind.SPECTRA for o in res.outputs)
