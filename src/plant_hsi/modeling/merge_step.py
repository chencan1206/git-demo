"""Concatenate several SPECTRA tables into one, keeping provenance."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from plant_hsi.core.artifact import ArtifactKind, ArtifactRef
from plant_hsi.core.registry import Step
from plant_hsi.modeling.step import fingerprint, jsonable, relative_uri
from plant_hsi.modeling.table import (
    LABEL_CANDIDATES,
    load_table,
    resolve_feature_columns,
    sample_ids,
)

_NM_COLUMN = re.compile(r"(?:mean_)?([0-9]+(?:\.[0-9]+)?)\s*nm$", re.IGNORECASE)


def _wavelengths(columns: list[str]) -> list[float] | None:
    """Parse ``mean_400.0nm`` / ``400nm`` headers; ``None`` for ``b0…bN``."""
    values: list[float] = []
    for column in columns:
        match = _NM_COLUMN.fullmatch(str(column).strip())
        if match is None:
            return None
        values.append(float(match.group(1)))
    return values or None


class MergeSpectraStep(Step):
    """Stack SPECTRA tables row-wise so one model can train on them together.

    Inputs must share the same band count; when both tables expose wavelength
    headers, the axes must match too. Rows get a ``source`` column and a
    namespaced ``sample_id`` so a merged table stays traceable.
    """

    name = "spectra.merge"
    input_kinds = [ArtifactKind.SPECTRA]
    output_kinds = [ArtifactKind.SPECTRA]
    # Concatenation preserves input order, so a reversed input list is a
    # different result and must not hit the same cache entry.
    order_sensitive = True

    def _execute(
        self,
        inputs: list[ArtifactRef],
        out_dir: Path,
        project_root: Path,
        params: dict[str, Any],
        seed: int,
    ) -> list[ArtifactRef]:
        if len(inputs) < 2:
            raise ValueError("合并光谱表至少需要 2 个输入")
        root = project_root
        band_columns: list[str] | None = None
        wavelengths: list[float] | None = None
        frames: list[pd.DataFrame] = []

        for art in inputs:
            df = load_table(art.resolve(root))
            label_col = next((c for c in LABEL_CANDIDATES if c in df.columns), None)
            features = resolve_feature_columns(df, label_col or "label")
            table_wl = _wavelengths(features)

            if band_columns is None:
                band_columns, wavelengths = features, table_wl
            else:
                assert band_columns is not None
                if len(features) != len(band_columns):
                    raise ValueError(
                        f"{art.name}：{len(features)} 个波段，与第一个表 "
                        f"{len(band_columns)} 个不一致，无法合并"
                    )
                if (
                    table_wl is not None
                    and wavelengths is not None
                    and not np.allclose(table_wl, wavelengths, atol=1e-6)
                ):
                    raise ValueError(f"{art.name}：波长轴与第一个表不一致，无法按列合并")

            assert band_columns is not None
            block = pd.DataFrame(
                df[features].to_numpy(dtype=np.float64), columns=band_columns
            )
            labels = (
                df[label_col].astype(str).to_numpy()
                if label_col is not None
                else np.full(len(df), "", dtype=object)
            )
            block.insert(0, "label", labels)
            block.insert(
                0,
                "sample_id",
                [f"{art.name}-{sid}" for sid in sample_ids(df)],
            )
            block.insert(0, "source", art.name)
            frames.append(block)

        merged = pd.concat(frames, ignore_index=True)
        fp = fingerprint(self.name, inputs, params, seed)
        out_path = out_dir / f"merged_spectra_{fp}.csv"
        merged.to_csv(out_path, index=False, encoding="utf-8-sig")

        metadata: dict[str, Any] = {
            "format": "csv",
            "n_samples": int(len(merged)),
            "n_bands": len(band_columns),
            "sources": [art.name for art in inputs],
        }
        if wavelengths is not None:
            metadata["wavelength_nm"] = [float(v) for v in wavelengths]

        return [
            ArtifactRef(
                id="",
                kind=ArtifactKind.SPECTRA,
                name=f"merged_spectra_{fp}",
                uri=relative_uri(out_path, root),
                parents=[art.id for art in inputs],
                metadata=jsonable(metadata),
            )
        ]
