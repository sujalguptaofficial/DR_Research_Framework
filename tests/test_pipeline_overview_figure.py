"""Regression tests for programmatic Figure 1 pipeline diagram generation."""
from __future__ import annotations

from pathlib import Path

from PIL import Image

from src.visualization.pipeline_overview import CANONICAL_THUMBNAIL_IDS, render_pipeline_overview

ROOT = Path(__file__).resolve().parents[1]


def test_render_pipeline_overview_smoke_and_provenance(tmp_path: Path) -> None:
    out_png = tmp_path / "figure1_pipeline_overview.png"
    raw_dir = ROOT / "dataset/raw/train_images"
    has_raw = all((raw_dir / f"{cid}.png").is_file() for cid in CANONICAL_THUMBNAIL_IDS.values())

    info = render_pipeline_overview(
        out_png,
        project_root=ROOT,
        require_times_new_roman=False,
        allow_ci_synthetic_thumbnails=not has_raw,
    )

    assert out_png.is_file()
    assert out_png.stat().st_size > 50_000
    assert info["size"] == [2600, 1860]
    assert info["dpi"] == 400
    assert set(info["thumbnail_provenance"].keys()) == set(CANONICAL_THUMBNAIL_IDS.values())
    if has_raw:
        for digest in info["thumbnail_provenance"].values():
            assert len(digest) == 64 and not digest.startswith("ci-synthetic:")

    with Image.open(out_png) as im:
        assert im.size == (2600, 1860)
        assert im.mode == "RGB"
        dpi = im.info.get("dpi")
        assert dpi is not None and dpi[0] >= 399.0 and dpi[1] >= 399.0
