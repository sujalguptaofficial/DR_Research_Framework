"""Programmatic 400-DPI publication diagram generator for Figure 1.

Generates the end-to-end Diabetic Retinopathy grading architecture figure
purely in Python (Pillow + OpenCV + NumPy) with:
- Cryptographic SHA-256 verification of five authentic clean-training fundus
  photographs from dataset/splits/train_ids.csv (zero validation/test leakage).
- Live five-stage preprocessing thumbnails computed directly through
  src/preprocessing/ modules.
- TrueType Times New Roman typography with rich inline math tokens, zero
  em/en dashes, and automated bounding-box overflow and overlap assertions.
"""
from __future__ import annotations

import csv
import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src.preprocessing.ben_graham import ben_graham
from src.preprocessing.border_crop import crop_image_from_gray
from src.preprocessing.clahe import clahe
from src.preprocessing.normalize import imagenet_normalize
from src.preprocessing.resize import resize_image

CANONICAL_THUMBNAIL_IDS: dict[int, str] = {
    0: "1b3647865779",
    1: "1b329a127307",
    2: "1ae8c165fd53",
    3: "1b495ac025b7",
    4: "1b32e1d775ea",
}

TNR_MAC_DIR = Path("/System/Library/Fonts/Supplemental")
TOKEN_RE = re.compile(r"\[\[(i|b|bi|sub|isub|sup|isup):([^\]]+)\]\]")


@dataclass(frozen=True)
class Rect:
    x0: int
    y0: int
    x1: int
    y1: int
    name: str = ""

    @property
    def w(self) -> int:
        return self.x1 - self.x0

    @property
    def h(self) -> int:
        return self.y1 - self.y0

    @property
    def cx(self) -> int:
        return (self.x0 + self.x1) // 2

    @property
    def cy(self) -> int:
        return (self.y0 + self.y1) // 2


def _resolve_font_paths(require_times_new_roman: bool) -> dict[str, Path]:
    tnr_map = {
        "regular": TNR_MAC_DIR / "Times New Roman.ttf",
        "bold": TNR_MAC_DIR / "Times New Roman Bold.ttf",
        "italic": TNR_MAC_DIR / "Times New Roman Italic.ttf",
        "bold_italic": TNR_MAC_DIR / "Times New Roman Bold Italic.ttf",
    }
    if all(p.is_file() for p in tnr_map.values()):
        return tnr_map
    if require_times_new_roman:
        missing = [str(p) for p in tnr_map.values() if not p.is_file()]
        raise FileNotFoundError(f"Required Times New Roman TrueType fonts missing: {missing}")

    # Cross-platform fallback for Linux CI runs when macOS supplemental fonts are absent
    candidates = [
        (
            Path("/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf"),
            Path("/usr/share/fonts/truetype/liberation/LiberationSerif-Bold.ttf"),
            Path("/usr/share/fonts/truetype/liberation/LiberationSerif-Italic.ttf"),
            Path("/usr/share/fonts/truetype/liberation/LiberationSerif-BoldItalic.ttf"),
        ),
        (
            Path("/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf"),
            Path("/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf"),
            Path("/usr/share/fonts/truetype/dejavu/DejaVuSerif-Italic.ttf"),
            Path("/usr/share/fonts/truetype/dejavu/DejaVuSerif-BoldItalic.ttf"),
        ),
    ]
    for reg, bld, itl, bi in candidates:
        if reg.is_file() and bld.is_file():
            return {
                "regular": reg,
                "bold": bld,
                "italic": itl if itl.is_file() else reg,
                "bold_italic": bi if bi.is_file() else bld,
            }
    import matplotlib

    mpl_fonts = Path(matplotlib.get_data_path()) / "fonts/ttf"
    return {
        "regular": mpl_fonts / "DejaVuSerif.ttf",
        "bold": mpl_fonts / "DejaVuSerif-Bold.ttf",
        "italic": mpl_fonts / "DejaVuSerif-Italic.ttf",
        "bold_italic": mpl_fonts / "DejaVuSerif-BoldItalic.ttf",
    }


class FontCache:
    def __init__(self, paths: dict[str, Path], scale: int) -> None:
        self.paths = paths
        self.scale = scale
        self._cache: dict[tuple[str, int], ImageFont.FreeTypeFont] = {}

    def get(self, style: str, logical_size: int) -> ImageFont.FreeTypeFont:
        key = (style, logical_size)
        if key not in self._cache:
            self._cache[key] = ImageFont.truetype(str(self.paths[style]), logical_size * self.scale)
        return self._cache[key]


def _parse_rich_segments(markup: str, default_bold: bool = False, default_italic: bool = False) -> list[tuple[str, str, str]]:
    """Return list of (text, font_style, vert_mode) tuples."""
    if "\u2013" in markup or "\u2014" in markup:
        raise ValueError(f"Disallowed typographic dash in diagram text: {markup!r}")
    base_style = (
        "bold_italic"
        if (default_bold and default_italic)
        else "bold"
        if default_bold
        else "italic"
        if default_italic
        else "regular"
    )
    out: list[tuple[str, str, str]] = []
    pos = 0
    for m in TOKEN_RE.finditer(markup):
        if m.start() > pos:
            out.append((markup[pos : m.start()], base_style, "normal"))
        kind, payload = m.group(1), m.group(2)
        if kind == "i":
            st = "bold_italic" if default_bold else "italic"
            out.append((payload, st, "normal"))
        elif kind == "b":
            st = "bold_italic" if default_italic else "bold"
            out.append((payload, st, "normal"))
        elif kind == "bi":
            out.append((payload, "bold_italic", "normal"))
        elif kind == "sub":
            st = "bold" if default_bold else "regular"
            out.append((payload, st, "sub"))
        elif kind == "isub":
            st = "bold_italic" if default_bold else "italic"
            out.append((payload, st, "sub"))
        elif kind == "sup":
            st = "bold" if default_bold else "regular"
            out.append((payload, st, "sup"))
        elif kind == "isup":
            st = "bold_italic" if default_bold else "italic"
            out.append((payload, st, "sup"))
        pos = m.end()
    if pos < len(markup):
        out.append((markup[pos:], base_style, "normal"))
    return out


def _measure_rich_line(
    draw: ImageDraw.ImageDraw,
    fonts: FontCache,
    markup: str,
    logical_size: int,
    *,
    default_bold: bool = False,
    default_italic: bool = False,
) -> tuple[float, float]:
    """Return (logical_width, logical_height) of a rich markup line."""
    scale = fonts.scale
    segs = _parse_rich_segments(markup, default_bold=default_bold, default_italic=default_italic)
    total_w = 0.0
    sub_sz = max(20, int(round(logical_size * 0.66)))
    for idx, (txt, st, vmode) in enumerate(segs):
        if not txt:
            continue
        fnt = fonts.get(st, logical_size if vmode == "normal" else sub_sz)
        total_w += draw.textlength(txt, font=fnt) / scale
        if vmode != "normal" and idx + 1 < len(segs) and segs[idx + 1][0]:
            total_w += 2.5
    return total_w, float(logical_size) * 1.16


def _draw_rich_line(
    draw: ImageDraw.ImageDraw,
    fonts: FontCache,
    markup: str,
    x_logical: float,
    y_logical: float,
    logical_size: int,
    color: str,
    *,
    align: str = "left",
    default_bold: bool = False,
    default_italic: bool = False,
) -> float:
    """Draw rich text anchored vertically at top y_logical and return logical width."""
    scale = fonts.scale
    w_log, _ = _measure_rich_line(
        draw, fonts, markup, logical_size, default_bold=default_bold, default_italic=default_italic
    )
    cur_x = x_logical
    if align == "center":
        cur_x = x_logical - w_log / 2.0
    elif align == "right":
        cur_x = x_logical - w_log

    segs = _parse_rich_segments(markup, default_bold=default_bold, default_italic=default_italic)
    sub_sz = max(20, int(round(logical_size * 0.66)))
    # Anchor all runs to a shared baseline (ascent of base regular/bold font)
    base_fnt = fonts.get("bold" if default_bold else "regular", logical_size)
    base_ascent, _ = base_fnt.getmetrics()
    baseline_px = y_logical * scale + base_ascent

    for idx, (txt, st, vmode) in enumerate(segs):
        if not txt:
            continue
        fnt = fonts.get(st, logical_size if vmode == "normal" else sub_sz)
        ascent, _ = fnt.getmetrics()
        if vmode == "normal":
            y_px = baseline_px - ascent
        elif vmode == "sub":
            y_px = baseline_px - ascent + int(round(logical_size * scale * 0.24))
        else:  # sup
            y_px = baseline_px - ascent - int(round(logical_size * scale * 0.34))
        draw.text((cur_x * scale, y_px), txt, font=fnt, fill=color)
        cur_x += draw.textlength(txt, font=fnt) / scale
        if vmode != "normal" and idx + 1 < len(segs) and segs[idx + 1][0]:
            cur_x += 2.5
    return w_log


def _make_synthetic_fundus_bgr(grade: int, size: int = 256) -> np.ndarray:
    """Deterministic fallback fundus-like circular disc used ONLY for headless CI tests."""
    img = np.zeros((size, size, 3), dtype=np.uint8)
    yy, xx = np.ogrid[:size, :size]
    c = size // 2
    r = int(size * 0.44)
    mask = (xx - c) ** 2 + (yy - c) ** 2 <= r * r
    palette = [
        (32, 92, 185),
        (40, 102, 165),
        (36, 96, 178),
        (30, 74, 155),
        (34, 86, 160),
    ]
    img[mask] = palette[grade % len(palette)]
    cv2.circle(img, (int(size * 0.66), int(size * 0.48)), int(size * 0.08), (110, 185, 245), -1)
    return img


def _load_verified_clean_train_thumbnails(
    project_root: Path, allow_ci_synthetic: bool = False
) -> tuple[dict[int, Image.Image], list[tuple[str, str, Image.Image]], dict[str, str]]:
    """Verify SHA-256 provenance of canonical clean-train images and compute thumbnails."""
    splits_dir = project_root / "dataset/splits"
    train_csv = splits_dir / "train_ids.csv"
    val_csv = splits_dir / "validation_ids.csv"
    test_csv = splits_dir / "test_ids.csv"

    with train_csv.open("r", encoding="utf-8", newline="") as f:
        train_map = {row["id_code"]: (int(row["diagnosis"]), row["sha256"]) for row in csv.DictReader(f)}
    with val_csv.open("r", encoding="utf-8", newline="") as f:
        val_ids = {row["id_code"] for row in csv.DictReader(f)}
    with test_csv.open("r", encoding="utf-8", newline="") as f:
        test_ids = {row["id_code"] for row in csv.DictReader(f)}

    raw_dir = project_root / "dataset/raw/train_images"
    raw_bgr_by_grade: dict[int, np.ndarray] = {}
    provenance_hashes: dict[str, str] = {}

    for grade, cid in CANONICAL_THUMBNAIL_IDS.items():
        if cid not in train_map:
            raise AssertionError(f"Thumbnail {cid} is not in clean train_ids.csv")
        if cid in val_ids or cid in test_ids:
            raise AssertionError(f"Thumbnail {cid} overlaps validation or test split")
        rec_grade, expected_sha = train_map[cid]
        if rec_grade != grade:
            raise AssertionError(f"Thumbnail {cid} label mismatch: expected {grade}, got {rec_grade}")

        img_path = raw_dir / f"{cid}.png"
        if img_path.is_file():
            actual_sha = hashlib.sha256(img_path.read_bytes()).hexdigest()
            if actual_sha != expected_sha:
                raise AssertionError(
                    f"SHA-256 mismatch for {cid}: disk={actual_sha} != manifest={expected_sha}"
                )
            bgr = cv2.imread(str(img_path))
            if bgr is None:
                raise RuntimeError(f"OpenCV failed to decode verified image {img_path}")
            raw_bgr_by_grade[grade] = bgr
            provenance_hashes[cid] = actual_sha
        elif allow_ci_synthetic:
            raw_bgr_by_grade[grade] = _make_synthetic_fundus_bgr(grade)
            provenance_hashes[cid] = f"ci-synthetic:{expected_sha}"
        else:
            raise FileNotFoundError(
                f"Verified clean-train raw image not found at {img_path}. "
                "Set allow_ci_synthetic_thumbnails=True only for headless CI tests."
            )

    # Panel 1 thumbnails: border-cropped square RGB views of Grades 0, 1, 3, 4
    raw_thumbs: dict[int, Image.Image] = {}
    for g in (0, 1, 3, 4):
        cropped = crop_image_from_gray(raw_bgr_by_grade[g])
        rgb = cv2.cvtColor(cropped, cv2.COLOR_BGR2RGB)
        raw_thumbs[g] = Image.fromarray(rgb)

    # Panel 4 thumbnails: live deterministic 5-stage preprocessing on Grade 2 (1ae8c165fd53)
    src_g2 = raw_bgr_by_grade[2]
    st_crop = crop_image_from_gray(src_g2)
    st_bg = ben_graham(st_crop, sigma=30)
    st_clahe = clahe(st_bg, clip_limit=2.0, tile_grid_size=(8, 8))
    st_res = resize_image(st_clahe, size=(224, 224))
    st_norm = imagenet_normalize(st_res)
    norm_vis = st_norm - float(st_norm.min())
    if float(norm_vis.max()) > 0.0:
        norm_vis = norm_vis / float(norm_vis.max())
    norm_u8 = (norm_vis * 255.0).clip(0, 255).astype(np.uint8)

    prep_stages = [
        ("Crop", "(> 7)", Image.fromarray(cv2.cvtColor(st_crop, cv2.COLOR_BGR2RGB))),
        ("Graham", "([[i:σ]] = 30)", Image.fromarray(cv2.cvtColor(st_bg, cv2.COLOR_BGR2RGB))),
        ("CLAHE", "(2.0, 8×8)", Image.fromarray(cv2.cvtColor(st_clahe, cv2.COLOR_BGR2RGB))),
        ("Norm", "(224×224)", Image.fromarray(norm_u8)),
    ]
    return raw_thumbs, prep_stages, provenance_hashes


def _paste_rounded_thumb(
    canvas: Image.Image,
    thumb: Image.Image,
    x: int,
    y: int,
    size: int,
    scale: int,
    *,
    radius: int = 12,
    border_color: str = "#334155",
    border_w: int = 2,
) -> None:
    sz_px = size * scale
    rad_px = radius * scale
    # Center-crop to square before resizing so circular retina is never stretched
    tw, th = thumb.size
    side = min(tw, th)
    left = (tw - side) // 2
    top = (th - side) // 2
    sq = thumb.crop((left, top, left + side, top + side)).resize(
        (sz_px, sz_px), Image.Resampling.LANCZOS
    )
    mask = Image.new("L", (sz_px, sz_px), 0)
    mdraw = ImageDraw.Draw(mask)
    mdraw.rounded_rectangle((0, 0, sz_px - 1, sz_px - 1), radius=rad_px, fill=255)
    canvas.paste(sq, (x * scale, y * scale), mask)
    cdraw = ImageDraw.Draw(canvas)
    cdraw.rounded_rectangle(
        (x * scale, y * scale, (x + size) * scale - 1, (y + size) * scale - 1),
        radius=rad_px,
        outline=border_color,
        width=max(1, border_w * scale),
    )


def _draw_card(
    draw: ImageDraw.ImageDraw,
    rect: Rect,
    scale: int,
    *,
    fill: str,
    border: str,
    radius: int = 16,
    border_w: int = 2,
    shadow: bool = True,
    header_h: int = 0,
    header_fill: str | None = None,
    dashed: bool = False,
    left_accent: str | None = None,
) -> None:
    s = scale
    x0, y0, x1, y1 = rect.x0 * s, rect.y0 * s, rect.x1 * s, rect.y1 * s
    rad = radius * s
    if shadow:
        off = 4 * s
        draw.rounded_rectangle((x0 + off, y0 + off, x1 + off, y1 + off), radius=rad, fill="#E2E8F0")

    if dashed:
        draw.rounded_rectangle((x0, y0, x1, y1), radius=rad, fill=fill)
        dash = 16 * s
        gap = 10 * s
        bw = max(1, border_w * s)
        has_hdr = header_h > 0 and bool(header_fill)
        # Top (only when no solid header covers it) and bottom dashed edges
        y_edges = (y1,) if has_hdr else (y0, y1)
        for y_edge in y_edges:
            cx = x0 + rad
            while cx < x1 - rad:
                draw.line([(cx, y_edge), (min(cx + dash, x1 - rad), y_edge)], fill=border, width=bw)
                cx += dash + gap
        # Left and right dashed edges (start below header when solid header present)
        cy_start = (y0 + header_h * s + 4 * s) if has_hdr else (y0 + rad)
        for x_edge in (x0, x1):
            cy = cy_start
            while cy < y1 - rad:
                draw.line([(x_edge, cy), (x_edge, min(cy + dash, y1 - rad))], fill=border, width=bw)
                cy += dash + gap
        # Corner arcs (skip top two arcs when solid header bar occupies the top corners)
        d = 2 * rad
        if not has_hdr:
            draw.arc((x0, y0, x0 + d, y0 + d), 180, 270, fill=border, width=bw)
            draw.arc((x1 - d, y0, x1, y0 + d), 270, 360, fill=border, width=bw)
        draw.arc((x0, y1 - d, x0 + d, y1), 90, 180, fill=border, width=bw)
        draw.arc((x1 - d, y1 - d, x1, y1), 0, 90, fill=border, width=bw)
    else:
        draw.rounded_rectangle((x0, y0, x1, y1), radius=rad, fill=fill, outline=border, width=max(1, border_w * s))

    if header_h > 0 and header_fill:
        hh = header_h * s
        draw.rounded_rectangle((x0, y0, x1, y0 + hh), radius=rad, fill=header_fill)
        draw.rectangle((x0, y0 + hh - rad, x1, y0 + hh), fill=header_fill)
        if not dashed:
            draw.rounded_rectangle((x0, y0, x1, y1), radius=rad, outline=border, width=max(1, border_w * s))
        draw.line([(x0, y0 + hh), (x1, y0 + hh)], fill=border, width=max(1, (border_w - 1) * s))

    if left_accent:
        aw = 10 * s
        draw.rounded_rectangle((x0, y0, x0 + aw + rad, y1), radius=rad, fill=left_accent)
        draw.rectangle((x0 + aw, y0 + border_w * s, x0 + aw + rad, y1 - border_w * s), fill=fill)
        draw.rounded_rectangle((x0, y0, x1, y1), radius=rad, outline=border, width=max(1, border_w * s))


def _draw_arrow_polyline(
    draw: ImageDraw.ImageDraw,
    pts: list[tuple[int, int]],
    scale: int,
    *,
    color: str = "#334155",
    width: int = 3,
    head_len: int = 16,
    head_half_w: int = 9,
) -> None:
    s = scale
    spts = [(x * s, y * s) for x, y in pts]
    # Shorten final segment slightly so shaft ends cleanly inside arrowhead base
    x1, y1 = spts[-2]
    x2, y2 = spts[-1]
    dx = x2 - x1
    dy = y2 - y1
    dist = float(np.hypot(dx, dy))
    if dist < 1e-6:
        return
    ux, uy = dx / dist, dy / dist
    hl = head_len * s
    hw = head_half_w * s
    shaft_end = (x2 - ux * (hl * 0.75), y2 - uy * (hl * 0.75))
    draw.line(spts[:-1] + [shaft_end], fill=color, width=max(1, width * s), joint="curve")
    bx, by = x2 - ux * hl, y2 - uy * hl
    px, py = -uy * hw, ux * hw
    draw.polygon([(x2, y2), (bx + px, by + py), (bx - px, by - py)], fill=color)


def _assert_no_rect_overlaps(rects: Iterable[Rect], group_name: str) -> None:
    rlist = list(rects)
    for i in range(len(rlist)):
        for j in range(i + 1, len(rlist)):
            a, b = rlist[i], rlist[j]
            if a.x0 < b.x1 and a.x1 > b.x0 and a.y0 < b.y1 and a.y1 > b.y0:
                raise AssertionError(
                    f"Layout overlap in {group_name}: {a.name} ({a}) overlaps {b.name} ({b})"
                )


def _draw_centered_lines_in_rect(
    draw: ImageDraw.ImageDraw,
    fonts: FontCache,
    rect: Rect,
    lines: list[tuple[str, int, str, bool, bool]],
    *,
    top_y: int | None = None,
    line_gap: int = 8,
    min_h_pad: int = 10,
    min_v_pad: int = 8,
) -> None:
    """Draw vertically centered (or top_y anchored) rich lines inside rect with overflow assertions."""
    measured = []
    for txt, sz, col, bld, itl in lines:
        if sz < 36:
            raise AssertionError(f"Font size {sz}px violates minimum >= 36px invariant in {rect.name}")
        w_log, h_log = _measure_rich_line(draw, fonts, txt, sz, default_bold=bld, default_italic=itl)
        avail_w = rect.w - 2 * min_h_pad
        if w_log > avail_w:
            raise AssertionError(
                f"Horizontal overflow in {rect.name}: {txt!r} width={w_log:.1f} > avail={avail_w}"
            )
        measured.append((txt, sz, col, bld, itl, w_log, h_log))

    total_h = sum(m[6] for m in measured) + line_gap * max(0, len(measured) - 1)
    if top_y is None:
        cur_y = rect.y0 + (rect.h - total_h) / 2.0
    else:
        cur_y = float(top_y)

    if cur_y < rect.y0 + min_v_pad - 1e-6 or cur_y + total_h > rect.y1 - min_v_pad + 1e-6:
        raise AssertionError(
            f"Vertical overflow in {rect.name}: span=[{cur_y:.1f}, {cur_y + total_h:.1f}] "
            f"outside inner [{rect.y0 + min_v_pad}, {rect.y1 - min_v_pad}]"
        )

    for txt, sz, col, bld, itl, _, h_log in measured:
        _draw_rich_line(
            draw, fonts, txt, rect.cx, cur_y, sz, col, align="center", default_bold=bld, default_italic=itl
        )
        cur_y += h_log + line_gap


def render_pipeline_overview(
    output_path: Path,
    project_root: Path | None = None,
    *,
    require_times_new_roman: bool = False,
    allow_ci_synthetic_thumbnails: bool = False,
) -> dict:
    """Render Figure 1 end-to-end pipeline overview and verify geometry invariants."""
    root = project_root or Path(__file__).resolve().parents[2]
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    raw_thumbs, prep_stages, provenance = _load_verified_clean_train_thumbnails(
        root, allow_ci_synthetic=allow_ci_synthetic_thumbnails
    )
    font_paths = _resolve_font_paths(require_times_new_roman=require_times_new_roman)

    W, H = 2600, 1860
    SCALE = 2
    canvas = Image.new("RGBA", (W * SCALE, H * SCALE), (255, 255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    fonts = FontCache(font_paths, SCALE)

    # -------------------------------------------------------------------------
    # TITLE BANNER
    # -------------------------------------------------------------------------
    title_rect = Rect(40, 14, W - 40, 86, "MainTitle")
    _draw_centered_lines_in_rect(
        draw,
        fonts,
        title_rect,
        [
            (
                "Duplicate-Screened Dual-CNN, Feature-Space SMOTEENN, and Cost-Sensitive LightGBM Grading Pipeline",
                52,
                "#0F172A",
                True,
                False,
            )
        ],
        min_h_pad=8,
        min_v_pad=4,
    )

    # -------------------------------------------------------------------------
    # BAND 1 (y = 104..520): AUDIT, CLEAN SPLITS & 5-STAGE PREPROCESSING
    # -------------------------------------------------------------------------
    b1_y0, b1_y1 = 104, 520
    c1 = Rect(68, b1_y0, 626, b1_y1, "Card1_RawCorpus")
    c2 = Rect(662, b1_y0, 1256, b1_y1, "Card2_IntegrityAudit")
    c3 = Rect(1292, b1_y0, 1812, b1_y1, "Card3_CleanSplits")
    c4 = Rect(1848, b1_y0, 2554, b1_y1, "Card4_Preprocessing")
    _assert_no_rect_overlaps([c1, c2, c3, c4], "Band1")

    # Card 1: Raw APTOS 2019 Corpus
    _draw_card(draw, c1, SCALE, fill="#F8FAFC", border="#475569", header_h=58, header_fill="#E2E8F0")
    _draw_centered_lines_in_rect(
        draw, fonts, Rect(c1.x0, c1.y0, c1.x1, c1.y0 + 58, "C1_Hdr"),
        [("1. Raw APTOS 2019 Corpus", 42, "#0F172A", True, False)], min_v_pad=4,
    )
    _draw_centered_lines_in_rect(
        draw, fonts, Rect(c1.x0, c1.y0 + 64, c1.x1, c1.y0 + 114, "C1_Sub"),
        [("[[i:N]] = 3,662 PNGs (Grades 0 to 4)", 36, "#334155", False, False)], min_v_pad=4,
    )
    thumb_sz = 114
    thumb_gap = 14
    tx0 = c1.cx - (4 * thumb_sz + 3 * thumb_gap) // 2
    ty0 = c1.y0 + 124
    for idx, g in enumerate((0, 1, 3, 4)):
        tx = tx0 + idx * (thumb_sz + thumb_gap)
        _paste_rounded_thumb(canvas, raw_thumbs[g], tx, ty0, thumb_sz, SCALE, radius=12, border_color="#475569")
        _draw_centered_lines_in_rect(
            draw, fonts, Rect(tx - 4, ty0 + thumb_sz + 4, tx + thumb_sz + 4, ty0 + thumb_sz + 52, f"C1_G{g}"),
            [(f"G{g}", 36, "#1E293B", True, False)], min_h_pad=2, min_v_pad=2,
        )
    c1_foot = Rect(c1.x0 + 18, c1.y1 - 110, c1.x1 - 18, c1.y1 - 14, "C1_SplitPill")
    _draw_card(draw, c1_foot, SCALE, fill="#FFFFFF", border="#94A3B8", radius=12, border_w=2, shadow=False)
    _draw_centered_lines_in_rect(
        draw, fonts, c1_foot,
        [
            ("Initial Split (Seed 42):", 36, "#1E293B", True, False),
            ("Train 2,930 | Val 366 | Test 366", 36, "#334155", False, False),
        ],
        line_gap=4, min_h_pad=8, min_v_pad=4,
    )

    # Card 2: Three-Tier Integrity Audit
    _draw_card(draw, c2, SCALE, fill="#F0F6FC", border="#1F4E79", header_h=58, header_fill="#DCE8F5")
    _draw_centered_lines_in_rect(
        draw, fonts, Rect(c2.x0, c2.y0, c2.x1, c2.y0 + 58, "C2_Hdr"),
        [("2. Three-Tier Integrity Audit", 42, "#0F172A", True, False)], min_v_pad=4,
    )
    _draw_centered_lines_in_rect(
        draw, fonts, Rect(c2.x0, c2.y0 + 68, c2.x1, c2.y0 + 276, "C2_Body"),
        [
            ("1. File-byte & RGB SHA-256", 36, "#1E293B", False, False),
            ("2. Purge all 30 conflict groups", 36, "#1E293B", False, False),
            ("3. Inscribed dHash, pHash, NCC,", 36, "#1E293B", False, False),
            ("and 3,072-D cosine screening", 36, "#1E293B", False, False),
        ],
        line_gap=8, min_h_pad=12, min_v_pad=6,
    )
    c2_pill = Rect(c2.x0 + 18, c2.y1 - 122, c2.x1 - 18, c2.y1 - 16, "C2_PurgePill")
    _draw_card(draw, c2_pill, SCALE, fill="#DCE8F5", border="#1F4E79", radius=12, border_w=2, shadow=False)
    _draw_centered_lines_in_rect(
        draw, fonts, c2_pill,
        [
            ("158 Records Purged", 38, "#0F172A", True, False),
            ("47 cross-split, 31 conflict pairs", 36, "#1E293B", False, False),
        ],
        line_gap=6, min_h_pad=8, min_v_pad=6,
    )

    # Card 3: Disjoint Clean Splits
    _draw_card(draw, c3, SCALE, fill="#EEF7F1", border="#2E6B4E", header_h=58, header_fill="#D8EFE0")
    _draw_centered_lines_in_rect(
        draw, fonts, Rect(c3.x0, c3.y0, c3.x1, c3.y0 + 58, "C3_Hdr"),
        [("3. Disjoint Clean Splits", 42, "#14532D", True, False)], min_v_pad=4,
    )
    _draw_centered_lines_in_rect(
        draw, fonts, Rect(c3.x0, c3.y0 + 64, c3.x1, c3.y0 + 118, "C3_Sub"),
        [("[[i:N]] = 3,504 (0 SHA-256 overlap)", 36, "#14532D", True, False)], min_h_pad=8, min_v_pad=4,
    )
    c3_tr = Rect(c3.x0 + 22, c3.y0 + 130, c3.x1 - 22, c3.y0 + 206, "C3_Train")
    c3_va = Rect(c3.x0 + 22, c3.y0 + 220, c3.x1 - 22, c3.y0 + 296, "C3_Val")
    c3_te = Rect(c3.x0 + 22, c3.y0 + 310, c3.x1 - 22, c3.y0 + 394, "C3_Test")
    _assert_no_rect_overlaps([c3_tr, c3_va, c3_te], "Card3_Pills")
    _draw_card(draw, c3_tr, SCALE, fill="#FFFFFF", border="#2E6B4E", radius=12, border_w=2, shadow=False)
    _draw_card(draw, c3_va, SCALE, fill="#FFFFFF", border="#2E6B4E", radius=12, border_w=2, shadow=False)
    _draw_card(draw, c3_te, SCALE, fill="#FDF3E7", border="#B75D12", radius=12, border_w=2, shadow=False)
    _draw_centered_lines_in_rect(draw, fonts, c3_tr, [("Clean Train: [[i:n]] = 2,804", 38, "#0F172A", True, False)], min_v_pad=6)
    _draw_centered_lines_in_rect(draw, fonts, c3_va, [("Clean Val: [[i:n]] = 361", 38, "#1E293B", False, False)], min_v_pad=6)
    _draw_centered_lines_in_rect(draw, fonts, c3_te, [("Locked Test: [[i:n]] = 339", 38, "#9A3412", True, False)], min_v_pad=6)

    # Card 4: Five-Stage Preprocessing
    _draw_card(draw, c4, SCALE, fill="#F8FAFC", border="#475569", header_h=58, header_fill="#E2E8F0")
    _draw_centered_lines_in_rect(
        draw, fonts, Rect(c4.x0, c4.y0, c4.x1, c4.y0 + 58, "C4_Hdr"),
        [("4. Five-Stage Preprocessing", 42, "#0F172A", True, False)], min_v_pad=4,
    )
    _draw_centered_lines_in_rect(
        draw, fonts, Rect(c4.x0, c4.y0 + 66, c4.x1, c4.y0 + 120, "C4_Sub"),
        [("Crop → Graham → CLAHE → 224[[sup:2]] → Norm", 36, "#334155", False, False)], min_v_pad=4,
    )
    p_sz = 140
    p_gap = 28
    px0 = c4.cx - (4 * p_sz + 3 * p_gap) // 2
    py0 = c4.y0 + 132
    for idx, (lbl1, lbl2, pim) in enumerate(prep_stages):
        px = px0 + idx * (p_sz + p_gap)
        _paste_rounded_thumb(canvas, pim, px, py0, p_sz, SCALE, radius=12, border_color="#475569")
        _draw_centered_lines_in_rect(
            draw, fonts, Rect(px - 12, py0 + p_sz + 10, px + p_sz + 12, c4.y1 - 8, f"C4_St{idx}"),
            [
                (lbl1, 36, "#0F172A", True, False),
                (lbl2, 36, "#334155", False, False),
            ],
            line_gap=4, min_h_pad=2, min_v_pad=4,
        )

    # Band 1 horizontal arrows
    _draw_arrow_polyline(draw, [(c1.x1, c1.cy), (c2.x0, c2.cy)], SCALE)
    _draw_arrow_polyline(draw, [(c2.x1, c2.cy), (c3.x0, c3.cy)], SCALE)
    _draw_arrow_polyline(draw, [(c3.x1, c3.cy), (c4.x0, c4.cy)], SCALE)

    # -------------------------------------------------------------------------
    # BAND 2 (y = 594..1262): TRACK A (PRIMARY HOLDOUT) & QUARANTINED TEST PATH
    # -------------------------------------------------------------------------
    b2_y0, b2_y1 = 594, 1262
    track_a = Rect(68, b2_y0, 1812, b2_y1, "TrackA_Container")
    track_q = Rect(1848, b2_y0, 2554, b2_y1, "TrackQ_Container")
    _assert_no_rect_overlaps([track_a, track_q], "Band2_Containers")

    _draw_card(draw, track_a, SCALE, fill="#F8FAFC", border="#1F4E79", header_h=60, header_fill="#1F4E79")
    _draw_centered_lines_in_rect(
        draw, fonts, Rect(track_a.x0, track_a.y0, track_a.x1, track_a.y0 + 60, "TrackA_Hdr"),
        [("Track A: Primary Holdout Representation, Balancing & Meta-Learner Training", 42, "#FFFFFF", True, False)],
        min_v_pad=4,
    )

    _draw_card(draw, track_q, SCALE, fill="#FFFDF9", border="#B75D12", header_h=60, header_fill="#B75D12")
    _draw_centered_lines_in_rect(
        draw, fonts, Rect(track_q.x0, track_q.y0, track_q.x1, track_q.y0 + 60, "TrackQ_Hdr"),
        [("Quarantined Test Inference ([[i:n]] = 339)", 42, "#FFFFFF", True, False)],
        min_v_pad=4,
    )

    # Track A internal cards
    a_res = Rect(94, 678, 642, 804, "A_ResNet50")
    a_den = Rect(94, 824, 642, 950, "A_DenseNet121")
    a_fus = Rect(686, 694, 1218, 934, "A_Fusion")
    a_smt = Rect(1260, 678, 1786, 950, "A_SMOTEENN")
    a_note = Rect(94, 996, 642, 1236, "A_IsolationNote")
    a_lgb = Rect(686, 996, 1786, 1236, "A_LightGBM")
    _assert_no_rect_overlaps([a_res, a_den, a_fus, a_smt, a_note, a_lgb], "TrackA_Cards")

    _draw_card(draw, a_res, SCALE, fill="#DCE8F5", border="#1F4E79", radius=14, shadow=False)
    _draw_centered_lines_in_rect(
        draw, fonts, a_res,
        [
            ("ResNet50 (2-Phase, 30 Ep.)", 39, "#0F172A", True, False),
            ("Headless GAP → 2,048-D", 37, "#1E293B", False, False),
        ],
        line_gap=8, min_h_pad=10, min_v_pad=8,
    )

    _draw_card(draw, a_den, SCALE, fill="#DCE8F5", border="#1F4E79", radius=14, shadow=False)
    _draw_centered_lines_in_rect(
        draw, fonts, a_den,
        [
            ("DenseNet121 (2-Phase, 30 Ep.)", 39, "#0F172A", True, False),
            ("Headless GAP → 1,024-D", 37, "#1E293B", False, False),
        ],
        line_gap=8, min_h_pad=10, min_v_pad=8,
    )

    _draw_card(draw, a_fus, SCALE, fill="#FFFFFF", border="#1F4E79", radius=14, shadow=False)
    _draw_centered_lines_in_rect(
        draw, fonts, a_fus,
        [
            ("Concatenate + [[i:L]][[sub:2]] Normalize", 40, "#0F172A", True, False),
            ("[[i:x]][[sub:norm]] = [[i:x]] / ‖[[i:x]]‖[[sub:2]] in [[b:R]][[sup:3,072]]", 38, "#1E293B", False, False),
            ("Unit hypersphere (‖[[i:x]][[sub:norm]]‖[[sub:2]] = 1)", 36, "#334155", False, False),
        ],
        line_gap=12, min_h_pad=12, min_v_pad=10,
    )

    _draw_card(draw, a_smt, SCALE, fill="#DCE8F5", border="#1F4E79", radius=14, shadow=False)
    _draw_centered_lines_in_rect(
        draw, fonts, a_smt,
        [
            ("Training-Only SMOTEENN", 40, "#0F172A", True, False),
            ("Train: 2,804 → 7,135 → 6,678", 36, "#0F172A", True, False),
            ("SMOTE ([[i:k]] = 5) + ENN ([[i:k]] = 3)", 36, "#1E293B", False, False),
            ("Grade 0 kept; Val/Test untouched", 36, "#334155", False, True),
        ],
        line_gap=10, min_h_pad=10, min_v_pad=10,
    )

    _draw_card(draw, a_note, SCALE, fill="#F1F5F9", border="#64748B", radius=14, shadow=False, dashed=True)
    _draw_centered_lines_in_rect(
        draw, fonts, a_note,
        [
            ("Stage-1 & Holdout Scope", 38, "#1E293B", True, False),
            ("Stage-1 CNNs (2,930/366; 0 test", 36, "#334155", False, False),
            ("overlap) encode Clean Train 2,804.", 36, "#334155", False, False),
            ("For fold-isolated CV, see Track B.", 36, "#1F4E79", True, False),
        ],
        line_gap=8, min_h_pad=10, min_v_pad=10,
    )

    _draw_card(draw, a_lgb, SCALE, fill="#FFFFFF", border="#1F4E79", radius=14, shadow=False, left_accent="#1F4E79")
    _draw_centered_lines_in_rect(
        draw, fonts, Rect(a_lgb.x0 + 14, a_lgb.y0, a_lgb.x1, a_lgb.y1, "A_LGB_Inner"),
        [
            ("Cost-Sensitive LightGBM Meta-Learner (Balanced [[i:n]] = 6,678)", 39, "#0F172A", True, False),
            ("300 stages × 5 classes (1,500 trees), lr = 0.03, 31 leaves, min_child = 20", 36, "#1E293B", False, False),
            ("Inverse-frequency balanced weights: [[i:w]][[isub:c]] = [[i:N]][[sub:bal]] / (5 [[i:N]][[sub:bal,]][[isub:c]])", 37, "#1E293B", False, False),
        ],
        line_gap=14, min_h_pad=12, min_v_pad=12,
    )

    # Track A internal connectors
    mid_x = (a_res.x1 + a_fus.x0) // 2
    draw.line([(a_res.x1 * SCALE, a_res.cy * SCALE), (mid_x * SCALE, a_res.cy * SCALE)], fill="#334155", width=3 * SCALE)
    draw.line([(a_den.x1 * SCALE, a_den.cy * SCALE), (mid_x * SCALE, a_den.cy * SCALE)], fill="#334155", width=3 * SCALE)
    draw.line([(mid_x * SCALE, a_res.cy * SCALE), (mid_x * SCALE, a_den.cy * SCALE)], fill="#334155", width=3 * SCALE)
    _draw_arrow_polyline(draw, [(mid_x, a_fus.cy), (a_fus.x0, a_fus.cy)], SCALE)
    _draw_arrow_polyline(draw, [(a_fus.x1, a_fus.cy), (a_smt.x0, a_fus.cy)], SCALE)
    _draw_arrow_polyline(draw, [(a_smt.cx, a_smt.y1), (a_smt.cx, a_lgb.y0)], SCALE)

    # Track Q internal cards
    q_lock = Rect(1876, 674, 2526, 834, "Q_LockedTest")
    q_tta = Rect(1876, 868, 2526, 1048, "Q_TTA")
    q_out = Rect(1876, 1082, 2526, 1244, "Q_FinalGrade")
    _assert_no_rect_overlaps([q_lock, q_tta, q_out], "TrackQ_Cards")

    _draw_card(draw, q_lock, SCALE, fill="#FDF3E7", border="#B75D12", radius=14, shadow=False)
    _draw_centered_lines_in_rect(
        draw, fonts, q_lock,
        [
            ("Locked Clean Test Set ([[i:n]] = 339)", 40, "#9A3412", True, False),
            ("Never used for CNN training, early", 36, "#431407", False, False),
            ("stopping, SMOTEENN, or tuning", 36, "#431407", False, False),
        ],
        line_gap=6, min_h_pad=10, min_v_pad=8,
    )

    _draw_card(draw, q_tta, SCALE, fill="#DCE8F5", border="#1F4E79", radius=14, shadow=False)
    _draw_centered_lines_in_rect(
        draw, fonts, q_tta,
        [
            ("Two-View Deterministic TTA", 40, "#0F172A", True, False),
            ("Dual-CNN 3,072-D [[i:L]][[sub:2]] + Weighted LGB", 36, "#1E293B", False, False),
            ("[[i:P]][[sub:TTA]] = 0.5 [[i:P]]([[i:x]][[sub:orig]]) + 0.5 [[i:P]]([[i:x]][[sub:hflip]])", 37, "#0F172A", False, False),
        ],
        line_gap=8, min_h_pad=10, min_v_pad=8,
    )

    _draw_card(draw, q_out, SCALE, fill="#EAF5EE", border="#2E6B4E", radius=14, shadow=False)
    _draw_centered_lines_in_rect(
        draw, fonts, q_out,
        [
            ("Final 5-Class ICDR Grade (0 to 4)", 39, "#14532D", True, False),
            ("Acc: 83.48% | QWK: 0.8701", 36, "#14532D", True, False),
            ("Macro F1: 0.6364 | G-Mean: 0.6115", 36, "#1E293B", False, False),
        ],
        line_gap=6, min_h_pad=10, min_v_pad=8,
    )

    # Track Q vertical connectors & horizontal handoff from LightGBM -> TTA (with clean white halo over borders)
    _draw_arrow_polyline(draw, [(q_lock.cx, q_lock.y1), (q_tta.cx, q_tta.y0)], SCALE, color="#B75D12")
    _draw_arrow_polyline(draw, [(q_tta.cx, q_tta.y1), (q_out.cx, q_out.y0)], SCALE, color="#2E6B4E")
    draw.line([(1798 * SCALE, 1020 * SCALE), (1860 * SCALE, 1020 * SCALE)], fill="#FFFFFF", width=10 * SCALE)
    _draw_arrow_polyline(draw, [(a_lgb.x1, 1020), (q_tta.x0, 1020)], SCALE, color="#1F4E79", width=4)

    # -------------------------------------------------------------------------
    # BAND 3 (y = 1310..1834): TRACK B END-TO-END FOLD-ISOLATED 3-FOLD CV
    # -------------------------------------------------------------------------
    track_b = Rect(68, 1310, 2554, 1834, "TrackB_Container")
    _draw_card(draw, track_b, SCALE, fill="#F4F7FB", border="#1F4E79", header_h=60, header_fill="#2B547E", dashed=True)
    _draw_centered_lines_in_rect(
        draw, fonts, Rect(track_b.x0, track_b.y0, track_b.x1, track_b.y0 + 60, "TrackB_Hdr"),
        [("Track B: End-to-End Fold-Isolated 3-Fold Cross-Validation (Regime D2 on Clean Train [[i:N]] = 2,804, Algorithm 1)", 41, "#FFFFFF", True, False)],
        min_v_pad=4,
    )
    _draw_centered_lines_in_rect(
        draw, fonts, Rect(track_b.x0, track_b.y0 + 64, track_b.x1, track_b.y0 + 114, "TrackB_Sub"),
        [("Executed strictly inside each fold [[i:k]] in {1, 2, 3} with zero Stage-1 CNN or Stage-2 SMOTEENN contact with quarantined fold validation [[i:V]][[isub:k]]", 36, "#334155", False, True)],
        min_v_pad=4,
    )

    b_y0, b_y1 = 1430, 1806
    b_widths = [446, 482, 476, 440, 466]
    b_gap = 30
    bx = track_b.cx - (sum(b_widths) + 4 * b_gap) // 2
    b_rects: list[Rect] = []
    for idx, bw in enumerate(b_widths):
        b_rects.append(Rect(bx, b_y0, bx + bw, b_y1, f"TrackB_Step{idx+1}"))
        bx += bw + b_gap
    _assert_no_rect_overlaps(b_rects, "TrackB_Cards")

    b_specs = [
        (
            "#FFFFFF", "#1F4E79",
            [
                ("1. Fold [[i:k]] Split ([[i:K]] = 3)", 39, "#0F172A", True, False),
                ("Fold Train [[i:T]][[isub:k]] ([[i:n]] ≈ 1,869)", 36, "#0F172A", True, False),
                ("85% inner-train /", 36, "#334155", False, False),
                ("15% inner-val split", 36, "#334155", False, False),
                ("Quarantined [[i:V]][[isub:k]] ([[i:n]] ≈ 935)", 36, "#9A3412", True, False),
            ],
        ),
        (
            "#DCE8F5", "#1F4E79",
            [
                ("2. Fold-Isolated CNNs", 39, "#0F172A", True, False),
                ("Fresh ImageNet weights", 36, "#1E293B", False, False),
                ("ResNet50 + DenseNet121", 36, "#0F172A", True, False),
                ("fine-tuned strictly on [[i:T]][[isub:k]]", 36, "#1E293B", False, False),
                ("→ 3,072-D [[i:L]][[sub:2]] features", 36, "#1E293B", False, False),
            ],
        ),
        (
            "#DCE8F5", "#1F4E79",
            [
                ("3. Fold-Local SMOTEENN", 38, "#0F172A", True, False),
                ("Applied strictly on [[i:T]][[isub:k]]", 36, "#1E293B", False, False),
                ("1,869/1,870 → 4,451 /", 36, "#0F172A", True, False),
                ("4,426 / 4,425 (Folds 1-3)", 36, "#0F172A", True, False),
                ("[[i:V]][[isub:k]] never resampled", 36, "#334155", False, True),
            ],
        ),
        (
            "#FFFFFF", "#1F4E79",
            [
                ("4. Fold LGB + TTA", 39, "#0F172A", True, False),
                ("Cost-sensitive LightGBM", 36, "#1E293B", False, False),
                ("fitted on balanced [[i:T]][[isub:k]]", 36, "#1E293B", False, False),
                ("Two-view TTA evaluated", 36, "#1E293B", False, False),
                ("on untouched fold [[i:V]][[isub:k]]", 36, "#334155", False, True),
            ],
        ),
        (
            "#EAF5EE", "#2E6B4E",
            [
                ("5. Unbiased Pooled OOF", 39, "#14532D", True, False),
                ("[[i:N]] = 2,804 Pooled OOF:", 36, "#14532D", True, False),
                ("78.03% ± 1.02% Acc", 36, "#14532D", True, False),
                ("0.826 QWK | 0.552 G-Mean", 36, "#1E293B", False, False),
                ("3-Fold Test Ens.: 82.89%", 36, "#14532D", True, False),
            ],
        ),
    ]
    for r_box, (bg, bd, lns) in zip(b_rects, b_specs):
        _draw_card(draw, r_box, SCALE, fill=bg, border=bd, radius=14, shadow=False)
        _draw_centered_lines_in_rect(draw, fonts, r_box, lns, line_gap=12, min_h_pad=10, min_v_pad=12)

    for i in range(len(b_rects) - 1):
        _draw_arrow_polyline(draw, [(b_rects[i].x1, b_rects[i].cy), (b_rects[i + 1].x0, b_rects[i + 1].cy)], SCALE, color="#1F4E79")

    # -------------------------------------------------------------------------
    # INTER-BAND DISTRIBUTION BUS (y = 556, zero overlap with any card!)
    # -------------------------------------------------------------------------
    bus_y = 556
    # Stem down from Card 4 (Preprocessed images)
    draw.line([(c4.cx * SCALE, c4.y1 * SCALE), (c4.cx * SCALE, bus_y * SCALE)], fill="#334155", width=3 * SCALE)
    # Horizontal bus from far-left gutter (x = 30) to Card Q center (x = c4.cx = 2201)
    gutter_x = 30
    draw.line([(gutter_x * SCALE, bus_y * SCALE), (c4.cx * SCALE, bus_y * SCALE)], fill="#334155", width=3 * SCALE)
    # Branch 1: Right -> Quarantined Holdout Inference (Locked Test n = 339)
    _draw_arrow_polyline(draw, [(c4.cx, bus_y), (c4.cx, track_q.y0)], SCALE, color="#B75D12", width=3)
    # Branch 2: Center-left -> Track A (Holdout pipeline)
    _draw_arrow_polyline(draw, [(1246, bus_y), (1246, track_a.y0)], SCALE, color="#1F4E79", width=3)
    # Branch 3: Far-left gutter -> Track B (Clean Train 2,804 -> 3-Fold CV, centered on Step 1)
    _draw_arrow_polyline(
        draw,
        [(gutter_x, bus_y), (gutter_x, b_rects[0].cy), (track_b.x0, b_rects[0].cy)],
        SCALE,
        color="#2B547E",
        width=3,
    )

    # Compact bus pill labels placed cleanly on the horizontal bus with white backdrop
    lbl_tr = Rect(88, 533, 1212, 581, "BusLbl_Train")
    lbl_te = Rect(1612, 533, 2170, 581, "BusLbl_Test")
    _draw_card(draw, lbl_tr, SCALE, fill="#FFFFFF", border="#CBD5E1", radius=10, border_w=1, shadow=False)
    _draw_card(draw, lbl_te, SCALE, fill="#FFFDF9", border="#FDBA74", radius=10, border_w=1, shadow=False)
    _draw_centered_lines_in_rect(
        draw, fonts, lbl_tr, [("Preprocessed Splits → Track A (Holdout) & Track B (Clean 3-Fold CV)", 36, "#1F4E79", True, False)], min_h_pad=6, min_v_pad=2
    )
    _draw_centered_lines_in_rect(
        draw, fonts, lbl_te, [("Preprocessed Locked Test (339)", 36, "#9A3412", True, False)], min_h_pad=6, min_v_pad=2
    )

    final_img = canvas.convert("RGB").resize((W, H), Image.Resampling.LANCZOS)
    final_img.save(output_path, format="PNG", dpi=(400, 400))

    return {
        "output_path": str(output_path),
        "size": [W, H],
        "dpi": 400,
        "font_regular": str(font_paths["regular"]),
        "thumbnail_provenance": provenance,
    }
