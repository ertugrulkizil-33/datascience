"""Diabetes 130-US Hospitals — English Presentation File Generator.

Builds ``reports/presentation.pptx`` from
``reports/presentation_metrics.json`` and 300-DPI charts under
``reports/figures/`` (``01``–``07`` and ``presentation/p01``–``p05``).
"""

import json
from pathlib import Path
import sys

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from pptx_copy import (  # noqa: E402
    COPY,
    FOOTER_TEXT,
    OUT_FILENAME,
    SLIDE_LABEL,
)

ROOT = SCRIPT_DIR.parent
REPORTS_DIR = ROOT / "reports"
FIG_DIR = REPORTS_DIR / "figures"
PRES_FIG_DIR = FIG_DIR / "presentation"
METRICS_PATH = REPORTS_DIR / "presentation_metrics.json"
OUT_PPTX = REPORTS_DIR / OUT_FILENAME

SLIDE_W = Inches(13.333)
SLIDE_H = Inches(7.5)
FONT_NAME = "Calibri"
TOTAL_SLIDES = 14

# Color Palette
NAVY = RGBColor(0x0F, 0x17, 0x2A)
DARK_SLATE = RGBColor(0x1E, 0x29, 0x3B)
SLATE = RGBColor(0x33, 0x41, 0x55)
MUTED = RGBColor(0x64, 0x74, 0x8B)
BG_LIGHT = RGBColor(0xF8, 0xFA, 0xFC)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
ALT_ROW = RGBColor(0xF1, 0xF5, 0xF9)
BORDER = RGBColor(0xCB, 0xD5, 0xE1)

TEAL = RGBColor(0x0D, 0x94, 0x88)
TEAL_DARK = RGBColor(0x11, 0x5E, 0x59)
TEAL_BG = RGBColor(0xCC, 0xFB, 0xF1)

BLUE = RGBColor(0x25, 0x63, 0xEB)
BLUE_DARK = RGBColor(0x1E, 0x40, 0xAF)
BLUE_BG = RGBColor(0xDB, 0xEA, 0xFE)

CORAL = RGBColor(0xE1, 0x1D, 0x48)
CORAL_DARK = RGBColor(0x9F, 0x12, 0x39)
CORAL_BG = RGBColor(0xFF, 0xE4, 0xE6)

PURPLE = RGBColor(0x7C, 0x3A, 0xED)
PURPLE_BG = RGBColor(0xED, 0xE9, 0xFE)


def _set_slide_bg(slide, color: RGBColor) -> None:
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color


def _add_rect(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    fill_color: RGBColor,
    line_color: RGBColor = None,
    line_pt: float = 0.75,
    rounded: bool = False,
):
    shape_type = (
        MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
    )
    shp = slide.shapes.add_shape(
        shape_type,
        Inches(left),
        Inches(top),
        Inches(width),
        Inches(height),
    )
    if rounded and hasattr(shp, "adjustments") and len(shp.adjustments) > 0:
        shp.adjustments[0] = 0.04
    shp.fill.solid()
    shp.fill.fore_color.rgb = fill_color
    if line_color is not None:
        shp.line.color.rgb = line_color
        shp.line.width = Pt(line_pt)
    else:
        shp.line.fill.background()
    return shp


def _add_textbox(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    text: str = "",
    font_size: int = 12,
    bold: bool = False,
    color: RGBColor = DARK_SLATE,
    align: PP_ALIGN = PP_ALIGN.LEFT,
    valign: MSO_ANCHOR = MSO_ANCHOR.TOP,
):
    tb = slide.shapes.add_textbox(
        Inches(left), Inches(top), Inches(width), Inches(height)
    )
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = valign
    tf.margin_left = Inches(0.05)
    tf.margin_right = Inches(0.05)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)
    p = tf.paragraphs[0]
    p.alignment = align
    p.line_spacing = 1.18
    run = p.add_run()
    run.text = text
    run.font.name = FONT_NAME
    run.font.size = Pt(font_size)
    run.font.bold = bold
    run.font.color.rgb = color
    return tb


def _add_bullets(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    items: list[tuple[str, str]],
    font_size: int = 11.5,
    space_after: int = 8,
    text_color: RGBColor = DARK_SLATE,
    lead_color: RGBColor = NAVY,
):
    """Add titled bullet items: [(bold_lead, description), ...]."""
    tb = slide.shapes.add_textbox(
        Inches(left), Inches(top), Inches(width), Inches(height)
    )
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.05)
    tf.margin_right = Inches(0.05)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)

    for idx, (lead, body) in enumerate(items):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.space_after = Pt(space_after)
        p.line_spacing = 1.18
        if lead:
            r1 = p.add_run()
            r1.text = f"• {lead}: " if body else f"• {lead}"
            r1.font.name = FONT_NAME
            r1.font.size = Pt(font_size)
            r1.font.bold = True
            r1.font.color.rgb = lead_color
        if body:
            r2 = p.add_run()
            r2.text = body if lead else f"• {body}"
            r2.font.name = FONT_NAME
            r2.font.size = Pt(font_size)
            r2.font.bold = False
            r2.font.color.rgb = text_color
    return tb


def _add_header_footer(
    slide,
    slide_num: int,
    kicker: str,
    title: str,
    accent: RGBColor = TEAL,
) -> None:
    _set_slide_bg(slide, BG_LIGHT)
    _add_rect(slide, 0.0, 0.0, 13.333, 0.08, NAVY)
    _add_rect(slide, 0.0, 0.08, 13.333, 0.92, WHITE)
    _add_rect(slide, 0.50, 0.98, 12.333, 0.025, BORDER)
    _add_rect(slide, 0.50, 0.98, 2.20, 0.035, accent)

    _add_textbox(
        slide, 0.50, 0.13, 12.3, 0.25, kicker.upper(),
        font_size=10, bold=True, color=accent,
    )
    _add_textbox(
        slide, 0.50, 0.37, 12.3, 0.52, title,
        font_size=21, bold=True, color=NAVY,
    )

    _add_rect(slide, 0.50, 7.12, 12.333, 0.015, BORDER)
    _add_textbox(
        slide, 0.50, 7.16, 8.5, 0.26, FOOTER_TEXT, font_size=9.5, color=MUTED,
    )
    _add_textbox(
        slide, 9.6, 7.16, 3.233, 0.26,
        f"{SLIDE_LABEL} {slide_num} / {TOTAL_SLIDES}",
        font_size=9.5, bold=True, color=SLATE, align=PP_ALIGN.RIGHT,
    )


def _add_card(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    title: str = "",
    accent: RGBColor = BLUE,
    bg_color: RGBColor = WHITE,
    title_size: int = 12.5,
):
    _add_rect(
        slide, left, top, width, height, bg_color, BORDER, 0.75, rounded=True
    )
    _add_rect(slide, left, top, width, 0.06, accent)
    if title:
        _add_textbox(
            slide, left + 0.14, top + 0.11, width - 0.28, 0.34,
            title, font_size=title_size, bold=True, color=NAVY,
        )


def _add_picture_fit(
    slide,
    img_path: Path,
    left: float,
    top: float,
    max_w: float,
    max_h: float,
):
    """Place image centered inside target bounds preserving aspect ratio."""
    with Image.open(img_path) as im:
        w_px, h_px = im.size
    ratio = w_px / h_px
    box_ratio = max_w / max_h
    if ratio >= box_ratio:
        draw_w = max_w
        draw_h = max_w / ratio
    else:
        draw_h = max_h
        draw_w = max_h * ratio
    x = left + (max_w - draw_w) / 2.0
    y = top + (max_h - draw_h) / 2.0
    slide.shapes.add_picture(
        str(img_path), Inches(x), Inches(y), Inches(draw_w), Inches(draw_h)
    )


def _add_table(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    headers: list[str],
    rows: list[list[str]],
    col_widths: list[float] = None,
    font_size: int = 10.5,
    highlight_row: int = None,
    highlight_bg: RGBColor = TEAL_BG,
):
    n_rows = len(rows) + 1
    n_cols = len(headers)
    shape = slide.shapes.add_table(
        n_rows, n_cols, Inches(left), Inches(top),
        Inches(width), Inches(height),
    )
    tbl = shape.table
    if col_widths:
        for idx, cw in enumerate(col_widths):
            tbl.columns[idx].width = Inches(cw)

    for c_idx, h_text in enumerate(headers):
        cell = tbl.cell(0, c_idx)
        cell.fill.solid()
        cell.fill.fore_color.rgb = NAVY
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        cell.margin_left = Inches(0.06)
        cell.margin_right = Inches(0.06)
        cell.margin_top = Inches(0.03)
        cell.margin_bottom = Inches(0.03)
        p = cell.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.LEFT if c_idx == 0 else PP_ALIGN.CENTER
        r = p.add_run()
        r.text = h_text
        r.font.name = FONT_NAME
        r.font.size = Pt(font_size)
        r.font.bold = True
        r.font.color.rgb = WHITE

    for r_idx, row_vals in enumerate(rows, start=1):
        is_hl = highlight_row is not None and (r_idx - 1) == highlight_row
        bg = highlight_bg if is_hl else (WHITE if r_idx % 2 == 1 else ALT_ROW)
        for c_idx, val in enumerate(row_vals):
            cell = tbl.cell(r_idx, c_idx)
            cell.fill.solid()
            cell.fill.fore_color.rgb = bg
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.margin_left = Inches(0.06)
            cell.margin_right = Inches(0.06)
            cell.margin_top = Inches(0.03)
            cell.margin_bottom = Inches(0.03)
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if c_idx == 0 else PP_ALIGN.CENTER
            r = p.add_run()
            r.text = str(val)
            r.font.name = FONT_NAME
            r.font.size = Pt(font_size)
            r.font.bold = is_hl or (c_idx == 0)
            r.font.color.rgb = TEAL_DARK if is_hl else DARK_SLATE
    return shape


def _set_notes(slide, text: str) -> None:
    slide.notes_slide.notes_text_frame.text = text.strip()


# =========================================================================
# SLIDE BUILDERS
# =========================================================================
def build_slide_01_cover(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _set_slide_bg(slide, NAVY)
    _add_rect(slide, 0.0, 0.0, 0.22, 7.5, TEAL)
    _add_rect(slide, 0.22, 0.0, 0.06, 7.5, BLUE)

    _add_rect(slide, 0.85, 0.72, 4.95, 0.38, DARK_SLATE, TEAL, 1.0, True)
    _add_textbox(
        slide, 0.95, 0.76, 4.75, 0.30, COPY["s01_badge"],
        font_size=10.5, bold=True, color=TEAL_BG,
    )
    _add_textbox(
        slide, 0.85, 1.40, 11.6, 1.55, COPY["s01_title"],
        font_size=38, bold=True, color=WHITE,
    )
    _add_textbox(
        slide, 0.85, 3.12, 11.3, 0.80, COPY["s01_subtitle"],
        font_size=16, color=RGBColor(0xCB, 0xD5, 0xE1),
    )

    kpi_cols = [TEAL, BLUE, CORAL, PURPLE]
    for idx, ((big, sub), col) in enumerate(zip(COPY["s01_kpis"], kpi_cols)):
        x = 0.85 + idx * 2.95
        _add_rect(slide, x, 4.30, 2.72, 1.12, DARK_SLATE, col, 1.2, True)
        _add_textbox(
            slide, x + 0.14, 4.38, 2.44, 0.52, big, font_size=24,
            bold=True, color=WHITE,
        )
        _add_textbox(
            slide, x + 0.14, 4.94, 2.44, 0.36, sub, font_size=10.5,
            color=RGBColor(0x94, 0xA3, 0xB8),
        )

    _add_rect(slide, 0.85, 5.78, 11.58, 1.15, DARK_SLATE, BORDER, 0.6, True)
    role_cols = [TEAL_BG, BLUE_BG, PURPLE_BG]
    for idx, ((name, desc), col) in enumerate(
        zip(COPY["s01_roles"], role_cols)
    ):
        rx = 1.05 + idx * 3.82
        _add_textbox(
            slide, rx, 5.90, 3.65, 0.34, name, font_size=12.5,
            bold=True, color=col,
        )
        _add_textbox(
            slide, rx, 6.26, 3.65, 0.52, desc, font_size=10.5,
            color=RGBColor(0xCB, 0xD5, 0xE1),
        )

    _set_notes(slide, COPY["s01_notes"])


def build_slide_02_dataset_overview(prs: Presentation, metrics: dict) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _add_header_footer(
        slide, 2, COPY["s02_kicker"], COPY["s02_title"], TEAL
    )

    _add_card(
        slide, 0.50, 1.14, 5.55, 5.82, COPY["s02_card"], TEAL, WHITE, 13
    )
    _add_bullets(
        slide, 0.66, 1.60, 5.23, 5.22,
        COPY["s02_bullets"], font_size=11.0, space_after=9,
    )

    _add_textbox(
        slide, 6.25, 1.14, 6.55, 0.34,
        COPY["s02_tbl_title"], font_size=12, bold=True, color=NAVY,
    )
    num_stats = metrics["descriptive_stats"]["numeric_stats"]
    t_rows = []
    for row in num_stats:
        t_rows.append([
            row["feature"],
            f"{int(row['min'])}",
            f"{int(row['median'])}",
            f"{row['mean']:.2f}",
            f"{int(row['max'])}",
            f"{int(row['post_clip_max'])}",
        ])
    _add_table(
        slide, 6.25, 1.54, 6.58, 5.42,
        COPY["s02_tbl_headers"],
        t_rows,
        col_widths=[2.20, 0.68, 0.86, 0.84, 0.95, 1.05],
        font_size=10.5,
    )

    _set_notes(slide, COPY["s02_notes"])


def build_slide_03_imbalance_missing(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _add_header_footer(
        slide, 3, COPY["s03_kicker"], COPY["s03_title"], CORAL
    )

    _add_picture_fit(
        slide,
        PRES_FIG_DIR / "p01_dataset_overview_imbalance.png",
        0.50, 1.10, 12.33, 4.68,
    )

    _add_card(
        slide, 0.50, 5.86, 6.00, 1.16,
        COPY["s03_l_title"], CORAL, CORAL_BG, 11.5,
    )
    _add_textbox(
        slide, 0.64, 6.22, 5.72, 0.74, COPY["s03_l_body"],
        font_size=10.0, color=CORAL_DARK,
    )

    _add_card(
        slide, 6.83, 5.86, 6.00, 1.16,
        COPY["s03_r_title"], TEAL, WHITE, 11.5,
    )
    _add_textbox(
        slide, 6.97, 6.22, 5.72, 0.74, COPY["s03_r_body"],
        font_size=10.0, color=DARK_SLATE,
    )

    _set_notes(slide, COPY["s03_notes"])


def build_slide_04_eda_scatter_risk(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _add_header_footer(
        slide, 4, COPY["s04_kicker"], COPY["s04_title"], BLUE
    )

    _add_picture_fit(
        slide,
        PRES_FIG_DIR / "p03_eda_scatterplot_and_risk.png",
        0.50, 1.10, 12.33, 4.70,
    )

    _add_card(
        slide, 0.50, 5.88, 6.00, 1.14, COPY["s04_l_title"], BLUE, WHITE, 12
    )
    _add_textbox(
        slide, 0.64, 6.26, 5.72, 0.68, COPY["s04_l_body"],
        font_size=10.2, color=DARK_SLATE,
    )

    _add_card(
        slide, 6.83, 5.88, 6.00, 1.14, COPY["s04_r_title"], TEAL, TEAL_BG, 12
    )
    _add_textbox(
        slide, 6.97, 6.26, 5.72, 0.68, COPY["s04_r_body"],
        font_size=10.2, color=TEAL_DARK,
    )

    _set_notes(slide, COPY["s04_notes"])


def build_slide_05_steps_boxplot(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _add_header_footer(
        slide, 5, COPY["s05_kicker"], COPY["s05_title"], TEAL
    )

    _add_table(
        slide, 0.50, 1.14, 6.32, 4.18,
        COPY["s05_tbl_headers"],
        COPY["s05_tbl_rows"],
        col_widths=[1.10, 1.62, 2.05, 1.55],
        font_size=9.5,
        highlight_row=2,
    )

    _add_rect(slide, 0.50, 5.44, 6.32, 1.56, TEAL_BG, TEAL, 0.9, True)
    _add_textbox(
        slide, 0.64, 5.52, 6.04, 0.30, COPY["s05_leak_title"],
        font_size=11.0, bold=True, color=TEAL_DARK,
    )
    _add_textbox(
        slide, 0.64, 5.84, 6.04, 1.08, COPY["s05_leak_body"],
        font_size=9.8, color=DARK_SLATE,
    )

    _add_picture_fit(
        slide,
        PRES_FIG_DIR / "p02_before_after_boxplot_outliers.png",
        6.94, 1.14, 5.89, 5.86,
    )

    _set_notes(slide, COPY["s05_notes"])


def build_slide_06_mvi_missingno(prs: Presentation, metrics: dict) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _add_header_footer(
        slide, 6, COPY["s06_kicker"], COPY["s06_title"], BLUE
    )

    _add_picture_fit(
        slide,
        FIG_DIR / "01_missingness_heatmap_dendrogram.png",
        0.50, 1.12, 6.25, 4.55,
    )
    _add_picture_fit(
        slide,
        PRES_FIG_DIR / "p04_mvi_comparison_bar.png",
        6.90, 1.12, 5.93, 3.40,
    )

    mvi = metrics["mvi_comparison"]
    rows = [
        [
            m["method"],
            f"{m['rmse']:.4f}",
            f"{m['mae']:.4f}",
            (
                COPY["s06_selected"]
                if m["key"] == "mice"
                else COPY["s06_baseline"]
            ),
        ]
        for m in mvi
    ]
    _add_table(
        slide, 6.90, 4.62, 5.93, 1.54,
        COPY["s06_tbl_headers"],
        rows,
        col_widths=[2.65, 0.95, 0.95, 1.38],
        font_size=10,
        highlight_row=2,
    )

    _add_rect(slide, 0.50, 5.78, 6.25, 1.20, BLUE_BG, BLUE, 0.8, True)
    _add_textbox(
        slide, 0.64, 5.90, 5.97, 0.98, COPY["s06_l_box"],
        font_size=10.5, color=BLUE_DARK,
    )
    _add_rect(slide, 6.90, 6.24, 5.93, 0.74, TEAL_BG, TEAL, 0.8, True)
    _add_textbox(
        slide, 7.04, 6.33, 5.65, 0.56, COPY["s06_r_box"],
        font_size=10.2, bold=True, color=TEAL_DARK,
    )

    _set_notes(slide, COPY["s06_notes"])


def build_slide_07_synthetic(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _add_header_footer(
        slide, 7, COPY["s07_kicker"], COPY["s07_title"], PURPLE
    )

    _add_picture_fit(
        slide,
        FIG_DIR / "02_real_vs_synthetic_distributions.png",
        0.50, 1.10, 6.05, 4.15,
    )
    _add_picture_fit(
        slide,
        FIG_DIR / "03_correlation_difference_matrix.png",
        6.78, 1.10, 6.05, 4.15,
    )

    _add_card(
        slide, 0.50, 5.36, 6.05, 1.66, COPY["s07_l_title"], BLUE, WHITE, 12
    )
    _add_textbox(
        slide, 0.64, 5.76, 5.77, 1.18, COPY["s07_l_body"],
        font_size=10.5, color=DARK_SLATE,
    )

    _add_card(
        slide, 6.78, 5.36, 6.05, 1.66, COPY["s07_r_title"], TEAL, TEAL_BG, 12
    )
    _add_textbox(
        slide, 6.92, 5.76, 5.77, 1.18, COPY["s07_r_body"],
        font_size=10.5, color=TEAL_DARK,
    )

    _set_notes(slide, COPY["s07_notes"])


def build_slide_08_algorithms(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _add_header_footer(
        slide, 8, COPY["s08_kicker"], COPY["s08_title"], BLUE
    )

    colors = [BLUE, TEAL, PURPLE]
    for idx, ((title, logic, pros, cons), col) in enumerate(
        zip(COPY["s08_specs"], colors)
    ):
        cx = 0.50 + idx * 4.18
        _add_card(slide, cx, 1.14, 3.96, 5.84, title, col, WHITE, 12.5)
        _add_textbox(
            slide, cx + 0.14, 1.56, 3.68, 0.26,
            COPY["s08_logic_lbl"], font_size=11, bold=True, color=col,
        )
        _add_textbox(
            slide, cx + 0.14, 1.84, 3.68, 1.80, logic,
            font_size=10.5, color=DARK_SLATE,
        )
        _add_rect(slide, cx + 0.14, 3.76, 3.68, 1.46, TEAL_BG, TEAL, 0.7, True)
        _add_textbox(
            slide, cx + 0.24, 3.83, 3.48, 0.26,
            COPY["s08_pros_lbl"], font_size=10.5, bold=True, color=TEAL_DARK,
        )
        _add_textbox(
            slide, cx + 0.24, 4.12, 3.48, 1.04, pros,
            font_size=10, color=DARK_SLATE,
        )
        _add_rect(
            slide, cx + 0.14, 5.34, 3.68, 1.48, CORAL_BG, CORAL, 0.7, True
        )
        _add_textbox(
            slide, cx + 0.24, 5.41, 3.48, 0.26,
            COPY["s08_cons_lbl"], font_size=10.5, bold=True, color=CORAL_DARK,
        )
        _add_textbox(
            slide, cx + 0.24, 5.70, 3.48, 1.06, cons,
            font_size=10, color=DARK_SLATE,
        )

    _set_notes(slide, COPY["s08_notes"])


def build_slide_09_raw_vs_processed(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _add_header_footer(
        slide, 9, COPY["s09_kicker"], COPY["s09_title"], CORAL
    )

    _add_picture_fit(
        slide,
        PRES_FIG_DIR / "p05_raw_vs_processed_impact.png",
        0.50, 1.10, 12.33, 4.25,
    )

    _add_card(
        slide, 0.50, 5.46, 6.00, 1.56, COPY["s09_l_title"], BLUE, WHITE, 12
    )
    _add_textbox(
        slide, 0.64, 5.86, 5.72, 1.08, COPY["s09_l_body"],
        font_size=10.5, color=DARK_SLATE,
    )

    _add_card(
        slide, 6.83, 5.46, 6.00, 1.56, COPY["s09_r_title"], TEAL, TEAL_BG, 12
    )
    _add_textbox(
        slide, 6.97, 5.86, 5.72, 1.08, COPY["s09_r_body"],
        font_size=10.5, color=TEAL_DARK,
    )

    _set_notes(slide, COPY["s09_notes"])


def build_slide_10_metrics_roc_pr(prs: Presentation, metrics: dict) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _add_header_footer(
        slide, 10, COPY["s10_kicker"], COPY["s10_title"], TEAL
    )

    _add_picture_fit(
        slide,
        FIG_DIR / "05_combined_roc_and_pr_curves.png",
        0.50, 1.08, 12.33, 3.92,
    )

    proc = metrics["raw_vs_processed"]["processed"]
    keys = [
        "Perceptron (Processed + Tuned eta0 + Balanced)",
        "LightGBM (Processed + Optuna + 5-Fold CV)",
        "TabNet (Processed + Nd16/Na16 Entmax)",
    ]
    rows = []
    for k, (m_name, m_note) in zip(keys, COPY["s10_models"]):
        m = proc[k]
        rows.append([
            m_name,
            f"{m['Macro_F1']:.4f}",
            f"{m['Weighted_F1']:.4f}",
            f"{m['ROC_AUC']:.4f}",
            f"{m['PR_AUC']:.4f}",
            f"{m['Recall_Pos'] * 100.0:.1f}%",
            f"{m['Specificity_Neg'] * 100.0:.1f}%",
            m_note,
        ])

    _add_table(
        slide, 0.50, 5.08, 12.33, 1.94,
        COPY["s10_tbl_headers"],
        rows,
        col_widths=[2.65, 1.05, 1.18, 1.05, 1.05, 1.35, 1.35, 2.65],
        font_size=10,
        highlight_row=1,
    )

    _set_notes(slide, COPY["s10_notes"])


def build_slide_11_confusion(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _add_header_footer(
        slide, 11, COPY["s11_kicker"], COPY["s11_title"], CORAL
    )

    _add_picture_fit(
        slide,
        FIG_DIR / "06_normalized_confusion_matrix_grid.png",
        0.50, 1.10, 12.33, 4.42,
    )

    styles = [(BLUE, WHITE), (TEAL, WHITE), (PURPLE, PURPLE_BG)]
    for idx, (card_item, (col, bg)) in enumerate(
        zip(COPY["s11_cards"], styles)
    ):
        ct, cb = card_item
        cx = 0.50 + idx * 4.18
        _add_card(slide, cx, 5.64, 3.96, 1.36, ct, col, bg, 11.5)
        _add_textbox(
            slide, cx + 0.12, 6.04, 3.72, 0.86, cb,
            font_size=10.2, color=DARK_SLATE,
        )

    _set_notes(slide, COPY["s11_notes"])


def build_slide_12_explainability(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _add_header_footer(
        slide, 12, COPY["s12_kicker"], COPY["s12_title"], PURPLE
    )

    _add_picture_fit(
        slide,
        FIG_DIR / "04_tabnet_masks_vs_gbdt_importance.png",
        0.50, 1.10, 12.33, 4.60,
    )

    _add_card(
        slide, 0.50, 5.80, 6.00, 1.20, COPY["s12_l_title"], TEAL, TEAL_BG, 12
    )
    _add_textbox(
        slide, 0.64, 6.18, 5.72, 0.74, COPY["s12_l_body"],
        font_size=10, color=TEAL_DARK,
    )

    _add_card(
        slide, 6.83, 5.80, 6.00, 1.20, COPY["s12_r_title"], PURPLE, WHITE, 12
    )
    _add_textbox(
        slide, 6.97, 6.18, 5.72, 0.74, COPY["s12_r_body"],
        font_size=10, color=DARK_SLATE,
    )

    _set_notes(slide, COPY["s12_notes"])


def build_slide_13_tabnet_training(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _add_header_footer(
        slide, 13, COPY["s13_kicker"], COPY["s13_title"], BLUE
    )

    _add_picture_fit(
        slide,
        FIG_DIR / "07_tabnet_training_loss_curves.png",
        0.50, 1.10, 12.33, 4.62,
    )

    _add_card(
        slide, 0.50, 5.82, 6.00, 1.18, COPY["s13_l_title"], BLUE, WHITE, 12
    )
    _add_textbox(
        slide, 0.64, 6.20, 5.72, 0.72, COPY["s13_l_body"],
        font_size=10.2, color=DARK_SLATE,
    )

    _add_card(
        slide, 6.83, 5.82, 6.00, 1.18, COPY["s13_r_title"], TEAL, TEAL_BG, 12
    )
    _add_textbox(
        slide, 6.97, 6.20, 5.72, 0.72, COPY["s13_r_body"],
        font_size=10.2, color=TEAL_DARK,
    )

    _set_notes(slide, COPY["s13_notes"])


def build_slide_14_conclusion(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _set_slide_bg(slide, NAVY)
    _add_rect(slide, 0.0, 0.0, 13.333, 0.10, TEAL)

    _add_textbox(
        slide, 0.60, 0.34, 12.1, 0.30, COPY["s14_kicker"],
        font_size=10.5, bold=True, color=TEAL_BG,
    )
    _add_textbox(
        slide, 0.60, 0.66, 12.1, 0.56, COPY["s14_title"],
        font_size=24, bold=True, color=WHITE,
    )

    _add_rect(slide, 0.60, 1.40, 5.95, 2.52, DARK_SLATE, PURPLE, 1.2, True)
    _add_textbox(
        slide, 0.80, 1.54, 5.55, 0.34, COPY["s14_step1_title"],
        font_size=12.5, bold=True, color=PURPLE_BG,
    )
    _add_textbox(
        slide, 0.80, 1.96, 5.55, 1.80, COPY["s14_step1_body"],
        font_size=11, color=RGBColor(0xE2, 0xE8, 0xF0),
    )

    _add_rect(slide, 6.78, 1.40, 5.95, 2.52, DARK_SLATE, TEAL, 1.2, True)
    _add_textbox(
        slide, 6.98, 1.54, 5.55, 0.34, COPY["s14_step2_title"],
        font_size=12.5, bold=True, color=TEAL_BG,
    )
    _add_textbox(
        slide, 6.98, 1.96, 5.55, 1.80, COPY["s14_step2_body"],
        font_size=11, color=RGBColor(0xE2, 0xE8, 0xF0),
    )

    team_cols = [TEAL, BLUE, PURPLE]
    for idx, (team_item, col) in enumerate(zip(COPY["s14_team"], team_cols)):
        m_title, m_desc = team_item
        tx = 0.60 + idx * 4.11
        _add_rect(slide, tx, 4.22, 3.91, 1.72, DARK_SLATE, col, 1.1, True)
        _add_textbox(
            slide, tx + 0.16, 4.36, 3.59, 0.36, m_title, font_size=12,
            bold=True, color=WHITE,
        )
        _add_textbox(
            slide, tx + 0.16, 4.78, 3.59, 1.00, m_desc, font_size=10.5,
            color=RGBColor(0xCB, 0xD5, 0xE1),
        )

    _add_rect(slide, 0.60, 6.22, 12.13, 0.66, TEAL, None, 0, True)
    _add_textbox(
        slide, 0.80, 6.34, 11.73, 0.42, COPY["s14_closing"],
        font_size=13, bold=True, color=WHITE, align=PP_ALIGN.CENTER,
    )

    _set_notes(slide, COPY["s14_notes"])


def main() -> None:
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    prs = Presentation()
    prs.slide_width = SLIDE_W
    prs.slide_height = SLIDE_H

    build_slide_01_cover(prs)
    build_slide_02_dataset_overview(prs, metrics)
    build_slide_03_imbalance_missing(prs)
    build_slide_04_eda_scatter_risk(prs)
    build_slide_05_steps_boxplot(prs)
    build_slide_06_mvi_missingno(prs, metrics)
    build_slide_07_synthetic(prs)
    build_slide_08_algorithms(prs)
    build_slide_09_raw_vs_processed(prs)
    build_slide_10_metrics_roc_pr(prs, metrics)
    build_slide_11_confusion(prs)
    build_slide_12_explainability(prs)
    build_slide_13_tabnet_training(prs)
    build_slide_14_conclusion(prs)

    OUT_PPTX.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(OUT_PPTX))
    print(f"Generated presentation file: {OUT_PPTX}")


if __name__ == "__main__":
    main()
