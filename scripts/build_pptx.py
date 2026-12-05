"""Diabetes 130-US Hospitals — 20 Slaytlık Sözlü Sunum Oluşturucu.

``reports/presentation_metrics.json`` verilerini ve hem zorunlu (``01``–``07``)
hem de EDA/öncesi-sonrası (``p01``–``p05``) yüksek çözünürlüklü grafikleri
kullanarak ``reports/Diabetes_30Gun_Yeniden_Yatis_Sunum.pptx`` dosyasını
üretir. Tüm görseller en-boy oranı korunarak yerleştirilir ve her slaytta
Ümit için Türkçe konuşmacı notu yer alır.
"""

import json
from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
REPORTS_DIR = ROOT / "reports"
FIG_DIR = REPORTS_DIR / "figures"
PRES_FIG_DIR = FIG_DIR / "presentation"
METRICS_PATH = REPORTS_DIR / "presentation_metrics.json"
OUT_PPTX = REPORTS_DIR / "Diabetes_30Gun_Yeniden_Yatis_Sunum.pptx"

SLIDE_W = Inches(13.333)
SLIDE_H = Inches(7.5)
FONT_NAME = "Calibri"

# Renk Paleti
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

AMBER = RGBColor(0xD9, 0x77, 0x06)
AMBER_BG = RGBColor(0xFE, 0xF3, 0xC7)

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
    italic: bool = False,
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
    tf.margin_left = Inches(0.04)
    tf.margin_right = Inches(0.04)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)
    p = tf.paragraphs[0]
    p.alignment = align
    run = p.add_run()
    run.text = text
    run.font.name = FONT_NAME
    run.font.size = Pt(font_size)
    run.font.bold = bold
    run.font.italic = italic
    run.font.color.rgb = color
    return tb


def _add_bullets(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    items: list[tuple[str, str]],
    font_size: int = 11,
    space_after: int = 6,
    text_color: RGBColor = DARK_SLATE,
    lead_color: RGBColor = NAVY,
):
    """Başlıklı madde listesi ekler: [(kalın_önek, normal_açıklama), ...]."""
    tb = slide.shapes.add_textbox(
        Inches(left), Inches(top), Inches(width), Inches(height)
    )
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.04)
    tf.margin_right = Inches(0.04)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)

    for idx, (lead, body) in enumerate(items):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.space_after = Pt(space_after)
        p.line_spacing = 1.15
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
    total_slides: int,
    kicker: str,
    title: str,
    accent: RGBColor = TEAL,
) -> None:
    _set_slide_bg(slide, BG_LIGHT)
    _add_rect(slide, 0.0, 0.0, 13.333, 0.08, NAVY)
    _add_rect(slide, 0.0, 0.08, 13.333, 0.94, WHITE)
    _add_rect(slide, 0.50, 1.00, 12.333, 0.025, BORDER)
    _add_rect(slide, 0.50, 1.00, 2.20, 0.035, accent)

    _add_textbox(
        slide,
        0.50,
        0.14,
        12.3,
        0.26,
        kicker.upper(),
        font_size=10,
        bold=True,
        color=accent,
    )
    _add_textbox(
        slide,
        0.50,
        0.38,
        12.3,
        0.54,
        title,
        font_size=21,
        bold=True,
        color=NAVY,
    )

    # Alt bilgi çubuğu
    _add_rect(slide, 0.50, 7.12, 12.333, 0.015, BORDER)
    _add_textbox(
        slide,
        0.50,
        7.16,
        8.5,
        0.26,
        "Diabetes 130-US Hospitals (UCI ID 296)  |  "
        "Veri Bilimi Dönem Projesi",
        font_size=9,
        color=MUTED,
    )
    _add_textbox(
        slide,
        10.5,
        7.16,
        2.333,
        0.26,
        f"Slayt {slide_num} / {total_slides}",
        font_size=9,
        bold=True,
        color=SLATE,
        align=PP_ALIGN.RIGHT,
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
    title_size: int = 13,
):
    _add_rect(
        slide, left, top, width, height, bg_color, BORDER, 0.75, rounded=True
    )
    _add_rect(slide, left, top, width, 0.06, accent)
    if title:
        _add_textbox(
            slide,
            left + 0.14,
            top + 0.12,
            width - 0.28,
            0.34,
            title,
            font_size=title_size,
            bold=True,
            color=NAVY,
        )


def _add_picture_fit(
    slide,
    img_path: Path,
    left: float,
    top: float,
    max_w: float,
    max_h: float,
):
    """Görseli en-boy oranını hiç bozmadan hedef kutu içine ortalar."""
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
    font_size: int = 10,
    highlight_row: int = None,
    highlight_bg: RGBColor = TEAL_BG,
):
    n_rows = len(rows) + 1
    n_cols = len(headers)
    shape = slide.shapes.add_table(
        n_rows,
        n_cols,
        Inches(left),
        Inches(top),
        Inches(width),
        Inches(height),
    )
    tbl = shape.table
    if col_widths:
        for idx, cw in enumerate(col_widths):
            tbl.columns[idx].width = Inches(cw)

    # Başlık satırı
    for c_idx, h_text in enumerate(headers):
        cell = tbl.cell(0, c_idx)
        cell.fill.solid()
        cell.fill.fore_color.rgb = NAVY
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        cell.margin_left = Inches(0.06)
        cell.margin_right = Inches(0.06)
        cell.margin_top = Inches(0.04)
        cell.margin_bottom = Inches(0.04)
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


def _fmt_num(v: float, digits: int = 2) -> str:
    return f"{v:.{digits}f}".replace(".", ",")


# =========================================================================
# SLAYT 1–20 OLUŞTURUCULAR
# =========================================================================
def build_slide_01(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _set_slide_bg(slide, NAVY)
    _add_rect(slide, 0.0, 0.0, 0.22, 7.5, TEAL)
    _add_rect(slide, 0.22, 0.0, 0.06, 7.5, BLUE)

    # Üst rozet
    _add_rect(slide, 0.85, 0.72, 4.35, 0.38, DARK_SLATE, TEAL, 1.0, True)
    _add_textbox(
        slide,
        0.95,
        0.76,
        4.15,
        0.30,
        "VERİ BİLİMİ DÖNEM PROJESİ  |  UCI ML REPOSITORY ID 296",
        font_size=10.5,
        bold=True,
        color=TEAL_BG,
    )

    _add_textbox(
        slide,
        0.85,
        1.40,
        11.6,
        1.55,
        "Diyabet Hastalarında 30 Günlük\nHastaneye Yeniden Yatış Tahmini",
        font_size=38,
        bold=True,
        color=WHITE,
    )
    _add_textbox(
        slide,
        0.85,
        3.12,
        11.3,
        0.85,
        "Yüksek Boyutlu ve Dengesiz Klinik Tablo Verisinde Uçtan Uca "
        "Veri Kalitesi, MICE Eksik Veri Doldurma,\nSMOTE & CTGAN Sentetik "
        "Veri Üretimi ve Perceptron / LightGBM / TabNet Karşılaştırması",
        font_size=16,
        color=RGBColor(0xCB, 0xD5, 0xE1),
    )

    # Özet istatistik şeridi
    kpis = [
        ("101.766", "Hasta Yatış Kaydı", TEAL),
        ("42 -> 154", "Özellik Dönüşümü", BLUE),
        ("1 : 7,96", "Şiddetli Sınıf Dengesizliği", CORAL),
        ("3 Mimari", "Perceptron · GBDT · TabNet", PURPLE),
    ]
    for idx, (big, sub, col) in enumerate(kpis):
        x = 0.85 + idx * 2.95
        _add_rect(slide, x, 4.30, 2.72, 1.12, DARK_SLATE, col, 1.2, True)
        _add_textbox(
            slide, x + 0.14, 4.38, 2.44, 0.52, big, font_size=24,
            bold=True, color=WHITE,
        )
        _add_textbox(
            slide, x + 0.14, 4.94, 2.44, 0.36, sub, font_size=11,
            color=RGBColor(0x94, 0xA3, 0xB8),
        )

    # Ekip kutusu
    _add_rect(slide, 0.85, 5.78, 11.58, 1.15, DARK_SLATE, BORDER, 0.6, True)
    roles = [
        (
            "Ümit (Tek Sözlü Sunucu)",
            "Veri Mimarı & Kalite Uzmanı — Faz 1–3 & Sunum", TEAL_BG,
        ),
        (
            "Ertuğrul (Kod Savunması 1)",
            "Klasik & Ağaç Modelleri Uzmanı — Faz 4", BLUE_BG,
        ),
        (
            "Yunus Emre (Kod Savunması 2)",
            "TabNet & Analitik Uzmanı — Faz 5", PURPLE_BG,
        ),
    ]
    for idx, (name, desc, col) in enumerate(roles):
        rx = 1.05 + idx * 3.82
        _add_textbox(
            slide, rx, 5.90, 3.65, 0.34, name, font_size=12.5,
            bold=True, color=col,
        )
        _add_textbox(
            slide, rx, 6.26, 3.65, 0.52, desc, font_size=10.5,
            color=RGBColor(0xCB, 0xD5, 0xE1),
        )

    _set_notes(
        slide,
        "Merhaba hocam, merhaba arkadaşlar. Ben Ümit; ekibimizde veri "
        "kalitesi, "
        "eksik veri doldurma ve sentetik veri süreçlerini yönettim, bugün de "
        "projemizin tüm iş mantığını ve bulgularını sunacağım. Ardından kod "
        "savunmasında Ertuğrul Faz 4 klasik ve ağaç modellerini, Yunus Emre "
        "ise Faz 5 TabNet ve zorunlu teşhis grafiklerini satır satır "
        "anlatacak.\n\n"
        "Projemizde 101.766 diyabet hastası kaydı üzerinde 'taburcu olduktan "
        "sonraki 30 gün içinde yeniden yatış' riskini tahmin eden uçtan uca "
        "bir "
        "makine öğrenmesi boru hattı kurduk.",
    )


def build_slide_02(prs: Presentation, total: int) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _add_header_footer(
        slide,
        2,
        total,
        "Bölüm 1 · Problem & Şartname Uyumu",
        "Klinik / İş Problemi ve Proje Kısıtlarına %100 Uyum",
        TEAL,
    )

    # Sol kolon: Klinik & iş problemi
    _add_card(
        slide,
        0.50,
        1.22,
        6.10,
        5.65,
        "Neden 30 Günlük Yeniden Yatış Kritik?",
        CORAL,
    )
    _add_bullets(
        slide,
        0.68,
        1.72,
        5.74,
        4.90,
        [
            (
                "Sağlık Ekonomisi Etkisi",
                "Taburcu sonrası ilk 30 gün içindeki beklenmedik dönüşler "
                "hastane yatak kapasitesini kilitler ve maliyeti artırır.",
            ),
            (
                "Hasta Güvenliği",
                "Yetersiz ilaç düzenlemesi (insülin/A1C takibi) veya erken "
                "taburculuk, önlenebilir komplikasyonlara yol açar.",
            ),
            (
                "Hedef Değişken Tanımı",
                "Ham 3 sınıflı hedef ('NO', '>30', '<30'), klinik aciliyete "
                "göre ikili sınıfa çevrildi: Sınıf 1 = '<30 gün' (%11,16), "
                "Sınıf 0 = diğerleri (%88,84).",
            ),
            (
                "Temel Zorluklar",
                "Yüksek boyut (154 kodlanmış sütun), gizli yapısal eksikler, "
                "aşırı sağa çarpık uç değerler ve 1:7,96 dengesizlik.",
            ),
            (
                "Çözüm Stratejisi",
                "Veriyi doğrudan modele sokmak yerine önce temizlik, MICE, "
                "ölçekleme ve sentetik veri kalitesi doğrulanmış boru hattı.",
            ),
        ],
        font_size=12,
        space_after=10,
    )

    # Sağ kolon: 5 Şartname kuralı kartı
    _add_card(
        slide,
        6.85,
        1.22,
        5.98,
        5.65,
        "Resmi Şartname Alt Sınırları Kontrolü",
        TEAL,
    )
    rows = [
        ["Örneklem Sayısı", ">= 20.000 satır", "101.766 satır", "SAĞLANDI"],
        ["Özellik Sayısı", ">= 20 sütun", "47 ham -> 42 temiz", "SAĞLANDI"],
        ["Kategorik Oran", ">= %30", "%83,0 (temiz %80,95)", "SAĞLANDI"],
        ["Eksik Veri (NaN)", ">= %5,0", "%6,00 (doğal+MCAR)", "SAĞLANDI"],
        ["Sınıf Dengesizliği", ">= 1 : 3", "1 : 7,96", "SAĞLANDI"],
        [
            "Sentetik & Model", "2 Sentetik + 3 Model",
            "SMOTE+CTGAN / 3 Model", "SAĞLANDI",
        ],
    ]
    _add_table(
        slide,
        7.05,
        1.78,
        5.58,
        4.10,
        ["Kriter", "Şartname", "Projemiz", "Durum"],
        rows,
        col_widths=[1.55, 1.35, 1.65, 1.03],
        font_size=10.5,
    )
    _add_rect(slide, 7.05, 6.08, 5.58, 0.58, TEAL_BG, TEAL, 0.8, True)
    _add_textbox(
        slide,
        7.18,
        6.16,
        5.32,
        0.42,
        "Accuracy metriği proje boyunca KESİNLİKLE yasaklandı; tüm "
        "kararlar Macro F1, Weighted F1, ROC-AUC ve PR-AUC ile alındı.",
        font_size=10.5,
        bold=True,
        color=TEAL_DARK,
    )

    _set_notes(
        slide,
        "Hocam ilk olarak iş problemimizi ve şartname sınırlarını özetlemek "
        "istiyorum. Sağlık sektöründe 30 gün içinde tekrar hastaneye yatış "
        "hem hasta sağlığı hem de hastane maliyeti açısından en kritik risk "
        "göstergesidir. Biz veri setindeki 'NO', '>30' ve '<30' sınıflarını "
        "klinik aciliyeti yakalamak için '<30 gün' pozitif (Sınıf 1 = %11,16) "
        "olacak şekilde ikili sınıflandırmaya dönüştürdük.\n\n"
        "Sağdaki tabloda gördüğünüz gibi 101.766 satır, 42 temiz klinik "
        "özellik (%80,95'i kategorik), enjeksiyon sonrası %6,00 eksik veri ve "
        "1:7,96 sınıf dengesizliği ile şartnamedeki tüm alt sınırları "
        "fazlasıyla sağlıyoruz.",
    )


def build_slide_03(prs: Presentation, metrics: dict, total: int) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _add_header_footer(
        slide,
        3,
        total,
        "Bölüm 1 · Veri Kaynağı ve Genel Özellikler",
        "Veri Setini Neden Seçtik? Kaynak, Min–Max ve Dağılım Özeti",
        BLUE,
    )

    # Üst 3 bilgi kartı
    cards = [
        (
            "Kaynak & Kimlik",
            "UCI ML Repository (ID 296)\nStrack et al., 2014 — 130 ABD\n"
            "hastanesi, 10 yıllık (1999–2008)\n101.766 klinik yatış kaydı.",
            BLUE,
        ),
        (
            "Neden Bu Veri Seti?",
            "Gerçek tıbbi karmaşıklık: hem tanı\nkodları (ICD-9) hem "
            "ilaç/lab\n"
            "sayıları hem de yapısal gizli\neksikler ve sınıf dengesizliği.",
            TEAL,
        ),
        (
            "Özel Klinik Tuzaklar",
            "'?' gerçek eksiktir; fakat A1C ve\nglukozda 'None' = 'test "
            "yapılmadı'\n"
            "demektir! keep_default_na=False\nile bu ayrımı koruduk.",
            AMBER,
        ),
    ]
    for idx, (ctitle, cbody, col) in enumerate(cards):
        cx = 0.50 + idx * 4.18
        _add_card(slide, cx, 1.18, 3.96, 1.62, ctitle, col, WHITE, 12.5)
        _add_textbox(
            slide, cx + 0.14, 1.62, 3.68, 1.08, cbody, font_size=10.5,
            color=SLATE,
        )

    # Alt kısım: 8 sayısal özellik Min/Q1/Medyan/Ort/Q3/Max/Std tablosu
    _add_textbox(
        slide,
        0.50,
        2.92,
        12.3,
        0.32,
        "8 Sayısal Klinik Özelliğin Ham Dağılım İstatistikleri (n = 101.766):",
        font_size=12,
        bold=True,
        color=NAVY,
    )
    num_stats = metrics["descriptive_stats"]["numeric_stats"]
    t_rows = []
    for row in num_stats:
        t_rows.append([
            row["feature"],
            f"{int(row['min'])}",
            f"{int(row['q1'])}",
            f"{int(row['median'])}",
            _fmt_num(row["mean"], 2),
            f"{int(row['q3'])}",
            f"{int(row['max'])}",
            _fmt_num(row["std"], 2),
            f"{int(row['post_clip_max'])} ({row['clipped_rows']:,})".replace(
                ",", "."
            ),
        ])
    _add_table(
        slide,
        0.50,
        3.30,
        12.33,
        3.58,
        [
            "Özellik", "Min", "Q1", "Medyan", "Ortalama", "Q3",
            "Ham Max", "Std", "Kırpma Sonrası Max (Satır)",
        ],
        t_rows,
        col_widths=[2.35, 0.70, 0.70, 0.85, 1.00, 0.70, 0.95, 0.88, 2.20],
        font_size=10,
    )

    _set_notes(
        slide,
        "Bu veri setini seçmemizin üç ana nedeni var: Kaynağı güvenilir (UCI "
        "ID "
        "296, Strack ve arkadaşlarının 130 ABD hastanesinden topladığı 10 "
        "yıllık "
        "klinik kayıtlar), hem kategorik hem sayısal alanları bir arada "
        "barındırıyor "
        "ve gerçek hayattaki veri kirliğini birebir yansıtıyor.\n\n"
        "Önemli bir alan bilgisi keşfimiz şu oldu: CSV dosyasında 'None' "
        "yazan "
        "yerler pandas'ın varsayılanında NaN sanılıyordu; oysa A1Cresult ve "
        "max_glu_serum sütunlarında 'None', hastaya bu testin yapılmadığı "
        "anlamına gelen geçerli bir kategoridir. Sadece '?' eksik değerdir. "
        "Alttaki tabloda 8 sayısal özelliğin min, çeyreklik, ortalama ve ham "
        "maksimumlarını görüyorsunuz: örneğin num_lab_procedures 1 ile 132 "
        "arasında, num_medications 1 ile 81 arasında, number_emergency ise "
        "medyanı 0 olmasına rağmen maksimum 76'ya kadar uzanıyor — sağa "
        "çarpık "
        "uç değerlere birazdan boxplot üzerinde yakından bakacağız.",
    )


def build_slide_04(prs: Presentation, total: int) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _add_header_footer(
        slide,
        4,
        total,
        "Bölüm 2 · Keşifsel Veri Analizi (EDA) I",
        "Sınıf Dengesizliği (1:7,96), Accuracy Tuzağı ve Eksik Veri Haritası",
        CORAL,
    )

    _add_picture_fit(
        slide,
        PRES_FIG_DIR / "p01_dataset_overview_imbalance.png",
        0.50,
        1.14,
        12.33,
        4.68,
    )

    cards = [
        (
            "Accuracy Neden Yasak?",
            "Her hastaya '0' tahmini veren sahte bir model bile %88,84 "
            "Accuracy alır; ama hayati riskteki 11.357 hastanın 0'ını "
            "yakalar.",
            CORAL,
            CORAL_BG,
        ),
        (
            "Gizli Eksik Kodlar Keşfedildi",
            "IDS_mapping.csv incelendiğinde 'Not Mapped / NULL' olan ID "
            "kodları (10.396+4.680+7.067 kayıt) gerçek NaN'a çevrildi.",
            AMBER,
            AMBER_BG,
        ),
        (
            "Sütun Eleme Kararı",
            "%96,86 eksik 'weight' ve sıfır varyanslı 4 ilaç sütunu yalnızca "
            "X_train istatistiklerine bakılarak elendi (47 -> 42 özellik).",
            TEAL,
            TEAL_BG,
        ),
    ]
    for idx, (ct, cb, acc, bg) in enumerate(cards):
        cx = 0.50 + idx * 4.18
        _add_card(slide, cx, 5.88, 3.96, 1.16, ct, acc, bg, 11)
        _add_textbox(slide, cx + 0.12, 6.26, 3.72, 0.72, cb, font_size=9.8)

    _set_notes(
        slide,
        "İlk EDA görselimiz veri setindeki iki temel zorluğu net biçimde "
        "gösteriyor. Sol tarafta Sınıf 0 (%88,84 — 90.409 kayıt) ile 30 gün "
        "içinde dönen Sınıf 1 (%11,16 — 11.357 kayıt) arasındaki 1:7,96'lık "
        "dengesizliği görüyoruz. Bu yüzden herkese sağlıklı diyen boş bir "
        "model %88,8 accuracy alacağı için Accuracy'yi tamamen yasakladık.\n\n"
        "Sağ tarafta ise sadece '?' işaretlerini değil, IDS_mapping "
        "dosyasından "
        "çıkardığımız 'Not Mapped / Unknown / NULL' kodlarını da gerçek NaN'a "
        "çevirdiğimizdeki eksik oranlarını görüyoruz: weight sütunu %96,86 "
        "eksik olduğu için sadece train setine bakarak eledik; "
        "medical_specialty "
        "(%49,08) ve payer_code (%39,56) ise bilgi taşıdığı için koruduk.",
    )


def build_slide_05(prs: Presentation, total: int) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _add_header_footer(
        slide,
        5,
        total,
        "Bölüm 2 · Keşifsel Veri Analizi (EDA) II",
        "Görsel İlişki Analizi: Scatterplot ve Klinik Risk Tırmanışı",
        BLUE,
    )

    _add_picture_fit(
        slide,
        PRES_FIG_DIR / "p03_eda_scatterplot_and_risk.png",
        0.50,
        1.14,
        12.33,
        4.72,
    )

    _add_card(
        slide, 0.50, 5.92, 5.98, 1.12,
        "Scatterplot Bulgusu (Sol Grafik)", BLUE, WHITE, 11.5,
    )
    _add_textbox(
        slide, 0.64, 6.32, 5.70, 0.66,
        "Yatış süresi uzadıkça ilaç sayısı doğrusal olarak artıyor (r = "
        "0,47). "
        "Ancak Sınıf 0 ve Sınıf 1 noktaları bu iki değişkende iç içe; tek "
        "başına doğrusal ayrım yetmez — ağaç/derin modeller şart.",
        font_size=10.2, color=SLATE,
    )

    _add_card(
        slide, 6.72, 5.92, 6.11, 1.12,
        "Klinik Risk Tırmanışı (Sağ Grafik)", CORAL, WHITE, 11.5,
    )
    _add_textbox(
        slide, 6.86, 6.32, 5.83, 0.66,
        "Önceki yıl hiç yatarak yatışı olmayanlarda <30g oranı %8,4 iken; "
        "5+ yatışlı kronik hastalarda %36,4'e (4,3 katına!) fırlıyor. Bu "
        "değişken ileride TabNet ve GBDT'de en güçlü sinyal olacak.",
        font_size=10.2, color=SLATE,
    )

    _set_notes(
        slide,
        "İkinci görsel analizimizde özellikler arasındaki ilişkileri ve sınıf "
        "riskinin nereden geldiğini inceledik. Soldaki Scatterplot'ta "
        "hastanın "
        "yatış süresi (time_in_hospital) ile aldığı ilaç sayısı "
        "(num_medications) "
        "arasında pozitif bir korelasyon (r = 0,47) görüyoruz. Ama kırmızı ve "
        "mavi noktalar iki boyutlu düzlemde üst üste biniyor; yani basit "
        "doğrusal "
        "bir sınırla ayırmak zor — bu da neden doğrusal Perceptron'un "
        "yetmeyeceğini "
        "ve GBDT/TabNet gibi doğrusal olmayan modellere ihtiyaç duyacağımızı "
        "en "
        "baştan kanıtlıyor.\n\n"
        "Sağ grafikte ise çok güçlü bir klinik bulgu var: Önceki yatış sayısı "
        "(number_inpatient) 0 iken yeniden yatış oranı %8,4 iken, 5 ve üzeri "
        "yatışlarda %36,4'e çıkıyor!",
    )


def build_slide_06(prs: Presentation, total: int) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _add_header_footer(
        slide,
        6,
        total,
        "Bölüm 3 · Adım Adım Pipeline (Önce -> İşlem -> Sonra)",
        "Veri Setinin Dönüşüm Yolculuğu: Her Adımın Somut Etkisi",
        TEAL,
    )

    # Üst 6 adım akış kutucuğu
    steps = [
        ("1. Ham Veri", "101.766 x 50\n'?' ve gizli kodlar"),
        ("2. Temizlik", "101.766 x 42\nSabit/boş elendi"),
        ("3. Split + MCAR", "81.412 / 20.354\nNaN -> %6,00"),
        ("4. MICE + Kırpma", "0 NaN | P01–P99\nOutlier kontrolü"),
        ("5. Enc + Scale", "154 Sütun\nOrt~0, Std~1"),
        ("6. Sentetik", "SMOTE & CTGAN\n1:1 Dengeli Train"),
    ]
    for idx, (st_t, st_b) in enumerate(steps):
        sx = 0.50 + idx * 2.08
        col = TEAL if idx >= 3 else BLUE
        _add_rect(slide, sx, 1.22, 1.92, 0.96, WHITE, col, 1.2, True)
        _add_textbox(
            slide, sx + 0.08, 1.28, 1.76, 0.30, st_t, font_size=11,
            bold=True, color=col, align=PP_ALIGN.CENTER,
        )
        _add_textbox(
            slide, sx + 0.08, 1.58, 1.76, 0.54, st_b, font_size=9.5,
            color=DARK_SLATE, align=PP_ALIGN.CENTER,
        )

    rows = [
        [
            "1. Ham CSV Okuma",
            "101.766 x 50 (? + 'None')",
            "keep_default_na=False + hedef kodlama",
            "'None' korundu; 47 ham özellik (%83 kat.)",
        ],
        [
            "2. Şema & Kopya Temizliği",
            "Gizli ID kodları + 3 geçersiz cinsiyet",
            "clean_records + find_invalid_columns (Train)",
            "weight + 4 sabit sütun elendi -> 42 özellik",
        ],
        [
            "3. Split & NaN Enjeksiyonu",
            "Temizlik sonrası doğal %2,72 NaN",
            "80/20 Stratified Split -> MCAR enjeksiyon",
            "81.412 Train / 20.354 Test | %6,00 NaN",
        ],
        [
            "4. Uç Değer & MVI",
            "Lab max=132, Acil max=76, %6,00 NaN",
            "QuantileClipper (P01-P99) + MICE (Ridge)",
            "Lab max=85, Acil max=3 | %0,00 NaN",
        ],
        [
            "5. Encoding & Scaling",
            "42 karışık sütun (5 yüksek kardinalite)",
            "5-Fold TargetEncoder + OHE + StandardScaler",
            "154 sayısal sütun; tüm modeller hazır",
        ],
        [
            "6. Sentetik Dengeleme",
            "Train sınıf dengesi 1 : 7,96 (%11,16 poz.)",
            "Yalnızca X_train üzerinde SMOTE & CTGAN",
            "144.652 satır (1:1 dengeli) | X_test %100 gerçek",
        ],
    ]
    _add_table(
        slide,
        0.50,
        2.36,
        12.33,
        4.52,
        [
            "Adım", "Önceki Durum (Önce)", "Uygulanan İşlem",
            "Sonraki Durum (Sonra)",
        ],
        rows,
        col_widths=[2.35, 3.10, 3.45, 3.43],
        font_size=10.5,
        highlight_row=3,
    )

    _set_notes(
        slide,
        "Bu slayt projemizin omurgasıdır; veri seti başlangıçta nasıldı, adım "
        "adım hangi tekniği uyguladık ve sonrasında hangi duruma geldiğini "
        "net "
        "şekilde gösteriyor. 101.766x50 ham tablo ile başladık. Önce 'None' "
        "kategorilerini bozmadan okuduk, ardından yapısal gizli eksikleri "
        "ortaya "
        "çıkardık ve yalnızca train setine bakarak %96,86 boş olan weight ile "
        "sıfır varyanslı 4 ilaç sütununu attık — böylece 42 temiz özellik "
        "kaldı.\n\n"
        "Veriyi daha en başta %80/%20 Stratified böldük. Doğal eksik oranı "
        "%2,72 "
        "kaldığı için şartnamenin en az %5 sınırını güvenle aşmak adına "
        "tekrarlanabilir MCAR enjeksiyonla %6,00 seviyesine çıkardık. "
        "Ardından "
        "P01-P99 Winsorization kırpma, MICE doldurma, Target/One-Hot Encoding "
        "ve StandardScaler uygulayarak veriyi 154 temiz boyuta taşıdık. Test "
        "setimizdeki 20.354 hasta ise sonuna kadar %100 gerçek kaldı.",
    )


def build_slide_07(prs: Presentation, total: int) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _add_header_footer(
        slide,
        7,
        total,
        "Bölüm 3 · Veri Kalitesi, Kırpma ve Data Leakage Önleme",
        "Aykırı Değer Boxplot Karşılaştırması ve Sızıntısız Pipeline Mimarisi",
        TEAL,
    )

    _add_picture_fit(
        slide,
        PRES_FIG_DIR / "p02_before_after_boxplot_outliers.png",
        0.50,
        1.14,
        8.25,
        5.82,
    )

    _add_card(
        slide, 8.95, 1.18, 3.88, 2.72,
        "Neden Satır Silmedik, Kırptık?", CORAL, WHITE, 12,
    )
    _add_bullets(
        slide,
        9.09,
        1.64,
        3.60,
        2.15,
        [
            (
                "Klinik Bilgi Kaybını Önleme",
                "Acile 76 kez gelen hasta gerçek yüksek risktir; silmek "
                "yerine "
                "P01–P99 Winsorization ile 3'e kırptık.",
            ),
            (
                "Model İstikrarı",
                "Lineer Perceptron ve sinir ağlarında aşırı gradyan "
                "sıçramalarını "
                "engelledi (5.499 hücre kırpıldı).",
            ),
        ],
        font_size=10,
        space_after=6,
    )

    _add_card(
        slide, 8.95, 4.08, 3.88, 2.86,
        "Data Leakage (Veri Sızıntısı) Kalkanı", TEAL, TEAL_BG, 12,
    )
    _add_bullets(
        slide,
        9.09,
        4.54,
        3.60,
        2.30,
        [
            ("Önce Split", "%80 Train / %20 Test en başta ayrıldı."),
            (
                "Sadece X_train.fit()",
                "Quantile sınırları, MICE katsayıları, TargetEncoder ve "
                "StandardScaler istatistikleri yalnız X_train'den öğrenildi.",
            ),
            (
                "Dokunulmamış X_test",
                "Sentetik üretim ve Optuna CV asla X_test'i görmedi.",
            ),
        ],
        font_size=10,
        space_after=6,
        lead_color=TEAL_DARK,
    )

    _set_notes(
        slide,
        "Soldaki Boxplot grafikleri, P01–P99 Winsorization kırpma işleminin "
        "dört kritik sayısal özellik üzerindeki etkisini doğrudan gösteriyor: "
        "kırmızı kutular ham veri, turkuaz kutular kırpma sonrası durum. "
        "Laboratuvar test sayısı maksimum 132'den 85'e, ilaç sayısı 81'den "
        "43'e, "
        "önceki yatarak yatış 21'den 6'ya ve acil başvurusu 76'dan 3'e "
        "çekildi.\n\n"
        "Burada hocam önemli bir mühendislik kararımız var: 76 acil başvurusu "
        "olan hastayı satır olarak silseydik en kritik risk grubunu "
        "kaybederdik; "
        "bunun yerine sadece X_train'den öğrendiğimiz %1–%99 eşiklerine "
        "kırparak "
        "hem sinyali koruduk hem de Perceptron ve TabNet'in aşırı uç "
        "değerlerden "
        "bozulmasını önledik.",
    )


def build_slide_08(prs: Presentation, metrics: dict, total: int) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _add_header_footer(
        slide,
        8,
        total,
        "Bölüm 3 · Zorunlu Grafik 1 & Gelişmiş MVI",
        "Eksik Veri Örüntüleri (missingno) ve MVI Yöntem Karşılaştırması",
        BLUE,
    )

    _add_picture_fit(
        slide,
        FIG_DIR / "01_missingness_heatmap_dendrogram.png",
        0.50,
        1.14,
        6.25,
        4.60,
    )
    _add_picture_fit(
        slide,
        PRES_FIG_DIR / "p04_mvi_comparison_bar.png",
        6.90,
        1.14,
        5.93,
        3.40,
    )

    mvi = metrics["mvi_comparison"]
    rows = [
        [
            m["method"],
            _fmt_num(m["rmse"], 4),
            _fmt_num(m["mae"], 4),
            "Seçildi" if m["key"] == "mice" else "Referans / Alternatif",
        ]
        for m in mvi
    ]
    _add_table(
        slide,
        6.90,
        4.65,
        5.93,
        1.52,
        ["MVI Yöntemi", "RMSE", "MAE", "Karar"],
        rows,
        col_widths=[2.50, 0.90, 0.90, 1.63],
        font_size=9.5,
        highlight_row=2,
    )

    _add_rect(slide, 0.50, 5.86, 6.25, 1.10, BLUE_BG, BLUE, 0.8, True)
    _add_textbox(
        slide, 0.64, 5.94, 5.97, 0.94,
        "missingno Dendrogram Yorumu: Şeker ilaçları kümesi ve tanı kodları "
        "(diag_1, diag_2, diag_3) eksiklik örüntüsü açısından ayrı dallarda; "
        "hastane kabul/taburcu kodları arasında ise zayıf/orta eksiklik "
        "korelasyonu gözleniyor.",
        font_size=10, color=BLUE_DARK,
    )

    _add_rect(slide, 6.90, 6.26, 5.93, 0.70, TEAL_BG, TEAL, 0.8, True)
    _add_textbox(
        slide, 7.04, 6.32, 5.65, 0.58,
        "Neden MICE Kazandı? SimpleImputer sütun ortalaması basar, KNN seyrek "
        "154 boyutta gürültü alır; MICE ise diğer klinik değişkenlerle "
        "regresyon "
        "kurarak RMSE'yi 1,0328 -> 0,8711'e (%15,7) düşürdü.",
        font_size=9.5, bold=True, color=TEAL_DARK,
    )

    _set_notes(
        slide,
        "Solda Zorunlu Grafik 1'i, yani missingno kütüphanesiyle ürettiğimiz "
        "eksik veri ısı haritası ve hiyerarşik dendrogramını görüyorsunuz. "
        "Özellikle diag_1, diag_2, diag_3 ve kabul/taburcu kodlarının kendi "
        "içindeki eksik örüntüleri net şekilde kümeleniyor.\n\n"
        "Sağda ise 28.230 gizlenmiş test hücresi üzerinde üç farklı eksik "
        "veri "
        "doldurma yöntemini karşılaştırdık: Basit medyan/mod (SimpleImputer) "
        "1,0328 RMSE alırken, k=25 komşuluklu KNNImputer 0,9899 RMSE verdi. "
        "Ancak özellikler arası doğrusal ilişkileri iteratif regresyonla "
        "kullanan MICE (IterativeImputer), hatayı 0,8711 RMSE'ye çekerek "
        "baseline'a göre %15,7 iyileşme sağladı. Bu nedenle ana boru "
        "hattımızda "
        "MICE kullandık.",
    )


def build_slide_09(prs: Presentation, total: int) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _add_header_footer(
        slide,
        9,
        total,
        "Bölüm 4 · Sentetik Veri Üretimi ve Kalite Testleri",
        "İki Farklı Paradigma (SMOTE vs. CTGAN): İstatistiksel Sadakat ve "
        "TSTR",
        PURPLE,
    )

    # Üstte iki paradigma karşılaştırma kartı
    _add_card(
        slide, 0.50, 1.18, 6.00, 2.02,
        "Teknik 1: SMOTE (Geometrik / Komşuluk)", BLUE, WHITE, 12.5,
    )
    _add_bullets(
        slide, 0.64, 1.62, 5.72, 1.48,
        [
            (
                "Nasıl Çalışır?",
                "Azınlık sınıfı örnekleri ile k-en yakın komşuları "
                "arasında doğrusal interpolasyon yapar (k=5).",
            ),
            (
                "Avantajı",
                "2,2 saniyede çalışır; marjinal dağılımları (1-KS = "
                "0,8931) ve korelasyonları (|ΔCorr| = 0,0104) "
                "yüksek sadakatle korur.",
            ),
            (
                "Riski",
                "Sınır çizgisine yakın aşırı sentezleme yaparsa "
                "ağaçlarda aşırı uyuma yol açabilir.",
            ),
        ],
        font_size=10, space_after=4,
    )

    _add_card(
        slide, 6.83, 1.18, 6.00, 2.02,
        "Teknik 2: CTGAN (Derin Üretken Ağ / SDV)", PURPLE, WHITE, 12.5,
    )
    _add_bullets(
        slide, 6.97, 1.62, 5.72, 1.48,
        [
            (
                "Nasıl Çalışır?",
                "Koşullu Üretken Çekişmeli Ağ (Generator + Critic) "
                "ile karma ve çok modlu dağılımları sıfırdan sentezler.",
            ),
            (
                "Avantajı",
                "Gerçek hasta kopyası içermez (gizlilik yüksek); "
                "yeni çeşitlilik üretir.",
            ),
            (
                "Maliyeti",
                "50 epoch eğitim ~291 sn; yüksek boyutlu OHE uzayda "
                "mod yakalama hatası daha yüksektir (KS = 0,2943).",
            ),
        ],
        font_size=10, space_after=4,
    )

    # Alt sol: İstatistiksel kalite tablosu
    _add_textbox(
        slide,
        0.50,
        3.34,
        5.8,
        0.30,
        "İstatistiksel Kalite Özeti (Ortalama):",
        font_size=11.5,
        bold=True,
        color=NAVY,
    )
    stat_rows = [
        ["SMOTE (imblearn)", "0,1069", "0,8931", "0,0806", "0,0104", "2,2 sn"],
        [
            "CTGAN (sdv, 50 ep.)", "0,2943", "0,7057", "0,2113", "0,0880",
            "291,1 sn",
        ],
    ]
    _add_table(
        slide, 0.50, 3.68, 5.95, 1.45,
        ["Yöntem", "Ort. KS", "1 - KS", "Wasserstein", "|ΔCorr|", "Süre"],
        stat_rows,
        col_widths=[1.75, 0.80, 0.80, 1.00, 0.80, 0.80],
        font_size=9.5,
        highlight_row=0,
    )

    _add_rect(slide, 0.50, 5.30, 5.95, 1.62, PURPLE_BG, PURPLE, 0.8, True)
    _add_textbox(
        slide, 0.64, 5.38, 5.67, 0.28,
        "Kritik Yorum (TSTR vs. TRTR):", font_size=11, bold=True, color=PURPLE,
    )
    _add_textbox(
        slide, 0.64, 5.68, 5.67, 1.18,
        "Hiç gerçek hasta görmeden %100 sentetik veriyle eğitilen modeller "
        "(TSTR) dahi gerçek eğitim (TRTR ROC-AUC = 0,6739) performansının "
        "%97–98'ine (SMOTE 0,6639, CTGAN 0,6531) ulaşmıştır. Bu da sentetik "
        "verinin klinik sinyali koruduğunu kanıtlar.",
        font_size=10, color=DARK_SLATE,
    )

    # Alt sağ: TSTR vs TRTR Tablosu
    _add_textbox(
        slide, 6.72, 3.34, 6.1, 0.30,
        "ML Fayda Testi — Gerçek X_test (20.354 Hasta) Üzerinde:",
        font_size=11.5, bold=True, color=NAVY,
    )
    tstr_rows = [
        [
            "TRTR (Gerçek Eğitim)", "LogReg", "0,5227", "0,7185", "0,6739",
            "0,2140",
        ],
        [
            "TRTR (Gerçek Eğitim)", "HistGB", "0,5208", "0,7102", "0,6722",
            "0,2217",
        ],
        [
            "TSTR — SMOTE (%100 Syn)", "LogReg", "0,5107", "0,7014", "0,6639",
            "0,2069",
        ],
        [
            "TSTR — CTGAN (%100 Syn)", "LogReg", "0,4936", "0,6786", "0,6531",
            "0,1881",
        ],
        [
            "Real + CTGAN (1:1 Dengeli)", "HistGB", "0,4959", "0,8398",
            "0,6636", "0,2029",
        ],
    ]
    _add_table(
        slide, 6.72, 3.68, 6.11, 3.24,
        ["Senaryo", "Model", "Macro F1", "W. F1", "ROC-AUC", "PR-AUC"],
        tstr_rows,
        col_widths=[2.15, 0.90, 0.80, 0.76, 0.78, 0.72],
        font_size=9.5,
        highlight_row=2,
    )

    _set_notes(
        slide,
        "Sınıf dengesizliğini incelemek için iki tamamen farklı paradigmaya "
        "sahip sentetik veri üreteci kurduk: Biri geometrik tabanlı SMOTE, "
        "diğeri ise derin üretken ağ tabanlı CTGAN. Her ikisi de veri "
        "sızıntısı "
        "olmaması için sadece X_train üzerinde eğitildi.\n\n"
        "İstatistiksel testlerde SMOTE, ortalama 0,1069 KS mesafesi ve "
        "0,0104 korelasyon sapmasıyla orijinal dağılıma çok daha sadık çıktı. "
        "Sağ alttaki TSTR (Train on Synthetic, Test on Real) tablosu ise "
        "en çarpıcı sonucu veriyor: Hiçbir gerçek hastayı görmeden yalnızca "
        "sentetik veriyle eğitilen Lojistik Regresyon, gerçek veriyle "
        "eğitilen "
        "TRTR'nin 0,6739 ROC-AUC skoruna neredeyse eşit olarak SMOTE'ta "
        "0,6639, CTGAN'de 0,6531 üretti. Ayrıca CTGAN'ın hiçbir gerçek "
        "hastayı "
        "kopyalamadığı için gizlilik açısından avantajlı, SMOTE'un ise hız "
        "ve sadakatte üstün olduğu dengesini (trade-off) ortaya koyduk.",
    )


def build_slide_10(prs: Presentation, total: int) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _add_header_footer(
        slide,
        10,
        total,
        "Bölüm 4 · Zorunlu Grafikler 2 & 3",
        "Sentetik Veri Görsel Doğrulama: KDE Dağılımları ve Korelasyon Farkı",
        PURPLE,
    )

    _add_picture_fit(
        slide,
        FIG_DIR / "02_real_vs_synthetic_distributions.png",
        0.50,
        1.14,
        6.05,
        4.60,
    )
    _add_picture_fit(
        slide,
        FIG_DIR / "03_correlation_difference_matrix.png",
        6.78,
        1.14,
        6.05,
        4.60,
    )

    _add_card(
        slide, 0.50, 5.84, 6.05, 1.14,
        "Grafik 2 Yorumu (Üst Üste KDE Dağılımları)", BLUE, WHITE, 11,
    )
    _add_textbox(
        slide, 0.64, 6.22, 5.77, 0.70,
        "SMOTE eğrisi (yeşil) gerçek pozitif dağılımın (mavi) tepe ve "
        "kuyruklarını yakından izlerken; CTGAN (kırmızı noktalı) ayrık "
        "sıfır yoğunluklu sütunlarda modları keskinleştirir.",
        font_size=10, color=SLATE,
    )

    _add_card(
        slide, 6.78, 5.84, 6.05, 1.14,
        "Grafik 3 Yorumu (|Corr_Real - Corr_Synthetic|)", CORAL, WHITE, 11,
    )
    _add_textbox(
        slide, 6.92, 6.22, 5.77, 0.70,
        "8 sayısal sütunda korelasyon farkı MAE: SMOTE 0,018 (tüm 13 "
        "sütunda 0,0104) ile neredeyse birebir; CTGAN 0,159 (tüm 13 "
        "sütunda 0,0880) olup ana klinik örüntü korunur.",
        font_size=10, color=SLATE,
    )

    _set_notes(
        slide,
        "Burada hocanın şartnamesindeki Zorunlu Grafik 2 ve Grafik 3'ü "
        "yan yana görüyoruz. Solda gerçek pozitif hastalarla SMOTE (yeşil) "
        "ve CTGAN (kırmızı noktalı) yoğunluk karşılaştırması var: SMOTE "
        "gerçek mavi eğrinin modlarını çok yakından takip ediyor. Sağda ise "
        "mutlak korelasyon fark matrisi bulunuyor: 8 sayısal sütunda SMOTE "
        "MAE 0,018 (tüm 13 sütunda 0,0104) ile neredeyse sıfır sapma "
        "gösterirken, CTGAN'de 0,159 seviyesinde kalıyor.",
    )


def build_slide_11(prs: Presentation, total: int) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _add_header_footer(
        slide,
        11,
        total,
        "Bölüm 5 · Algoritma Mantığı (1 / 2)",
        "Algoritmalar Nasıl Çalışıyor? Perceptron & GBDT (LightGBM)",
        BLUE,
    )

    # Sol Kart: Perceptron
    _add_card(
        slide, 0.50, 1.18, 5.98, 5.75,
        "Model 1: Perceptron (Doğrusal Referans / Baseline)", BLUE, WHITE, 14,
    )
    _add_bullets(
        slide,
        0.68,
        1.72,
        5.62,
        2.10,
        [
            (
                "Çalışma Mantığı",
                "154 özelliği ağırlıklarla çarpıp toplayarak veriyi tek bir "
                "düzlemle (hiper-düzlem) ikiye bölen en temel tek katmanlı "
                "yapay sinir ağı birimidir; hata yaptıkça ağırlığı eta0 "
                "oranında günceller.",
            ),
            (
                "Nasıl Ayarladık?",
                "5-Katlı Stratified CV ile eta0 ve class_weight='balanced' "
                "tarandı (en iyi: eta0=0,0001). Karar skoru expit ile [0,1] "
                "aralığına taşındı.",
            ),
        ],
        font_size=10.8, space_after=8,
    )
    _add_rect(slide, 0.68, 4.02, 5.62, 1.28, TEAL_BG, TEAL, 0.7, True)
    _add_textbox(
        slide, 0.80, 4.10, 5.38, 0.28, "Güçlü Yönleri:", font_size=11,
        bold=True, color=TEAL_DARK,
    )
    _add_textbox(
        slide, 0.80, 4.38, 5.38, 0.84,
        "• Saniyenin altında eğitilir; hızlı referans sınırı (benchmark) "
        "verir.\n"
        "• Sınıf ağırlığı eklendiğinde pozitif sınıf yakalaması %56'ya çıkar.",
        font_size=10, color=DARK_SLATE,
    )
    _add_rect(slide, 0.68, 5.44, 5.62, 1.32, CORAL_BG, CORAL, 0.7, True)
    _add_textbox(
        slide, 0.80, 5.52, 5.38, 0.28, "Zayıf Yönleri:", font_size=11,
        bold=True, color=CORAL_DARK,
    )
    _add_textbox(
        slide, 0.80, 5.80, 5.38, 0.88,
        "• Yalnızca doğrusal ayrılabilir ilişkileri öğrenebilir; özellik "
        "etkileşimlerini (ör. yaş x ilaç sayısı) yakalayamaz, çok yanlış "
        "alarm "
        "verir.",
        font_size=10, color=DARK_SLATE,
    )

    # Sağ Kart: LightGBM GBDT
    _add_card(
        slide, 6.85, 1.18, 5.98, 5.75,
        "Model 2: LightGBM GBDT (Ardışık Karar Ağaçları + Optuna)",
        TEAL, WHITE, 14,
    )
    _add_bullets(
        slide,
        7.03,
        1.72,
        5.62,
        2.10,
        [
            (
                "Çalışma Mantığı",
                "Yüzlerce küçük karar ağacını art arda kurar; her yeni ağaç "
                "bir önceki ağacın yaptığı hataları (gradyan artıkları) "
                "düzeltmeye odaklanır (leaf-wise büyüme + histogram hızı).",
            ),
            (
                "Nasıl Ayarladık?",
                "5-Katlı CV'de XGBoost'u (0,7052 AUC) geçen LightGBM (0,7063 "
                "AUC) seçildi; Optuna (20 deneme) ile derinlik, yaprak (55), "
                "L1/L2 ve scale_pos_weight (4,98) ayarlandı.",
            ),
        ],
        font_size=10.8, space_after=8,
    )
    _add_rect(slide, 7.03, 4.02, 5.62, 1.28, TEAL_BG, TEAL, 0.7, True)
    _add_textbox(
        slide, 7.15, 4.10, 5.38, 0.28, "Güçlü Yönleri:", font_size=11,
        bold=True, color=TEAL_DARK,
    )
    _add_textbox(
        slide, 7.15, 4.38, 5.38, 0.84,
        "• Doğrusal olmayan karmaşık etkileşimlerde en yüksek ROC-AUC "
        "(0,6725) "
        "ve PR-AUC (0,2246) başarısına ulaşır; çok düşük yanlış alarm (%89,09 "
        "özgüllük).",
        font_size=10, color=DARK_SLATE,
    )
    _add_rect(slide, 7.03, 5.44, 5.62, 1.32, CORAL_BG, CORAL, 0.7, True)
    _add_textbox(
        slide, 7.15, 5.52, 5.38, 0.28, "Zayıf Yönleri:", font_size=11,
        bold=True, color=CORAL_DARK,
    )
    _add_textbox(
        slide, 7.15, 5.80, 5.38, 0.88,
        "• Varsayılan 0,5 eşiğinde çoğunluk sınıfına temkinli davranır; "
        "pozitif hastaların ancak %28,80'ini işaretler. Doğal dikkat haritası "
        "üretmez.",
        font_size=10, color=DARK_SLATE,
    )

    _set_notes(
        slide,
        "Bu bölümde kullandığımız üç algoritmanın matematiksel ayrıntılarına "
        "boğulmadan çalışma mantığını, güçlü ve zayıf yönlerini özetliyoruz. "
        "Soldaki Perceptron, en temel doğrusal modeldir: verinin içinden düz "
        "bir çizgi geçirir. Çok hızlıdır ve referans sınırı çizer; ancak "
        "Scatterplot'ta gördüğümüz gibi iç içe geçmiş klinik veride çizgisel "
        "olmayan etkileşimleri yakalayamaz.\n\n"
        "Sağdaki LightGBM ise birbirinin hatasını düzelten 400 adet karar "
        "ağacından oluşur. XGBoost ile karşılaştırıp daha yüksek CV skoru "
        "verdiği için seçtik ve Optuna ile optimize ettik. Doğrusal olmayan "
        "ilişkilerde genel sıralama gücü en yüksek model oldu ama muhafazakar "
        "yapısı nedeniyle yüksek riskli hastaların yalnızca %28,8'ini alarm "
        "olarak işaretledi.",
    )


def build_slide_12(prs: Presentation, total: int) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _add_header_footer(
        slide,
        12,
        total,
        "Bölüm 5 · Algoritma Mantığı (2 / 2)",
        "Derin Tablo Mimarisi: TabNet (pytorch-tabnet) Nasıl Çalışıyor?",
        PURPLE,
    )

    # Sol: Mimari mantığı kartı
    _add_card(
        slide, 0.50, 1.18, 6.25, 4.10,
        "TabNet'in Temel Mimarisi (Google Cloud AI)", PURPLE, WHITE, 13.5,
    )
    _add_bullets(
        slide,
        0.68,
        1.70,
        5.90,
        3.45,
        [
            (
                "Ardışık Dikkat (Sequential Attention)",
                "Standart sinir ağları her sütunu aynı anda karıştırırken, "
                "TabNet kararını 3 ardışık adımda (n_steps=3) verir; her "
                "adımda sadece ilgili az sayıda sütunu seçer.",
            ),
            (
                "Seyrek Maskeleme (Entmax vs. Sparsemax)",
                "Gereksiz özellikleri tam sıfıra indirgeyen seyrek aktivasyon "
                "kullanır. Doğrulama setinde Entmax (Nd=16, Na=16), "
                "Sparsemax'a üstün gelerek seçilmiştir.",
            ),
            (
                "Prior Scale (gamma = 1,3)",
                "Bir önceki adımda seçilen özelliğin sonraki adımda tekrar "
                "seçilmesini cezalandırıp farklı klinik boyutları tarar.",
            ),
            (
                "Yerleşik Açıklanabilirlik (Explain)",
                "Hem yerel (hasta bazında) hem küresel düzeyde modelin hangi "
                "adımda hangi özelliğe baktığını maske olarak dışa verir.",
            ),
        ],
        font_size=10.5, space_after=8,
    )

    # Sağ üst: Güçlü / Zayıf kartlar
    _add_card(
        slide, 6.95, 1.18, 5.88, 1.95,
        "TabNet — Güçlü Yönleri", TEAL, TEAL_BG, 12.5,
    )
    _add_bullets(
        slide, 7.10, 1.62, 5.58, 1.40,
        [
            (
                "En Yüksek Hasta Yakalama (Recall)",
                "Test setinde <30 gün dönecek hastaların %61,16'sını "
                "yakalayarak "
                "LightGBM'yi ikiye katladı.",
            ),
            (
                "Ağaç Benzeri Şeffaflık + Derin Güç",
                "Ham/sayısal tablo verisinde derin temsiller öğrenirken karar "
                "maskeleriyle klinik yorumlanabilirlik sunar.",
            ),
        ],
        font_size=10, space_after=6, lead_color=TEAL_DARK,
    )

    _add_card(
        slide, 6.95, 3.28, 5.88, 2.00,
        "TabNet — Zayıf Yönleri", CORAL, CORAL_BG, 12.5,
    )
    _add_bullets(
        slide, 7.10, 3.72, 5.58, 1.45,
        [
            (
                "Hesaplama Maliyeti & Ayar Hassasiyeti",
                "Eğitim süresi GBDT'den çok daha uzundur ve öğrenme oranı / "
                "batch size / erken durdurmaya duyarlıdır.",
            ),
            (
                "Yanlış Pozitif Dengesi",
                "Yüksek Recall (%61,16) uğruna daha fazla hastaya uyarı verir "
                "(Özgüllük %61,48).",
            ),
        ],
        font_size=10, space_after=6, lead_color=CORAL_DARK,
    )

    # Alt tam genişlik: TabNet Validation Mimari Karşılaştırma Tablosu
    _add_textbox(
        slide, 0.50, 5.38, 12.3, 0.28,
        "TabNet Mimari İnce Ayar Sonuçları (Eğitim İçi Doğrulama Seti):",
        font_size=11, bold=True, color=NAVY,
    )
    tn_rows = [
        [
            "Nd=16, Na=16 (Entmax) — SEÇİLEN", "16", "16", "entmax", "0,5138",
            "0,6974", "0,6961", "0,2401",
        ],
        [
            "Nd=16, Na=16 (Sparsemax)", "16", "16", "sparsemax", "0,5098",
            "0,6903", "0,6954", "0,2346",
        ],
        [
            "Nd=8, Na=8 (Sparsemax)", "8", "8", "sparsemax", "0,4943",
            "0,6689", "0,6856", "0,2273",
        ],
    ]
    _add_table(
        slide, 0.50, 5.70, 12.33, 1.32,
        [
            "Yapılandırma", "n_d", "n_a", "mask_type", "Macro F1",
            "Weighted F1", "ROC-AUC", "PR-AUC",
        ],
        tn_rows,
        col_widths=[3.60, 0.80, 0.80, 1.35, 1.40, 1.50, 1.44, 1.44],
        font_size=10,
        highlight_row=0,
        highlight_bg=PURPLE_BG,
    )

    _set_notes(
        slide,
        "Üçüncü modelimiz Google Research tarafından tablo verileri için "
        "geliştirilen derin öğrenme mimarisi TabNet. Normal sinir ağları tüm "
        "154 özelliği her nörona sokarken, TabNet karar ağaçlarına benzer "
        "şekilde "
        "her adımda sadece en önemli birkaç sütunu seçen seyrek bir 'dikkat "
        "maskesi' uygular.\n\n"
        "Alttaki tabloda üç farklı mimariyi sadece eğitim seti içi "
        "validasyonda "
        "yarıştırdık: Nd=16, Na=16 boyutlu Entmax maskeleme tüm metriklerde "
        "en "
        "yüksek skoru verdi ve final test modeli olarak seçildi. Güçlü yönü "
        "hastaların %61,16'sını yakalayabilmesi ve step maskeleriyle kararını "
        "açıklamasıdır; zayıf yönü ise eğitim süresinin uzunluğu ve yüksek "
        "hassasiyet karşılığında daha fazla yanlış alarm üretmesidir.",
    )


def build_slide_13(prs: Presentation, metrics: dict, total: int) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _add_header_footer(
        slide,
        13,
        total,
        "Bölüm 6 · Kritik Deney: Veri İşlemenin Kanıtı",
        "Veriyi İşlemeden Önce vs. İşledikten Sonra Model Performansı",
        CORAL,
    )

    _add_picture_fit(
        slide,
        PRES_FIG_DIR / "p05_raw_vs_processed_impact.png",
        0.50,
        1.14,
        12.33,
        4.10,
    )

    raw_p = metrics["raw_vs_processed"]["raw"]["Perceptron (Ham / Minimal)"]
    proc_p = metrics["raw_vs_processed"]["processed"][
        "Perceptron (İşlenmiş + Tuned eta0 + Balanced)"
    ]
    raw_l = metrics["raw_vs_processed"]["raw"]["LightGBM (Ham / Minimal)"]
    proc_l = metrics["raw_vs_processed"]["processed"][
        "LightGBM (İşlenmiş + Optuna + 5-Fold CV)"
    ]

    comp_rows = [
        [
            "Perceptron (Ham / Minimal)",
            _fmt_num(raw_p["Macro_F1"], 4),
            _fmt_num(raw_p["ROC_AUC"], 4),
            _fmt_num(raw_p["PR_AUC"], 4),
            f"%{_fmt_num(raw_p['Recall_Pos'] * 100, 2)}",
            "Rastgele tahmin düzeyinde (~%0,6 yakalama)",
        ],
        [
            "Perceptron (İşlenmiş + Balanced)",
            _fmt_num(proc_p["Macro_F1"], 4),
            _fmt_num(proc_p["ROC_AUC"], 4),
            _fmt_num(proc_p["PR_AUC"], 4),
            f"%{_fmt_num(proc_p['Recall_Pos'] * 100, 2)}",
            "+0,117 ROC-AUC | Pozitif yakalama 91 kat arttı!",
        ],
        [
            "LightGBM (Ham / Minimal)",
            _fmt_num(raw_l["Macro_F1"], 4),
            _fmt_num(raw_l["ROC_AUC"], 4),
            _fmt_num(raw_l["PR_AUC"], 4),
            f"%{_fmt_num(raw_l['Recall_Pos'] * 100, 2)}",
            "%99,9 Negatif basar -> Klinik olarak işlevsiz (%1,5 Recall)",
        ],
        [
            "LightGBM (İşlenmiş + Optuna)",
            _fmt_num(proc_l["Macro_F1"], 4),
            _fmt_num(proc_l["ROC_AUC"], 4),
            _fmt_num(proc_l["PR_AUC"], 4),
            f"%{_fmt_num(proc_l['Recall_Pos'] * 100, 2)}",
            "+9,8 puan Macro F1 | Yakalama 19 katına çıktı (%28,8)",
        ],
    ]
    _add_table(
        slide,
        0.50,
        5.32,
        12.33,
        1.70,
        [
            "Model & Veri Durumu", "Macro F1", "ROC-AUC", "PR-AUC",
            "Pozitif Recall", "Klinik / Teknik Etki",
        ],
        comp_rows,
        col_widths=[2.75, 1.05, 1.05, 1.05, 1.35, 5.08],
        font_size=9.8,
        highlight_row=3,
    )

    _set_notes(
        slide,
        "Hocam, derste özellikle sorduğunuz 'Algoritmayı veriyi işlemeden "
        "önce ve işledikten sonra çalıştırdığınızda nasıl değişti?' sorusunun "
        "aynı 20.354 test hastası üzerindeki somut deney sonucu burada.\n\n"
        "Önce Perceptron'a bakın: Ölçeklenmemiş, uç değerleri kırpılmamış ham "
        "veride Perceptron ROC-AUC 0,5029 ile neredeyse yazı-tura atıyor ve "
        "dönen hastaların sadece %0,62'sini yakalıyordu. Tam boru hattımızdan "
        "geçtikten sonra ROC-AUC 0,6200'a, pozitif Recall %56,23'e — yani 91 "
        "katına çıktı!\n\n"
        "LightGBM'de ise çok öğretici bir dürüst bulgu var: Ham veride "
        "varsayılan LightGBM 0,6893 ROC-AUC ve 0,2478 PR-AUC gösterse de "
        "(çünkü henüz %6 MCAR enjeksiyonu uygulanmamış tam ham sütunları "
        "görüyor), sınıf ağırlığı olmadığı için karar sınırında neredeyse "
        "herkese '0' deyip sadece %1,54 pozitif hasta yakalıyor — yani "
        "hastanede tamamen işlevsiz kalıyor! Ön işleme, MICE ve Optuna "
        "dengeli ağırlıklandırma ile Macro F1 0,4857'den 0,5834'e (+9,8 "
        "puan), "
        "pozitif yakalama oranı ise %1,54'ten %28,80'e (19 katına) çıktı.",
    )


def build_slide_14(prs: Presentation, metrics: dict, total: int) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _add_header_footer(
        slide,
        14,
        total,
        "Bölüm 6 · Zorunlu 4 Metrik & Model Karşılaştırması",
        "Nihai Test Seti (X_test = 20.354) Performans Karşılaştırması",
        TEAL,
    )

    proc = metrics["raw_vs_processed"]["processed"]
    p_m = proc["Perceptron (İşlenmiş + Tuned eta0 + Balanced)"]
    g_m = proc["LightGBM (İşlenmiş + Optuna + 5-Fold CV)"]
    t_m = proc["TabNet (İşlenmiş + Nd16/Na16 Entmax)"]

    rows = [
        [
            "Perceptron (Baseline)",
            _fmt_num(p_m["Macro_F1"], 4),
            _fmt_num(p_m["Weighted_F1"], 4),
            _fmt_num(p_m["ROC_AUC"], 4),
            _fmt_num(p_m["PR_AUC"], 4),
            f"%{_fmt_num(p_m['Recall_Pos'] * 100, 2)}",
            f"%{_fmt_num(p_m['Specificity_Neg'] * 100, 2)}",
        ],
        [
            "LightGBM (Optuna GBDT)",
            _fmt_num(g_m["Macro_F1"], 4),
            _fmt_num(g_m["Weighted_F1"], 4),
            _fmt_num(g_m["ROC_AUC"], 4),
            _fmt_num(g_m["PR_AUC"], 4),
            f"%{_fmt_num(g_m['Recall_Pos'] * 100, 2)}",
            f"%{_fmt_num(g_m['Specificity_Neg'] * 100, 2)}",
        ],
        [
            "TabNet (Nd=16, Na=16 Entmax)",
            _fmt_num(t_m["Macro_F1"], 4),
            _fmt_num(t_m["Weighted_F1"], 4),
            _fmt_num(t_m["ROC_AUC"], 4),
            _fmt_num(t_m["PR_AUC"], 4),
            f"%{_fmt_num(t_m['Recall_Pos'] * 100, 2)}",
            f"%{_fmt_num(t_m['Specificity_Neg'] * 100, 2)}",
        ],
    ]
    _add_table(
        slide,
        0.50,
        1.24,
        12.33,
        2.55,
        [
            "Model Mimarisi",
            "Macro F1",
            "Weighted F1",
            "ROC-AUC",
            "PR-AUC",
            "Duyarlılık (Recall)",
            "Özgüllük (Spec.)",
        ],
        rows,
        col_widths=[3.13, 1.45, 1.55, 1.45, 1.45, 1.70, 1.60],
        font_size=11.5,
        highlight_row=1,
    )

    cards = [
        (
            "Ayırt Edicilik Lideri: LightGBM",
            "En yüksek Macro F1 (0,5834), Weighted F1 (0,8292), ROC-AUC "
            "(0,6725) ve PR-AUC (0,2246) skorlarını elde etti. Yanlış alarmı "
            "en düşük modeldir (%89,09 Özgüllük).",
            TEAL, TEAL_BG,
        ),
        (
            "Klinik Yakalama Lideri: TabNet",
            "30 gün içinde yeniden yatacak kritik hastaların %61,16'sını "
            "yakalayarak en yüksek duyarlılığı sundu; ROC-AUC'de (0,6557) "
            "doğrusal referansı rahatça geçti.",
            PURPLE, PURPLE_BG,
        ),
        (
            "Accuracy Yasağına Tam Uyum",
            "Tüm karşılaştırma tablolarımızda Accuracy yerine şartname "
            "gereği dengesiz sınıfa duyarlı 4 zorunlu metrik ve Recall/Spec. "
            "raporlanmıştır (assert ile korumalı).",
            BLUE, BLUE_BG,
        ),
    ]
    for idx, (ct, cb, acc, bg) in enumerate(cards):
        cx = 0.50 + idx * 4.18
        _add_card(slide, cx, 4.08, 3.96, 2.84, ct, acc, bg, 12.5)
        _add_textbox(
            slide, cx + 0.14, 4.58, 3.68, 2.15, cb, font_size=11,
            color=DARK_SLATE,
        )

    _set_notes(
        slide,
        "Şimdi hiç dokunulmamış 20.354 hastalık test seti üzerinde üç farklı "
        "mimarinin başa baş yarışını görüyoruz. Şartnamemiz gereği Accuracy "
        "yok; sadece Macro F1, Weighted F1, ROC-AUC, PR-AUC ile klinik "
        "açıdan kritik olan Duyarlılık ve Özgüllük var.\n\n"
        "Burada iki net lider çıkıyor: İstatistiksel sıralama, "
        "Precision-Recall "
        "dengesi ve Macro F1'de Optuna ile ayarlanmış LightGBM 0,5834 Macro "
        "F1 "
        "ve 0,6725 ROC-AUC ile birinci sırada. Ancak hastayı kaçırmamanın "
        "hayat "
        "kurtardığı klinik taramada TabNet, yeniden yatacak hastaların "
        "%61,16'sını "
        "yakalayarak açık ara en duyarlı model oluyor.",
    )


def build_slide_15(prs: Presentation, total: int) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _add_header_footer(
        slide,
        15,
        total,
        "Bölüm 6 · Zorunlu Grafik 5",
        "Çoklu Model Performansı: Birleşik ROC-AUC ve Precision-Recall "
        "Eğrileri",
        BLUE,
    )

    _add_picture_fit(
        slide,
        FIG_DIR / "05_combined_roc_and_pr_curves.png",
        0.50,
        1.14,
        12.33,
        4.60,
    )

    _add_card(
        slide, 0.50, 5.84, 5.98, 1.14,
        "(A) ROC-AUC Eğrisi Yorumu", BLUE, WHITE, 11.5,
    )
    _add_textbox(
        slide, 0.64, 6.22, 5.70, 0.68,
        "Doğrusal olmayan iki model (LightGBM 0,6725 ve TabNet 0,6557), tüm "
        "eşik değerlerinde Perceptron'un (0,6200) üzerinde kalarak klinik "
        "sıralama gücünü kanıtlar.",
        font_size=10.2, color=SLATE,
    )

    _add_card(
        slide, 6.85, 5.84, 5.98, 1.14,
        "(B) PR-AUC Eğrisi — Neden Önemli?", TEAL, WHITE, 11.5,
    )
    _add_textbox(
        slide, 6.99, 6.22, 5.70, 0.68,
        "%11,16 prevalans çizgisine karşı LightGBM 0,2246 (tabanın ~2 katı) "
        "ve TabNet 0,2008 PR-AUC üreterek azınlık sınıfındaki yüksek "
        "güvenilirliğini gösterir.",
        font_size=10.2, color=SLATE,
    )

    _set_notes(
        slide,
        "Zorunlu Grafik 5'te üç modelin ROC ve Precision-Recall eğrilerini "
        "tek "
        "figürde görüyoruz. Dengesiz veri setlerinde ROC eğrisi tek başına "
        "iyimser kalabileceği için sağdaki PR-AUC eğrisi belirleyicidir. "
        "Kesikli "
        "taban çizgisi %11,16 pozitif oranını gösterir; LightGBM 0,2246 ve "
        "TabNet 0,2008 ile bu rastgele tabanın yaklaşık iki katına çıkarak "
        "yüksek riskli alt grupları ayrıştırabildiklerini kanıtlar.",
    )


def build_slide_16(prs: Presentation, total: int) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _add_header_footer(
        slide,
        16,
        total,
        "Bölüm 6 · Zorunlu Grafik 6",
        "Hata Profili: 3 Modelin Normalize Edilmiş Karmaşıklık Matrisleri",
        CORAL,
    )

    _add_picture_fit(
        slide,
        FIG_DIR / "06_normalized_confusion_matrix_grid.png",
        0.50,
        1.14,
        12.33,
        4.38,
    )

    cards = [
        (
            "Perceptron (%56,23 Yakalama)",
            "Dengeli sınıf ağırlığı sayesinde pozitiflerin yarısından "
            "fazlasını "
            "yakalar; ancak doğrusal sınırı %39,68 yanlış alarm üretir.",
            BLUE,
        ),
        (
            "LightGBM (%89,09 Özgüllük)",
            "Sağlıklı hastaları %89,09 doğrulukla eler; yanlış alarm maliyeti "
            "düşüktür ama dönen hastaların %71,20'sini kaçırır (Yüksek FN).",
            TEAL,
        ),
        (
            "TabNet (%61,16 Yakalama)",
            "Sınıf 1 hücresinde en parlak köşegen: 30 gün içinde dönecek her "
            "100 hastadan 61'ini önceden yakalar — tarama için ideal.",
            PURPLE,
        ),
    ]
    for idx, (ct, cb, col) in enumerate(cards):
        cx = 0.50 + idx * 4.18
        _add_card(slide, cx, 5.66, 3.96, 1.32, ct, col, WHITE, 11.5)
        _add_textbox(
            slide, cx + 0.12, 6.08, 3.72, 0.82, cb, font_size=10, color=SLATE,
        )

    _set_notes(
        slide,
        "Zorunlu Grafik 6 bize modellerin gerçek klinik davranış farkını "
        "tek bakışta gösteriyor. Satır bazlı normalize edildiği için alt "
        "sağ kutular 'gerçekte 30 gün içinde dönecek hastaların yüzde kaçını "
        "yakaladık' sorusunu yanıtlar.\n\n"
        "LightGBM sağlıklı grubu %89,09 ile çok temiz ayırıyor ama dönen "
        "hastaların sadece %28,80'ini yakalıyor. TabNet ise %61,16 ile en "
        "yüksek hasta yakalama oranına ulaşıyor. Bir hastanede taburcu öncesi "
        "riskli hastayı eve gönderip kaybetmek yanlış alarmdan çok daha "
        "maliyetli olduğu için bu fark klinik açıdan altın değerindedir.",
    )


def build_slide_17(prs: Presentation, total: int) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _add_header_footer(
        slide,
        17,
        total,
        "Bölüm 7 · Zorunlu Grafik 4 & Klinik Açıklanabilirlik",
        "TabNet Seyrek Dikkat Maskeleri vs. LightGBM Özellik Önemleri",
        PURPLE,
    )

    _add_picture_fit(
        slide,
        FIG_DIR / "04_tabnet_masks_vs_gbdt_importance.png",
        0.50,
        1.14,
        12.33,
        4.60,
    )

    _add_card(
        slide, 0.50, 5.84, 5.98, 1.14,
        "İki Farklı Mimarinin Ortak Klinik Uzlaşısı", TEAL, TEAL_BG, 11.5,
    )
    _add_textbox(
        slide, 0.64, 6.22, 5.70, 0.68,
        "Hem TabNet dikkat ağırlıkları hem GBDT bölünmeleri, klinik olarak en "
        "belirleyici faktörlerde uzlaştı: number_inpatient, "
        "discharge_disposition_id, "
        "tanı kodları (diag_1/2/3) ve num_lab_procedures.",
        font_size=10, color=TEAL_DARK,
    )

    _add_card(
        slide, 6.85, 5.84, 5.98, 1.14,
        "Adım Bazlı Odak Farkı (Step 1–3)", PURPLE, WHITE, 11.5,
    )
    _add_textbox(
        slide, 6.99, 6.22, 5.70, 0.68,
        "TabNet Step 1 ve Step 3'te ağırlıklı olarak hastanın yatış geçmişine "
        "(0,119 & 0,110) ve taburculuk şekline (0,042) kilitlenirken; Step "
        "2'de "
        "laboratuvar yükü ve tanıları devreye alıyor.",
        font_size=10, color=SLATE,
    )

    _set_notes(
        slide,
        "Zorunlu Grafik 4, TabNet'in ardışık 3 karar adımındaki dikkat "
        "maskeleriyle LightGBM'in küresel özellik önemlerini yan yana "
        "getiriyor. "
        "Bir derin öğrenme modelinin kara kutu olmaktan çıkıp tıbbi açıdan "
        "mantıklı değişkenlere bakması jüri açısından çok kıymetlidir.\n\n"
        "Bakın sol grafikte TabNet birinci ve üçüncü adımda açık ara "
        "number_inpatient (önceki yatış sayısı) ve discharge_disposition_id "
        "(taburculuk şekli) sütunlarına odaklanmış; sağda ise LightGBM de "
        "tanı kodları (diag_1/2/3), laboratuvar test sayısı ve taburculuk "
        "kodunu en tepeye yerleştirmiş — yani EDA'da bulduğumuz klinik risk "
        "faktörünü iki bağımsız model de doğrulamış.",
    )


def build_slide_18(prs: Presentation, total: int) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _add_header_footer(
        slide,
        18,
        total,
        "Bölüm 7 · Derin Öğrenme Optimizasyonu (Ek Grafik)",
        "TabNet Eğitim & Doğrulama Kayıp Eğrileri ve Erken Durdurma",
        BLUE,
    )

    _add_picture_fit(
        slide,
        FIG_DIR / "07_tabnet_training_loss_curves.png",
        0.50,
        1.14,
        12.33,
        4.60,
    )

    _add_card(
        slide, 0.50, 5.84, 5.98, 1.14,
        "Overfitting Önlemi: Early Stopping (patience = 5)", BLUE, WHITE, 11.5,
    )
    _add_textbox(
        slide, 0.64, 6.22, 5.70, 0.68,
        "Eğitim kaybı (mavi) 15. epoch'a kadar düşmeyi sürdürürken doğrulama "
        "kaybı (turuncu) 10. epoch civarında (0,6368) tabana inip hafif "
        "yükselmeye başlar; bu noktada en iyi ağırlıklar korunur.",
        font_size=10, color=SLATE,
    )

    _add_card(
        slide, 6.85, 5.84, 5.98, 1.14,
        "Validation AUC Zirvesi", TEAL, WHITE, 11.5,
    )
    _add_textbox(
        slide, 6.99, 6.22, 5.70, 0.68,
        "Doğrulama ROC-AUC skoru 1. epoch'ta 0,5942'den 10. epoch'ta "
        "0,6743 zirvesine tırmanır; erken durdurma sayesinde ezberleme "
        "yapmayan en genelleyici kontrol noktası test edilir.",
        font_size=10, color=SLATE,
    )

    _set_notes(
        slide,
        "TabNet eğitiminde aşırı öğrenmeyi (overfitting) önlemek için eğitim "
        "ve doğrulama kayıp eğrilerini izledik. Solda gördüğünüz gibi 10. "
        "epoch civarında doğrulama kaybı minimuma (0,6368) ulaşıp Validation "
        "AUC 0,6743 ile zirve yaparken, eğitim kaybı düşmeye devam ediyor. "
        "Erken durdurma mekanizması tam bu ayrışma başlangıcında en iyi model "
        "ağırlıklarını geri yükleyerek genelleme performansımızı korudu.",
    )


def build_slide_19(prs: Presentation, total: int) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _add_header_footer(
        slide,
        19,
        total,
        "Bölüm 8 · Klinik & İş Çıkarımları",
        "Hastane Yönetimine Öneriler ve Mühendislik Trade-Off'ları",
        TEAL,
    )

    # Üstte iki aşamalı hibrit klinik öneri kartı
    _add_card(
        slide, 0.50, 1.18, 12.33, 2.38,
        "Hastaneler İçin İki Aşamalı (Hibrit) Taburcu Karar Destek Önerisi",
        TEAL, WHITE, 13.5,
    )
    _add_rect(slide, 0.72, 1.72, 5.65, 1.64, PURPLE_BG, PURPLE, 1.0, True)
    _add_textbox(
        slide, 0.88, 1.80, 5.35, 0.34,
        "1. Aşama — TabNet ile Yüksek Hassasiyetli Tarama",
        font_size=12, bold=True, color=PURPLE,
    )
    _add_textbox(
        slide, 0.88, 2.18, 5.35, 1.06,
        "Taburcu edilmek üzere olan her hastaya uygulanır. %61,16 Recall "
        "sayesinde 30 gün içinde dönme riski taşıyan hastaların büyük kısmı "
        "kaçırtılmaz; taburcu öncesi ek ilaç/A1C kontrolü için bayrak açılır.",
        font_size=10.2, color=DARK_SLATE,
    )

    _add_rect(slide, 6.96, 1.72, 5.65, 1.64, TEAL_BG, TEAL, 1.0, True)
    _add_textbox(
        slide, 7.12, 1.80, 5.35, 0.34,
        "2. Aşama — LightGBM ile Risk Sıralaması & Kaynak Planı",
        font_size=12, bold=True, color=TEAL_DARK,
    )
    _add_textbox(
        slide, 7.12, 2.18, 5.35, 1.06,
        "En yüksek ROC-AUC (0,6725) ve Özgüllük (%89,09) gücüyle gerçekten en "
        "kritik üst dilimi sıralar; sınırlı evde-bakım hemşiresi ve telefon "
        "takibi kaynakları doğrudan bu yüksek riskli hastalara yönlendirilir.",
        font_size=10.2, color=DARK_SLATE,
    )

    # Alt: 3 Trade-off kartı
    tradeoffs = [
        (
            "Veri Ön İşleme Dersi",
            "Ham veriyi doğrudan GBDT'ye vermek yanıltıcı şekilde yüksek AUC "
            "verse de pozitif hastaları %1,54 ile tamamen gözden kaçırır. "
            "MICE + Kırpma + Dengeli ağırlık modeli klinik olarak işler "
            "kılar.",
            BLUE,
        ),
        (
            "SMOTE vs. CTGAN Dengesi",
            "SMOTE 2,2 sn hız ve 0,0104 korelasyon sadakatiyle istatistiksel "
            "tutarlılık sağlar; CTGAN (291 sn) ise gerçek hastayı "
            "kopyalamadan sentetik çeşitlilik ve gizlilik avantajı sunar.",
            PURPLE,
        ),
        (
            "İzlenecek Klinik Sinyaller",
            "Her iki model de önceki yatış sayısı (number_inpatient >= 2) ve "
            "taburculuk kodlarını (bakımevi/rehabilitasyon sevki) ana alarm "
            "tetikleyicisi olarak işaretlemiştir.",
            CORAL,
        ),
    ]
    for idx, (tt, tb, col) in enumerate(tradeoffs):
        cx = 0.50 + idx * 4.18
        _add_card(slide, cx, 3.82, 3.96, 3.10, tt, col, WHITE, 12)
        _add_textbox(
            slide, cx + 0.14, 4.32, 3.68, 2.42, tb,
            font_size=10.5, color=SLATE,
        )

    _set_notes(
        slide,
        "Sonuçlarımızı bir hastane yöneticisinin önüne koyduğumuzda tek bir "
        "model seçmek yerine iki aşamalı bir sistem öneriyoruz: İlk kapıda "
        "TabNet'i düşük eşikli erken uyarı ağı olarak kullanıp %61,16 "
        "duyarlılıkla riskli hastaları yakalayalım. Ardından sınırlı hemşire "
        "ziyareti veya telefon takibi bütçesini dağıtırken %89,09 özgüllüğe "
        "ve en yüksek ROC-AUC'ye sahip LightGBM sıralamasına güvenelim.\n\n"
        "Sentetik veri ve ön işleme tarafındaki ödünleşimlerimiz (trade-offs) "
        "de açık: Hız ve dağılım sadakati gerekirse SMOTE, hasta mahremiyeti "
        "gerekirse CTGAN tercih edilmeli; ön işleme olmadan ise hiçbir model "
        "dengesiz klinik veride pratik fayda üretemiyor.",
    )


def build_slide_20(prs: Presentation, total: int) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _set_slide_bg(slide, NAVY)
    _add_rect(slide, 0.0, 0.0, 13.333, 0.10, TEAL)

    _add_textbox(
        slide, 0.70, 0.42, 11.9, 0.32,
        "BÖLÜM 8 · KAPANIŞ VE TESLİM ÖZETİ",
        font_size=11, bold=True, color=TEAL_BG,
    )
    _add_textbox(
        slide, 0.70, 0.78, 11.9, 0.62,
        "Proje Özeti, Ekip Katkıları ve Canlı Kod Savunması",
        font_size=26, bold=True, color=WHITE,
    )

    # Sol: 100 Puanlık Rubrik kontrol özeti
    _add_rect(slide, 0.70, 1.62, 6.20, 4.55, DARK_SLATE, TEAL, 1.0, True)
    _add_textbox(
        slide, 0.90, 1.76, 5.80, 0.36,
        "Şartname & Teslim Kontrol Listesi (100 Puan Kapsamı)",
        font_size=13.5, bold=True, color=TEAL_BG,
    )
    check_items = [
        (
            "Veri Kalitesi & MVI (20p)",
            "Aykırı kırpma, gizli kod keşfi, MICE (%15,7 iy.), sıfır leakage",
        ),
        (
            "Sentetik Veri & Kalite (10p)",
            "SMOTE vs. CTGAN, KS, Wasserstein, |ΔCorr|, TSTR vs. TRTR",
        ),
        (
            "Model Mühendisliği (20p)",
            "Perceptron + LightGBM/XGBoost (Optuna) + TabNet (Entmax)",
        ),
        (
            "Zorunlu Grafikler & Metrik (10p)",
            "6 zorunlu + 1 kayıp + 5 EDA/deney grafiği | Accuracy YASAK",
        ),
        (
            "Sunum, Kod Savunma & Repo (40p)",
            "Modüler src/, 5 temiz notebook, PEP-8 / flake8 = 0 hata",
        ),
    ]
    _add_bullets(
        slide, 0.90, 2.26, 5.80, 3.70, check_items,
        font_size=11, space_after=10,
        text_color=RGBColor(0xCB, 0xD5, 0xE1), lead_color=WHITE,
    )

    # Sağ: Ekip sorumlulukları
    team = [
        (
            "Ümit — Veri Mimarı & Tek Sözlü Sunucu",
            "Faz 1–3 veri kalitesi, sızıntısız MICE boru hattı, SMOTE & CTGAN "
            "kalite testleri ve proje sözlü sunumu.",
            TEAL,
        ),
        (
            "Ertuğrul — Klasik & Ağaç Modelleri Uzmanı",
            "Faz 4 Perceptron tuning, LightGBM vs. XGBoost CV, Optuna "
            "optimizasyonu ve canlı kod savunması 1.",
            BLUE,
        ),
        (
            "Yunus Emre — TabNet & Analitik Uzmanı",
            "Faz 5 pytorch-tabnet mimari ayarı, explain() dikkat maskeleri, "
            "6 zorunlu grafik ve canlı kod savunması 2.",
            PURPLE,
        ),
    ]
    for idx, (m_title, m_desc, col) in enumerate(team):
        ty = 1.62 + idx * 1.56
        _add_rect(slide, 7.15, ty, 5.48, 1.40, DARK_SLATE, col, 1.1, True)
        _add_textbox(
            slide, 7.33, ty + 0.14, 5.12, 0.34, m_title, font_size=12.5,
            bold=True, color=WHITE,
        )
        _add_textbox(
            slide, 7.33, ty + 0.52, 5.12, 0.78, m_desc, font_size=10.2,
            color=RGBColor(0xCB, 0xD5, 0xE1),
        )

    _add_rect(slide, 0.70, 6.38, 11.93, 0.62, TEAL, None, 0, True)
    _add_textbox(
        slide, 0.90, 6.48, 11.53, 0.42,
        "Dinlediğiniz için teşekkür ederiz! Sorularınızı ve canlı kod "
        "savunmasını alabiliriz.  |  github.com/umitduran03/datascience",
        font_size=13, bold=True, color=WHITE, align=PP_ALIGN.CENTER,
    )

    _set_notes(
        slide,
        "Özetle hocam; veri kalitesinden sızıntısız MICE ön işlemeye, SMOTE "
        "ve "
        "CTGAN sentetik doğrulamasından Perceptron, Optuna-LightGBM ve TabNet "
        "karşılaştırmasına kadar tüm şartname beklentilerini PEP-8 "
        "temizliğiyle "
        "GitHub depomuzda tamamladık.\n\n"
        "Sözlü sunum kısmımız burada tamamlanıyor; sorularınız varsa önce "
        "cevaplayalım, ardından Ertuğrul ve Yunus Emre kod savunması için "
        "hazırlar. Dinlediğiniz için teşekkürler.",
    )


def main() -> None:
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    prs = Presentation()
    prs.slide_width = SLIDE_W
    prs.slide_height = SLIDE_H

    total = 20
    build_slide_01(prs)
    build_slide_02(prs, total)
    build_slide_03(prs, metrics, total)
    build_slide_04(prs, total)
    build_slide_05(prs, total)
    build_slide_06(prs, total)
    build_slide_07(prs, total)
    build_slide_08(prs, metrics, total)
    build_slide_09(prs, total)
    build_slide_10(prs, total)
    build_slide_11(prs, total)
    build_slide_12(prs, total)
    build_slide_13(prs, metrics, total)
    build_slide_14(prs, metrics, total)
    build_slide_15(prs, total)
    build_slide_16(prs, total)
    build_slide_17(prs, total)
    build_slide_18(prs, total)
    build_slide_19(prs, total)
    build_slide_20(prs, total)

    OUT_PPTX.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(OUT_PPTX))
    print(f"Sunum başarıyla oluşturuldu ({len(prs.slides)} slayt): {OUT_PPTX}")


if __name__ == "__main__":
    main()
