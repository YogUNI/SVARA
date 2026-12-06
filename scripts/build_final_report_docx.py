"""Build the final academic Word report (.docx) for SVARA from verified markdown sources.

Strictly enforces black-and-white academic styling (Times New Roman 12 pt body,
1.5 line spacing, A4 margins, clean black-bordered tables, embedded figures from
``reports/figures/``, and zero leaked raw Markdown or LaTeX syntax).
"""

from __future__ import annotations

import pathlib
import re
from typing import List, Tuple

import docx
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Inches, Pt, RGBColor

ROOT = pathlib.Path(__file__).resolve().parents[1]
PART1_PATH = ROOT / "docs" / "report" / "LAPORAN_SVARA_BAGIAN_1_BAB_1_SD_4.md"
PART2_PATH = ROOT / "docs" / "report" / "LAPORAN_SVARA_BAGIAN_2_BAB_5_SD_8_DAN_LAMPIRAN.md"
OUT_DOCX = ROOT / "docs" / "report" / "LAPORAN_AKHIR_SVARA_DEEP_LEARNING.docx"
FIG_DIR = ROOT / "reports" / "figures"

BLACK = RGBColor(0, 0, 0)

# Figures mapped to exact section headings after which they are inserted cleanly
SECTION_FIGURES: dict[str, list[tuple[str, str]]] = {
    "### 3.1.1 Dataset Acuan Fluent Speech Commands (FSC)": [
        (
            "eda_split_overlap_comparison.png",
            "Gambar 3.1 Bukti Empiris Phrase Leakage pada Split Asli FSC (Split A)",
        ),
        (
            "eda_duration_histogram.png",
            "Gambar 3.2 Histogram Durasi Audio Fluent Speech Commands (30.043 Klip)",
        ),
        (
            "eda_audio_spectrogram_examples.png",
            "Gambar 3.3 Contoh Waveform dan Spektrogram Frekuensi (STFT) Dataset FSC",
        ),
    ],
    "### 3.2.1 Ruang Slot Semantik dan Distribusi Domain": [
        (
            "eda_slots_distribution.png",
            "Gambar 3.4 Distribusi Kelas per Slot (Action, Object, Location) pada Dataset FSC",
        ),
        (
            "eda_intents_distribution.png",
            "Gambar 3.5 Distribusi 31 Kombinasi Intent (Action | Object | Location)",
        ),
        (
            "eda_demographic_distribution.png",
            "Gambar 3.6 Distribusi Demografi Penutur pada Dataset Fluent Speech Commands",
        ),
    ],
}

# Insert training convergence curve right after Tabel 6.1 paragraph explanation
POST_TEXT_FIGURES: list[tuple[str, str, str]] = [
    (
        "Titik optimal (*best checkpoint*) dicapai pada **Epoch ke-7**",
        "training_convergence_curves.png",
        "Gambar 6.1 Kurva Konvergensi Pelatihan Model Utama production_bilingual_w2v2 (10 Epochs)",
    )
]


def latex_to_unicode(expr: str) -> str:
    """Convert common inline/block LaTeX math expressions into clean Unicode text."""
    s = expr.strip()
    # Order longest / specific expressions before general commands
    replacements = [
        (r"\text{Confidence}_{\text{overall}}", "Confidence_overall"),
        (r"\mathcal{L}_{\text{total}}", "L_total"),
        (r"\mathcal{L}_{\text{CE}}", "L_CE"),
        (r"\hat{y}_{\text{act}}", "ŷ_act"),
        (r"\hat{y}_{\text{obj}}", "ŷ_obj"),
        (r"\hat{y}_{\text{loc}}", "ŷ_loc"),
        (r"y_{\text{act}}", "y_act"),
        (r"y_{\text{obj}}", "y_obj"),
        (r"y_{\text{loc}}", "y_loc"),
        (r"\hat{W}", "Ŵ"),
        (r"\hat{Y}", "Ŷ"),
        (r"h_{\text{pool}}", "h_pool"),
        (r"RT_{60}", "RT₆₀"),
        (r"10^{-4}", "10⁻⁴"),
        (r"10^{-20/20}", "10^(-20/20)"),
        (r"10^{30/20}", "10^(30/20)"),
        (r"\sqrt{d_k}", "√d_k"),
        (r"QK^T", "Q·Kᵀ"),
        (r"^{1/3}", "^(1/3)"),
        (r"\mathbb{R}^{B \times T' \times 768}", "R^(B × T' × 768)"),
        (r"\sum_{t=1}^{T'}", "Σ_(t=1..T')"),
        (r"\arg\max_W", "argmax_W"),
        (r"\arg\max_Y", "argmax_Y"),
        (r"\arg\max", "argmax"),
        (r"\left(", "("),
        (r"\right)", ")"),
        (r"\left[", "["),
        (r"\right]", "]"),
        (r"\;", " "),
    ]
    for old, new in replacements:
        s = s.replace(old, new)

    # Expand \text{...} and \mathrm{...} before \frac so nested braces disappear
    s = re.sub(r"\\text\{([^{}]*)\}", r"\1", s)
    s = re.sub(r"\\mathrm\{([^{}]*)\}", r"\1", s)

    # Iteratively resolve \frac{num}{den}
    for _ in range(3):
        s_new = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"(\1) / (\2)", s)
        if s_new == s:
            break
        s = s_new

    # Command replacements with word boundaries so \le never breaks \left
    cmd_map = {
        "rightarrow": "→",
        "le": "≤",
        "ge": "≥",
        "times": "×",
        "cdot": "·",
        "mid": "|",
        "tau": "τ",
        "epsilon": "ε",
        "varepsilon": "ε",
        "dots": "...",
        "min": "min",
        "max": "max",
        "text": "",
    }
    for cmd, repl in cmd_map.items():
        s = re.sub(rf"\\{cmd}(?![a-zA-Z])", repl, s)

    s = re.sub(r"\\sqrt\{([^{}]+)\}", r"√(\1)", s)
    s = s.replace("{", "").replace("}", "")
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _emit_code_and_plain(
    paragraph: docx.text.paragraph.Paragraph,
    text: str,
    base_size: int,
    bold: bool,
    italic: bool,
) -> None:
    pos = 0
    for m in re.finditer(r"`([^`\n]+?)`", text):
        if m.start() > pos:
            _append_run(paragraph, text[pos : m.start()], base_size, bold, italic, False)
        _append_run(paragraph, m.group(1), max(base_size - 1, 10), bold, italic, True)
        pos = m.end()
    if pos < len(text):
        _append_run(paragraph, text[pos:], base_size, bold, italic, False)


def _emit_italics_and_code(
    paragraph: docx.text.paragraph.Paragraph,
    text: str,
    base_size: int,
    bold: bool,
    force_italic: bool,
) -> None:
    pos = 0
    for m in re.finditer(r"\*([^*\n]+?)\*", text):
        if m.start() > pos:
            _emit_code_and_plain(paragraph, text[pos : m.start()], base_size, bold, force_italic)
        _emit_code_and_plain(paragraph, m.group(1), base_size, bold, True)
        pos = m.end()
    if pos < len(text):
        _emit_code_and_plain(paragraph, text[pos:], base_size, bold, force_italic)


def add_inline_formatted_runs(
    paragraph: docx.text.paragraph.Paragraph,
    text: str,
    base_size: int = 12,
    force_bold: bool = False,
    force_italic: bool = False,
) -> None:
    """Parse **bold**, *italic*, `code`, and $math$ cleanly into pure-black Word runs."""
    def _math_sub(match: re.Match[str]) -> str:
        return latex_to_unicode(match.group(1))

    cleaned = re.sub(r"\$([^$\n]+?)\$", _math_sub, text)
    cleaned = cleaned.replace("$\\rightarrow$", "→")

    pos = 0
    for m in re.finditer(r"\*\*(.+?)\*\*(?!\*)", cleaned):
        if m.start() > pos:
            _emit_italics_and_code(paragraph, cleaned[pos : m.start()], base_size, force_bold, force_italic)
        _emit_italics_and_code(paragraph, m.group(1), base_size, True, force_italic)
        pos = m.end()
    if pos < len(cleaned):
        _emit_italics_and_code(paragraph, cleaned[pos:], base_size, force_bold, force_italic)


def _append_run(
    paragraph: docx.text.paragraph.Paragraph,
    text: str,
    size_pt: int,
    bold: bool,
    italic: bool,
    is_code: bool,
) -> None:
    if not text:
        return
    run = paragraph.add_run(text)
    run.font.name = "Courier New" if is_code else "Times New Roman"
    run.font.size = Pt(size_pt)
    run.font.color.rgb = BLACK
    run.bold = bold
    run.italic = italic


def set_cell_borders(cell, top="4", bottom="4", left="4", right="4") -> None:
    """Apply thin pure-black borders to a table cell."""
    tcPr = cell._tc.get_or_add_tcPr()
    tcBorders = parse_xml(
        f'<w:tcBorders {nsdecls("w")}>'
        f'<w:top w:val="single" w:sz="{top}" w:space="0" w:color="000000"/>'
        f'<w:left w:val="single" w:sz="{left}" w:space="0" w:color="000000"/>'
        f'<w:bottom w:val="single" w:sz="{bottom}" w:space="0" w:color="000000"/>'
        f'<w:right w:val="single" w:sz="{right}" w:space="0" w:color="000000"/>'
        f"</w:tcBorders>"
    )
    tcPr.append(tcBorders)


def set_cell_margins(cell, top=80, bottom=80, left=110, right=110) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = parse_xml(
        f'<w:tcMar {nsdecls("w")}>'
        f'<w:top w:w="{top}" w:type="dxa"/>'
        f'<w:bottom w:w="{bottom}" w:type="dxa"/>'
        f'<w:left w:w="{left}" w:type="dxa"/>'
        f'<w:right w:w="{right}" w:type="dxa"/>'
        f"</w:tcMar>"
    )
    tcPr.append(tcMar)


def set_paragraph_left_border(paragraph: docx.text.paragraph.Paragraph) -> None:
    pPr = paragraph._p.get_or_add_pPr()
    pBdr = parse_xml(
        f'<w:pBdr {nsdecls("w")}>'
        f'<w:left w:val="single" w:sz="12" w:space="8" w:color="000000"/>'
        f"</w:pBdr>"
    )
    pPr.append(pBdr)


def add_page_number_footer(section: docx.section.Section) -> None:
    """Add centered pure-black Times New Roman 11 pt page number to footer."""
    section.different_first_page_header_footer = True
    footer = section.footer
    p = footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(0)
    run = p.add_run()
    run.font.name = "Times New Roman"
    run.font.size = Pt(11)
    run.font.color.rgb = BLACK
    fldChar1 = OxmlElement("w:fldChar")
    fldChar1.set(qn("w:fldCharType"), "begin")
    instrText = OxmlElement("w:instrText")
    instrText.set(qn("xml:space"), "preserve")
    instrText.text = "PAGE"
    fldChar2 = OxmlElement("w:fldChar")
    fldChar2.set(qn("w:fldCharType"), "separate")
    fldChar3 = OxmlElement("w:fldChar")
    fldChar3.set(qn("w:fldCharType"), "end")
    r = run._r
    r.append(fldChar1)
    r.append(instrText)
    r.append(fldChar2)
    r.append(fldChar3)


def add_standard_paragraph(
    doc: docx.Document,
    text: str = "",
    align=WD_ALIGN_PARAGRAPH.JUSTIFY,
    line_spacing: float = 1.5,
    space_before: int = 0,
    space_after: int = 6,
    left_indent_cm: float = 0.0,
    keep_with_next: bool = False,
) -> docx.text.paragraph.Paragraph:
    p = doc.add_paragraph()
    p.alignment = align
    pf = p.paragraph_format
    pf.line_spacing = line_spacing
    pf.space_before = Pt(space_before)
    pf.space_after = Pt(space_after)
    pf.keep_with_next = keep_with_next
    if left_indent_cm:
        pf.left_indent = Cm(left_indent_cm)
    if text:
        add_inline_formatted_runs(p, text, base_size=12)
    return p


def add_chapter_heading(doc: docx.Document, title: str, page_break: bool = True) -> None:
    if page_break:
        doc.add_page_break()
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    pf = p.paragraph_format
    pf.line_spacing = 1.5
    pf.space_before = Pt(0)
    pf.space_after = Pt(12)
    pf.keep_with_next = True
    r = p.add_run(title.upper())
    r.font.name = "Times New Roman"
    r.font.size = Pt(14)
    r.font.color.rgb = BLACK
    r.bold = True


def add_subheading(doc: docx.Document, title: str, level: int) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    pf = p.paragraph_format
    pf.line_spacing = 1.5
    pf.space_before = Pt(10 if level == 2 else 6)
    pf.space_after = Pt(4)
    pf.keep_with_next = True
    add_inline_formatted_runs(p, title, base_size=12, force_bold=True, force_italic=False)


def add_figure(doc: docx.Document, img_name: str, caption: str) -> None:
    img_path = FIG_DIR / img_name
    if not img_path.exists():
        raise FileNotFoundError(f"Expected figure not found: {img_path}")
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.space_before = Pt(6)
    p_img.paragraph_format.space_after = Pt(3)
    p_img.paragraph_format.keep_with_next = True
    run = p_img.add_run()
    run.add_picture(str(img_path), width=Inches(5.5))

    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cap.paragraph_format.line_spacing = 1.15
    p_cap.paragraph_format.space_before = Pt(0)
    p_cap.paragraph_format.space_after = Pt(10)
    add_inline_formatted_runs(p_cap, f"*{caption}*", base_size=11)


def add_markdown_table(doc: docx.Document, rows: list[list[str]], alignments: list[str]) -> None:
    if not rows:
        return
    ncols = len(rows[0])
    table = doc.add_table(rows=len(rows), cols=ncols)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = True

    for r_idx, row_data in enumerate(rows):
        row = table.rows[r_idx]
        trPr = row._tr.get_or_add_trPr()
        trPr.append(OxmlElement("w:cantSplit"))
        if r_idx == 0:
            trPr.append(OxmlElement("w:tblHeader"))

        for c_idx in range(ncols):
            cell = row.cells[c_idx]
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            set_cell_margins(cell, top=70, bottom=70, left=90, right=90)
            if r_idx == 0:
                set_cell_borders(cell, top="8", bottom="8", left="4", right="4")
            elif r_idx == len(rows) - 1:
                set_cell_borders(cell, top="4", bottom="8", left="4", right="4")
            else:
                set_cell_borders(cell, top="4", bottom="4", left="4", right="4")

            p = cell.paragraphs[0]
            p.paragraph_format.line_spacing = 1.15
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)

            align_code = alignments[c_idx] if c_idx < len(alignments) else "left"
            if r_idx == 0 or align_code == "center":
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            elif align_code == "right":
                p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
            else:
                p.alignment = WD_ALIGN_PARAGRAPH.LEFT

            cell_text = row_data[c_idx] if c_idx < len(row_data) else ""
            add_inline_formatted_runs(
                p,
                cell_text,
                base_size=10,
                force_bold=(r_idx == 0),
            )

    spacer = doc.add_paragraph()
    spacer.paragraph_format.space_before = Pt(0)
    spacer.paragraph_format.space_after = Pt(6)


def add_code_block(doc: docx.Document, code_lines: list[str]) -> None:
    tbl = doc.add_table(rows=1, cols=1)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    cell = tbl.rows[0].cells[0]
    set_cell_borders(cell, top="4", bottom="4", left="8", right="4")
    set_cell_margins(cell, top=90, bottom=90, left=130, right=110)

    p = cell.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.line_spacing = 1.1
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(0)
    run = p.add_run("\n".join(code_lines))
    run.font.name = "Courier New"
    run.font.size = Pt(9)
    run.font.color.rgb = BLACK

    spacer = doc.add_paragraph()
    spacer.paragraph_format.space_before = Pt(0)
    spacer.paragraph_format.space_after = Pt(6)


def build_cover_and_identity(doc: docx.Document, identity_lines: list[str]) -> None:
    """Build clean formal black-and-white cover + project identity table matching template."""
    p_top = doc.add_paragraph()
    p_top.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_top.paragraph_format.line_spacing = 1.5
    p_top.paragraph_format.space_before = Pt(12)
    p_top.paragraph_format.space_after = Pt(6)
    for idx, line in enumerate(
        [
            "LAPORAN TUGAS BESAR",
            "MATA KULIAH PEMBELAJARAN MENDALAM (DEEP LEARNING)",
        ]
    ):
        if idx > 0:
            p_top.add_run("\n")
        r = p_top.add_run(line)
        r.font.name = "Times New Roman"
        r.font.size = Pt(14)
        r.font.color.rgb = BLACK
        r.bold = True

    p_title = doc.add_paragraph()
    p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_title.paragraph_format.line_spacing = 1.5
    p_title.paragraph_format.space_before = Pt(18)
    p_title.paragraph_format.space_after = Pt(24)
    r_title = p_title.add_run(
        "SVARA: PENGEMBANGAN SISTEM SPOKEN LANGUAGE UNDERSTANDING BERBASIS "
        "ARSITEKTUR WAV2VEC 2.0 MULTI-HEAD CLASSIFIER UNTUK PENGENDALIAN "
        "PERANGKAT RUMAH PINTAR BILINGUAL REAL-TIME"
    )
    r_title.font.name = "Times New Roman"
    r_title.font.size = Pt(13)
    r_title.font.color.rgb = BLACK
    r_title.bold = True

    p_id_hdr = doc.add_paragraph()
    p_id_hdr.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p_id_hdr.paragraph_format.space_before = Pt(6)
    p_id_hdr.paragraph_format.space_after = Pt(6)
    p_id_hdr.paragraph_format.keep_with_next = True
    r_id = p_id_hdr.add_run("IDENTITAS PROYEK")
    r_id.font.name = "Times New Roman"
    r_id.font.size = Pt(12)
    r_id.font.color.rgb = BLACK
    r_id.bold = True

    # Parse key-value items from identity_lines
    items: list[tuple[str, str]] = []
    cur_key: str | None = None
    cur_vals: list[str] = []
    for raw in identity_lines:
        s = raw.strip()
        if not s or s.startswith("## IDENTITAS"):
            continue
        m = re.match(r"^\*\s+\*\*(.+?)\*\*:\s*(.*)$", s)
        if m:
            if cur_key is not None:
                items.append((cur_key, "\n".join(cur_vals).strip()))
            cur_key = m.group(1).strip()
            cur_vals = [m.group(2).strip()] if m.group(2).strip() else []
        elif re.match(r"^\d+\.\s+", s) and cur_key is not None:
            cur_vals.append(s)
    if cur_key is not None:
        items.append((cur_key, "\n".join(cur_vals).strip()))

    tbl = doc.add_table(rows=len(items), cols=2)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    for idx, (k, v) in enumerate(items):
        row = tbl.rows[idx]
        trPr = row._tr.get_or_add_trPr()
        trPr.append(OxmlElement("w:cantSplit"))
        c0, c1 = row.cells[0], row.cells[1]
        c0.width = Cm(5.0)
        c1.width = Cm(9.5)
        for c in (c0, c1):
            set_cell_margins(c, top=75, bottom=75, left=100, right=100)
            set_cell_borders(c, top="4", bottom="4", left="4", right="4")
        p0 = c0.paragraphs[0]
        p0.paragraph_format.line_spacing = 1.15
        p0.paragraph_format.space_after = Pt(0)
        add_inline_formatted_runs(p0, k, base_size=12, force_bold=True)

        p1 = c1.paragraphs[0]
        p1.paragraph_format.line_spacing = 1.15
        p1.paragraph_format.space_after = Pt(0)
        add_inline_formatted_runs(p1, v, base_size=12)

    p_uni = doc.add_paragraph()
    p_uni.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_uni.paragraph_format.line_spacing = 1.5
    p_uni.paragraph_format.space_before = Pt(36)
    p_uni.paragraph_format.space_after = Pt(0)
    for idx, line in enumerate(
        [
            "PROGRAM STUDI TEKNIK INFORMATIKA",
            "FAKULTAS ILMU KOMPUTER",
            "UNIVERSITAS MERCU BUANA",
            "2026",
        ]
    ):
        if idx > 0:
            p_uni.add_run("\n")
        r = p_uni.add_run(line)
        r.font.name = "Times New Roman"
        r.font.size = Pt(12)
        r.font.color.rgb = BLACK
        r.bold = True


def parse_table_block(lines: list[str]) -> tuple[list[list[str]], list[str]]:
    rows: list[list[str]] = []
    alignments: list[str] = []
    for idx, line in enumerate(lines):
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if idx == 1 and all(re.fullmatch(r":?-{2,}:?", c.replace(" ", "")) for c in cells):
            for c in cells:
                if c.startswith(":") and c.endswith(":"):
                    alignments.append("center")
                elif c.endswith(":"):
                    alignments.append("right")
                else:
                    alignments.append("left")
            continue
        rows.append(cells)
    return rows, alignments


def render_markdown_lines(doc: docx.Document, lines: list[str]) -> None:
    i = 0
    n = len(lines)
    while i < n:
        raw = lines[i]
        stripped = raw.strip()

        # Skip horizontal rules and markdown title banners
        if not stripped or stripped == "---" or stripped.startswith("# DOKUMEN MASTER"):
            i += 1
            continue

        # Code block ```
        if stripped.startswith("```"):
            code_lines: list[str] = []
            i += 1
            while i < n and not lines[i].strip().startswith("```"):
                code_lines.append(lines[i].rstrip("\n"))
                i += 1
            add_code_block(doc, code_lines)
            i += 1
            continue

        # Multi-line $$ ... $$ or single-line $$ ... $$
        if stripped.startswith("$$"):
            if stripped.endswith("$$") and len(stripped) > 4:
                eq_text = latex_to_unicode(stripped[2:-2])
                i += 1
            else:
                eq_parts = [stripped[2:]]
                i += 1
                while i < n and "$$" not in lines[i]:
                    eq_parts.append(lines[i].strip())
                    i += 1
                if i < n:
                    eq_parts.append(lines[i].strip().replace("$$", ""))
                    i += 1
                eq_text = latex_to_unicode(" ".join(eq_parts))
            p_eq = doc.add_paragraph()
            p_eq.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p_eq.paragraph_format.line_spacing = 1.5
            p_eq.paragraph_format.space_before = Pt(4)
            p_eq.paragraph_format.space_after = Pt(6)
            r_eq = p_eq.add_run(eq_text)
            r_eq.font.name = "Times New Roman"
            r_eq.font.size = Pt(12)
            r_eq.font.color.rgb = BLACK
            r_eq.italic = True
            continue

        # Markdown Table
        if stripped.startswith("|") and i + 1 < n and lines[i + 1].strip().startswith("|"):
            tbl_lines: list[str] = []
            while i < n and lines[i].strip().startswith("|"):
                tbl_lines.append(lines[i])
                i += 1
            rows, aligns = parse_table_block(tbl_lines)
            add_markdown_table(doc, rows, aligns)
            continue

        # Headings
        if stripped.startswith("# "):
            add_chapter_heading(doc, stripped[2:].strip(), page_break=True)
            i += 1
            continue
        if stripped.startswith("## "):
            title = stripped[3:].strip()
            if title in {"ABSTRAK", "ABSTRACT"}:
                add_chapter_heading(doc, title, page_break=(title == "ABSTRAK"))
            else:
                add_subheading(doc, title, level=2)
            i += 1
            continue
        if stripped.startswith("### "):
            title = stripped[4:].strip()
            add_subheading(doc, title, level=3)
            if stripped in SECTION_FIGURES:
                for img_name, cap in SECTION_FIGURES[stripped]:
                    add_figure(doc, img_name, cap)
            i += 1
            continue

        # Blockquote > ...
        if stripped.startswith("> "):
            quote_text = stripped[2:].strip()
            p_q = add_standard_paragraph(
                doc,
                quote_text,
                align=WD_ALIGN_PARAGRAPH.JUSTIFY,
                line_spacing=1.3,
                space_before=4,
                space_after=8,
                left_indent_cm=0.6,
            )
            set_paragraph_left_border(p_q)
            i += 1
            continue

        # Indented bullet sub-item (   * ...)
        m_sub_bullet = re.match(r"^\s{2,}[*\-]\s+(.*)$", raw)
        if m_sub_bullet:
            add_standard_paragraph(
                doc,
                f"–  {m_sub_bullet.group(1).strip()}",
                align=WD_ALIGN_PARAGRAPH.JUSTIFY,
                line_spacing=1.5,
                space_before=0,
                space_after=4,
                left_indent_cm=1.3,
            )
            i += 1
            continue

        # Top-level bullet (* ...)
        m_bullet = re.match(r"^[*\-]\s+(.*)$", stripped)
        if m_bullet:
            add_standard_paragraph(
                doc,
                f"•  {m_bullet.group(1).strip()}",
                align=WD_ALIGN_PARAGRAPH.JUSTIFY,
                line_spacing=1.5,
                space_before=0,
                space_after=4,
                left_indent_cm=0.65,
            )
            i += 1
            continue

        # Numbered item (1. ...)
        m_num = re.match(r"^(\d+\.)\s+(.*)$", stripped)
        if m_num:
            add_standard_paragraph(
                doc,
                f"{m_num.group(1)} {m_num.group(2).strip()}",
                align=WD_ALIGN_PARAGRAPH.JUSTIFY,
                line_spacing=1.5,
                space_before=0,
                space_after=4,
                left_indent_cm=0.65,
            )
            i += 1
            continue

        # Table title line (e.g., **Tabel 6.1** ...) -> keep_with_next
        is_tbl_caption = stripped.startswith("**Tabel ")
        is_ieee_ref = bool(re.match(r"^\[\d+\]\s+", stripped))
        p = add_standard_paragraph(
            doc,
            stripped,
            align=WD_ALIGN_PARAGRAPH.LEFT if is_ieee_ref else WD_ALIGN_PARAGRAPH.JUSTIFY,
            line_spacing=1.5,
            space_before=6 if is_tbl_caption else 0,
            space_after=3 if is_tbl_caption else 6,
            left_indent_cm=0.0,
            keep_with_next=is_tbl_caption,
        )

        # Insert post-text figures if matched
        for trigger, img_name, cap in POST_TEXT_FIGURES:
            if stripped.startswith(trigger):
                add_figure(doc, img_name, cap)
        _ = p
        i += 1


def build_report() -> pathlib.Path:
    part1_lines = PART1_PATH.read_text(encoding="utf-8").splitlines()
    part2_lines = PART2_PATH.read_text(encoding="utf-8").splitlines()

    # Split part1 into Identity block vs body starting at ## ABSTRAK
    id_start = next(idx for idx, line in enumerate(part1_lines) if "## IDENTITAS PROYEK" in line)
    abs_start = next(idx for idx, line in enumerate(part1_lines) if "## ABSTRAK" in line)
    identity_lines = part1_lines[id_start:abs_start]
    part1_body = part1_lines[abs_start:]

    doc = docx.Document()

    # Configure base Normal style cleanly
    normal_style = doc.styles["Normal"]
    normal_style.font.name = "Times New Roman"
    normal_style.font.size = Pt(12)
    normal_style.font.color.rgb = BLACK

    # Configure A4 page margins (Indonesia academic standard: Top/Right/Bottom 3 cm, Left 3.5 cm)
    sec = doc.sections[0]
    sec.page_width = Cm(21.0)
    sec.page_height = Cm(29.7)
    sec.top_margin = Cm(3.0)
    sec.bottom_margin = Cm(3.0)
    sec.left_margin = Cm(3.5)
    sec.right_margin = Cm(3.0)
    add_page_number_footer(sec)

    build_cover_and_identity(doc, identity_lines)
    render_markdown_lines(doc, part1_body)
    render_markdown_lines(doc, part2_lines)

    OUT_DOCX.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(OUT_DOCX))
    return OUT_DOCX


if __name__ == "__main__":
    out = build_report()
    print(f"Generated: {out} ({out.stat().st_size} bytes)")
