"""Build the complete publication-grade English manuscript paper/fc_nca_paper.docx
using exact verified Phase A audit numbers, ablation CSVs, and 300-DPI English figures.

Reads the clean Cambria / booktabs / OMML OOXML shell from paper/fc_nca_rapor.docx
read-only (leaving fc_nca_rapor.docx untouched) and writes paper/fc_nca_paper.docx atomically.
"""

from __future__ import annotations

import io
import re
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import List, Sequence, Tuple
from xml.sax.saxutils import escape

from PIL import Image

DOC_OPEN = (
    '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
    '<w:document mc:Ignorable="w14 w15 wp14" '
    'xmlns:wpc="http://schemas.microsoft.com/office/word/2010/wordprocessingCanvas" '
    'xmlns:mc="http://schemas.openxmlformats.org/markup-compatibility/2006" '
    'xmlns:o="urn:schemas-microsoft-com:office:office" '
    'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
    'xmlns:m="http://schemas.openxmlformats.org/officeDocument/2006/math" '
    'xmlns:v="urn:schemas-microsoft-com:vml" '
    'xmlns:wp14="http://schemas.microsoft.com/office/word/2010/wordprocessingDrawing" '
    'xmlns:wp="http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing" '
    'xmlns:w10="urn:schemas-microsoft-com:office:word" '
    'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" '
    'xmlns:w14="http://schemas.microsoft.com/office/2010/wordml" '
    'xmlns:w15="http://schemas.microsoft.com/office/2012/wordml" '
    'xmlns:wpg="http://schemas.microsoft.com/office/word/2010/wordprocessingGroup" '
    'xmlns:wpi="http://schemas.microsoft.com/office/word/2010/wordprocessingInk" '
    'xmlns:wne="http://schemas.microsoft.com/office/word/2006/wordml" '
    'xmlns:wps="http://schemas.microsoft.com/office/word/2010/wordprocessingShape">'
    "<w:body>"
)

SECT_PR = (
    "<w:sectPr>"
    '<w:footerReference w:type="default" r:id="rId6"/>'
    '<w:pgSz w:w="11906" w:h="16838" w:orient="portrait"/>'
    '<w:pgMar w:top="1304" w:right="1304" w:bottom="1304" w:left="1304" w:header="708" w:footer="708" w:gutter="0"/>'
    "<w:pgNumType/>"
    '<w:docGrid w:linePitch="360"/>'
    "</w:sectPr>"
)

DOC_CLOSE = SECT_PR + "</w:body></w:document>"

CORE_XML = (
    '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
    '<cp:coreProperties xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties" '
    'xmlns:dc="http://purl.org/dc/elements/1.1/" '
    'xmlns:dcterms="http://purl.org/dc/terms/" '
    'xmlns:dcmitype="http://purl.org/dc/dcmitype/" '
    'xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance">'
    "<dc:title>Wildfire Spread Prediction with Fuel-Conserving Neural Cellular Automata (FC-NCA)</dc:title>"
    "<dc:creator>Mehmet Arda Hakbilen</dc:creator>"
    "<cp:revision>3</cp:revision>"
    "</cp:coreProperties>"
)

BANNED_WORDS = (
    "delve",
    "crucial",
    "pivotal",
    "groundbreaking",
    "comprehensive",
    "seamless",
    "robust framework",
    "leverage",
    "notably",
    "underscores",
    "testament",
    "landscape",
    "tapestry",
    "game-changer",
    "moreover",
    "furthermore",
)

FORBIDDEN_CODE_ARTIFACTS = (
    "out_0",
    "out_1",
    "selection_seed",
    "spotting_rate",
    "p_t0",
    "u_t",
    "totalling",
)

_TOKEN_RE = re.compile(r"(\*\*[^*]+\*\*|\*[^*]+\*|\^\{[^}]+\}|_\{[^}]+\})")


def _run(text: str, *, bold: bool = False, italic: bool = False, vert: str | None = None, sz: int | None = None) -> str:
    rpr_parts: List[str] = []
    if bold:
        rpr_parts.append("<w:b/><w:bCs/>")
    if italic:
        rpr_parts.append("<w:i/><w:iCs/>")
    if sz is not None:
        rpr_parts.append(f'<w:sz w:val="{sz}"/><w:szCs w:val="{sz}"/>')
    if vert in ("superscript", "subscript"):
        rpr_parts.append(f'<w:vertAlign w:val="{vert}"/>')
    rpr = f"<w:rPr>{''.join(rpr_parts)}</w:rPr>" if rpr_parts else ""
    if "\t" in text:
        segs = text.split("\t")
        out = []
        for idx, s in enumerate(segs):
            if s:
                out.append(f'<w:r>{rpr}<w:t xml:space="preserve">{escape(s)}</w:t></w:r>')
            if idx < len(segs) - 1:
                out.append(f"<w:r>{rpr}<w:tab/></w:r>")
        return "".join(out)
    return f'<w:r>{rpr}<w:t xml:space="preserve">{escape(text)}</w:t></w:r>'


def render_inline(
    markup: str,
    *,
    sz: int | None = None,
    base_bold: bool = False,
    base_italic: bool = False,
    base_vert: str | None = None,
) -> str:
    assert "\u2014" not in markup, f"Em-dash forbidden: {markup!r}"
    parts: List[str] = []
    pos = 0
    for m in _TOKEN_RE.finditer(markup):
        if m.start() > pos:
            parts.append(
                _run(markup[pos : m.start()], bold=base_bold, italic=base_italic, vert=base_vert, sz=sz)
            )
        tok = m.group(0)
        if tok.startswith("**") and tok.endswith("**"):
            parts.append(
                render_inline(tok[2:-2], sz=sz, base_bold=True, base_italic=base_italic, base_vert=base_vert)
            )
        elif tok.startswith("*") and tok.endswith("*"):
            parts.append(
                render_inline(tok[1:-1], sz=sz, base_bold=base_bold, base_italic=True, base_vert=base_vert)
            )
        elif tok.startswith("^{") and tok.endswith("}"):
            parts.append(
                render_inline(tok[2:-1], sz=sz, base_bold=base_bold, base_italic=base_italic, base_vert="superscript")
            )
        elif tok.startswith("_{") and tok.endswith("}"):
            parts.append(
                render_inline(tok[2:-1], sz=sz, base_bold=base_bold, base_italic=base_italic, base_vert="subscript")
            )
        pos = m.end()
    if pos < len(markup):
        parts.append(_run(markup[pos:], bold=base_bold, italic=base_italic, vert=base_vert, sz=sz))
    return "".join(parts)


def p_title(text: str) -> str:
    return f'<w:p><w:pPr><w:spacing w:after="180"/><w:jc w:val="center"/></w:pPr>{render_inline(text, sz=32, base_bold=True)}</w:p>'


def p_center(text: str, *, sz: int = 21, bold: bool = False, italic: bool = False, before: int = 0, after: int = 0) -> str:
    sp = f'<w:spacing w:before="{before}" w:after="{after}"/>' if (before or after) else ""
    return f'<w:p><w:pPr>{sp}<w:jc w:val="center"/></w:pPr>{render_inline(text, sz=sz, base_bold=bold, base_italic=italic)}</w:p>'


def p_abstract(text: str, *, after: int = 120) -> str:
    return (
        f'<w:p><w:pPr><w:spacing w:after="{after}" w:line="288"/>'
        '<w:ind w:left="567" w:right="567"/><w:jc w:val="both"/></w:pPr>'
        f"{render_inline(text)}</w:p>"
    )


def p_keywords(terms: str) -> str:
    return (
        '<w:p><w:pPr><w:spacing w:before="40" w:after="200" w:line="264"/>'
        '<w:ind w:left="567" w:right="567"/><w:jc w:val="both"/></w:pPr>'
        f"{render_inline('**Keywords:** *' + terms + '*', sz=20)}</w:p>"
    )


def p_heading(level: int, text: str) -> str:
    return f'<w:p><w:pPr><w:pStyle w:val="Heading{level}"/><w:keepNext/></w:pPr>{render_inline(text)}</w:p>'


def p_body(text: str) -> str:
    return (
        '<w:p><w:pPr><w:spacing w:after="140" w:line="288"/><w:jc w:val="both"/></w:pPr>'
        f"{render_inline(text)}</w:p>"
    )


def p_hanging_item(label: str, text: str) -> str:
    return (
        '<w:p><w:pPr><w:tabs><w:tab w:val="left" w:pos="567"/></w:tabs>'
        '<w:spacing w:after="100" w:line="288"/>'
        '<w:ind w:left="567" w:hanging="397"/><w:jc w:val="both"/></w:pPr>'
        f"{render_inline(label + chr(9) + text)}</w:p>"
    )


def p_table_caption(label: str, text: str) -> str:
    return (
        '<w:p><w:pPr><w:keepNext/><w:keepLines/><w:spacing w:before="200" w:after="80" w:line="264"/>'
        '<w:jc w:val="both"/></w:pPr>'
        f"{render_inline('**' + label + '** ' + text, sz=19)}</w:p>"
    )


def p_figure_caption(label: str, text: str) -> str:
    return (
        '<w:p><w:pPr><w:keepLines/><w:spacing w:before="60" w:after="220" w:line="264"/>'
        '<w:jc w:val="both"/></w:pPr>'
        f"{render_inline('**' + label + '** ' + text, sz=19)}</w:p>"
    )


def p_reference(num: int, text: str) -> str:
    return (
        '<w:p><w:pPr><w:tabs><w:tab w:val="left" w:pos="454"/></w:tabs>'
        '<w:spacing w:after="80" w:line="264"/>'
        '<w:ind w:left="454" w:hanging="454"/><w:jc w:val="both"/></w:pPr>'
        f"{render_inline(f'[{num}]\t' + text, sz=20)}</w:p>"
    )


def p_omml_eq(omml_inner: str, eq_num: int, *, keep_next: bool = False) -> str:
    kn = "<w:keepNext/>" if keep_next else ""
    return (
        f'<w:p><w:pPr>{kn}<w:tabs><w:tab w:val="center" w:pos="4649"/>'
        '<w:tab w:val="right" w:pos="9298"/></w:tabs>'
        '<w:spacing w:before="60" w:after="100"/></w:pPr>'
        "<w:r><w:tab/></w:r>"
        f"<m:oMath>{omml_inner}</m:oMath>"
        f'<w:r><w:tab/><w:t xml:space="preserve">({eq_num})</w:t></w:r></w:p>'
    )


def m_r(t: str) -> str:
    """Math italic run (variables)."""
    return f'<m:r><m:t xml:space="preserve">{escape(t)}</m:t></m:r>'


def m_op(t: str) -> str:
    """Upright (roman) math run for multi-letter operators, delimiters, and Δ/𝕀."""
    return f'<m:r><m:rPr><m:sty m:val="p"/></m:rPr><m:t xml:space="preserve">{escape(t)}</m:t></m:r>'


def m_sub(base: str, sub: str, *, base_plain: bool = False, sub_plain: bool = False) -> str:
    b_xml = m_op(base) if base_plain else m_r(base)
    s_xml = m_op(sub) if sub_plain else m_r(sub)
    return f"<m:sSub><m:sSubPr/><m:e>{b_xml}</m:e><m:sub>{s_xml}</m:sub></m:sSub>"


def make_equations() -> List[str]:
    eq1 = (
        m_sub("m", "t")
        + m_r("(i, j) = ")
        + m_op("𝕀")
        + m_r("(")
        + "<m:func><m:funcPr/><m:fName><m:limLow>"
        + f"<m:e>{m_op('max')}</m:e>"
        + "<m:lim>"
        + m_r("(p, q) ∈ ")
        + m_sub("𝒩", "3×3", sub_plain=True)
        + m_r("(i, j)")
        + "</m:lim></m:limLow></m:fName>"
        + f"<m:e>{m_sub('f', 't')}{m_r('(p, q)')}</m:e></m:func>"
        + m_r(" > τ)")
    )
    eq2 = (
        m_op("Δ")
        + m_sub("u", "t")
        + m_r(" = ")
        + m_sub("m", "t")
        + m_r(" ⋅ ")
        + m_sub("r", "t")
        + m_r(" ⋅ ")
        + m_sub("u", "t")
        + m_r(",\u2003\u2003")
        + m_sub("u", "t+1")
        + m_r(" = ")
        + m_sub("u", "t")
        + m_r(" − ")
        + m_op("Δ")
        + m_sub("u", "t")
    )
    eq3 = (
        m_sub("f", "t+1")
        + m_r(" = ")
        + "<m:func><m:funcPr/><m:fName>"
        + m_op("clamp")
        + "</m:fName><m:e>"
        + m_r("((1 − ")
        + m_sub("δ", "t")
        + m_r(")")
        + m_sub("f", "t")
        + m_r(" + ")
        + m_op("Δ")
        + m_sub("u", "t")
        + m_r(", 0, 1)")
        + "</m:e></m:func>"
    )
    return [p_omml_eq(eq1, 1, keep_next=True), p_omml_eq(eq2, 2, keep_next=True), p_omml_eq(eq3, 3)]


def make_table(
    headers: Sequence[str],
    rows: Sequence[Sequence[str]],
    col_widths: Sequence[int],
    alignments: Sequence[str],
    *,
    font_sz: int = 16,
    section_breaks: Sequence[int] = (),
    keep_together: bool = True,
    cell_pad_lr: int = 60,
) -> str:
    total_w = sum(col_widths)
    grid = "".join(f'<w:gridCol w:w="{w}"/>' for w in col_widths)
    tbl_pr = (
        f'<w:tblPr><w:tblW w:type="dxa" w:w="{total_w}"/>'
        "<w:tblBorders>"
        '<w:top w:val="none" w:sz="0" w:color="auto"/>'
        '<w:left w:val="none" w:sz="0" w:color="auto"/>'
        '<w:bottom w:val="none" w:sz="0" w:color="auto"/>'
        '<w:right w:val="none" w:sz="0" w:color="auto"/>'
        '<w:insideH w:val="none" w:sz="0" w:color="auto"/>'
        '<w:insideV w:val="none" w:sz="0" w:color="auto"/>'
        "</w:tblBorders></w:tblPr>"
    )

    def _cell(
        text: str,
        w: int,
        jc: str,
        top_b: str,
        bot_b: str,
        is_bold: bool,
        shade: str | None = None,
        keep_next_row: bool = False,
    ) -> str:
        shd = f'<w:shd w:val="clear" w:color="auto" w:fill="{shade}"/>' if shade else ""
        kn = "<w:keepNext/>" if keep_next_row else ""
        lines = text.split("\n")
        ps = []
        for ln in lines:
            ps.append(
                f'<w:p><w:pPr>{kn}<w:spacing w:before="0" w:after="0" w:line="220"/><w:jc w:val="{jc}"/></w:pPr>'
                f"{render_inline(ln, sz=font_sz, base_bold=is_bold)}</w:p>"
            )
        return (
            f'<w:tc><w:tcPr><w:tcW w:type="dxa" w:w="{w}"/>'
            f"<w:tcBorders>{top_b}"
            '<w:left w:val="none" w:sz="0" w:color="FFFFFF"/>'
            f"{bot_b}"
            '<w:right w:val="none" w:sz="0" w:color="FFFFFF"/></w:tcBorders>'
            f"{shd}"
            f'<w:tcMar><w:top w:w="40" w:type="dxa"/><w:left w:w="{cell_pad_lr}" w:type="dxa"/>'
            f'<w:bottom w:w="40" w:type="dxa"/><w:right w:w="{cell_pad_lr}" w:type="dxa"/></w:tcMar>'
            '<w:vAlign w:val="center"/></w:tcPr>'
            + "".join(ps)
            + "</w:tc>"
        )

    out_rows: List[str] = []
    h_top = '<w:top w:val="single" w:color="000000" w:sz="12"/>'
    h_bot = '<w:bottom w:val="single" w:color="000000" w:sz="6"/>'
    h_cells = "".join(
        _cell(h, w, a, h_top, h_bot, True, shade="F5F5F5", keep_next_row=keep_together)
        for h, w, a in zip(headers, col_widths, alignments)
    )
    out_rows.append(f"<w:tr><w:trPr><w:tblHeader/><w:cantSplit/></w:trPr>{h_cells}</w:tr>")

    n_rows = len(rows)
    for r_idx, row in enumerate(rows):
        is_last = r_idx == n_rows - 1
        top_b = (
            '<w:top w:val="single" w:color="999999" w:sz="4"/>'
            if r_idx in section_breaks
            else '<w:top w:val="none" w:sz="0" w:color="FFFFFF"/>'
        )
        bot_b = (
            '<w:bottom w:val="single" w:color="000000" w:sz="12"/>'
            if is_last
            else '<w:bottom w:val="none" w:sz="0" w:color="FFFFFF"/>'
        )
        cells = "".join(
            _cell(val, w, a, top_b, bot_b, False, shade=None, keep_next_row=(keep_together and not is_last))
            for val, w, a in zip(row, col_widths, alignments)
        )
        out_rows.append(f"<w:tr><w:trPr><w:cantSplit/></w:trPr>{cells}</w:tr>")

    spacer = '<w:p><w:pPr><w:spacing w:before="0" w:after="100" w:line="120"/></w:pPr></w:p>'
    return f"<w:tbl>{tbl_pr}<w:tblGrid>{grid}</w:tblGrid>{''.join(out_rows)}</w:tbl>{spacer}"


def p_image(rid: str, img_path: Path, docpr_id: int, width_emu: int = 5905500) -> str:
    with Image.open(img_path) as im:
        w_px, h_px = im.size
    height_emu = int(round(width_emu * (h_px / w_px)))
    return (
        '<w:p><w:pPr><w:keepNext/><w:spacing w:before="120" w:after="40"/><w:jc w:val="center"/></w:pPr>'
        "<w:r><w:drawing>"
        '<wp:inline distT="0" distB="0" distL="0" distR="0">'
        f'<wp:extent cx="{width_emu}" cy="{height_emu}"/>'
        '<wp:effectExtent l="0" t="0" r="0" b="0"/>'
        f'<wp:docPr id="{docpr_id}" name="Figure {docpr_id}"/>'
        '<wp:cNvGraphicFramePr><a:graphicFrameLocks xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" noChangeAspect="1"/></wp:cNvGraphicFramePr>'
        '<a:graphic xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">'
        '<a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/picture">'
        '<pic:pic xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture">'
        f'<pic:nvPicPr><pic:cNvPr id="{docpr_id}" name="{img_path.name}"/><pic:cNvPicPr><a:picLocks noChangeAspect="1" noChangeArrowheads="1"/></pic:cNvPicPr></pic:nvPicPr>'
        f'<pic:blipFill><a:blip r:embed="{rid}" cstate="none"/><a:stretch><a:fillRect/></a:stretch></pic:blipFill>'
        f'<pic:spPr bwMode="auto"><a:xfrm><a:off x="0" y="0"/><a:ext cx="{width_emu}" cy="{height_emu}"/></a:xfrm>'
        '<a:prstGeom prst="rect"><a:avLst/></a:prstGeom></pic:spPr>'
        "</pic:pic></a:graphicData></a:graphic></wp:inline></w:drawing></w:r></w:p>"
    )


def build_body_elements() -> Tuple[List[str], List[str]]:
    els: List[str] = []
    texts: List[str] = []

    def add(xml_str: str, plain: str = "") -> None:
        els.append(xml_str)
        if plain:
            texts.append(plain)

    # Title block
    add(p_title("Wildfire Spread Prediction with Fuel-Conserving Neural Cellular Automata (FC-NCA)"))
    add(p_center("Mehmet Arda Hakbilen", sz=23))
    add(p_center("Department of Software Engineering, Ankara University", sz=21, italic=True))
    add(p_center("23291164@ogrenci.ankara.edu.tr", sz=19, before=20, after=40))
    add(p_center("December 2026 (Preview Draft)", sz=20, before=40, after=260))

    # Abstract + Keywords
    add(p_center("Abstract", sz=22, bold=True, after=100))
    abs_txt = (
        "Deep learning models for wildfire spread achieve strong short-horizon accuracy, yet their predictions "
        "carry no physical guarantees. During autoregressive rollouts, fuel can drop below zero or grow without "
        "source, and accuracy degrades sharply on larger grids unseen during training. We propose a "
        "Fuel-Conserving Neural Cellular Automaton (FC-NCA) with 15,048 to 21,192 parameters in which each cell "
        "reads only its 3×3 neighborhood and passes its outputs through a three-step hard fuel-depletion and "
        "local-ignition layer. Across multiple random seeds, we compare FC-NCA against a parameter-matched "
        "Unconstrained NCA and a 2D U-Net on a controlled physical simulator and two satellite benchmarks: "
        "Next Day Wildfire Spread (NDWS; 1 km, single-day) and WildfireSpreadTS (375 m, 5-day). FC-NCA produces "
        "zero fuel violations across all three environments, outperforms GroupNorm 2D U-Net on the synthetic "
        "256×256 zero-shot test (0.836 vs. 0.637 Intersection over Union, IoU), and exceeds U-Net's pooled test "
        "Area Under the Precision-Recall Curve (PR-AUC) by 16.8% (0.171 vs. 0.147) on the WildfireSpreadTS "
        "128×128 zero-shot benchmark. Post-hoc monotonic clamping and soft physics-penalty (PINN) baselines still "
        "fail to stop firebreak leakage. A local 3×3 receptive field cannot capture long-range ember spotting or "
        "daily jumps exceeding 8 km in NDWS, and fire-level differences on WildfireSpreadTS remain suggestive "
        "after Holm multiple-comparison correction (minimum adjusted *p* = 0.067)."
    )
    add(p_abstract(abs_txt), abs_txt)
    kw_txt = (
        "Wildfire spread prediction, Neural Cellular Automata, physics-constrained deep learning, "
        "fuel conservation, remote sensing."
    )
    add(p_keywords(kw_txt), kw_txt)

    # 1. Introduction
    add(p_heading(1, "1. Introduction"))
    p1_1 = (
        "Surface wildfire spread is a local physical process. A cell ignites from heat transferred by burning "
        "neighbors, and the rate of transfer depends nonlinearly on wind direction, terrain slope, fuel load, "
        "and fuel moisture [1]: a fire front advancing downwind and upslope travels several times faster than "
        "one burning against the wind across identical fuel. Error accumulation over multi-step rollouts is "
        "the primary modeling obstacle. To forecast hours or days ahead, a model feeds its own prediction back "
        "as input, so small single-step errors compound into the initial condition of every subsequent step and "
        "can grow over 30 steps into spurious burning across large portions of the map."
    )
    add(p_body(p1_1), p1_1)

    p1_2 = (
        "Convolutional architectures widely used in this domain, such as 2D U-Net [2], exhibit two structural "
        "limitations. First, their outputs obey no physical constraints. While minimizing pixel-wise training "
        "loss, a network regressing fire intensity and remaining fuel can drive fuel below zero or regenerate "
        "fuel inside burned scars; larger parameter counts (over 266,000 in 2D U-Net) do not prevent these "
        "violations. Second, encoder-decoder architectures and spatial normalization layers implicitly adapt to "
        "the training grid dimensions. When a model trained on 64×64 chips is evaluated on 128×128 or 256×256 "
        "domains, its accuracy degrades sharply. Because operational forecast regions rarely match training "
        "chip sizes, grid-size transfer is practically as important as physical consistency."
    )
    add(p_body(p1_2), p1_2)

    p1_3 = (
        "We test whether embedding monotonic fuel depletion and local ignition gating directly inside a "
        "compact 3×3 Neural Cellular Automaton (NCA) update rule eliminates physical violations and preserves "
        "accuracy across unseen grid sizes while remaining competitive with larger convolutional models. "
        "Our contributions are threefold:"
    )
    add(p_body(p1_3), p1_3)

    c_1 = (
        "The FC-NCA architecture, which pairs the 3×3 local perception of Neural Cellular Automata [3] with a "
        "hard physical constraint layer that makes negative fuel, fuel regrowth, and spontaneous ignition far "
        "from active fire structurally impossible."
    )
    c_2 = (
        "Multi-seed evaluation against an exact-parameter Unconstrained NCA, a validation-calibrated "
        "Rule-Based CA, and a 2D U-Net across a controlled synthetic simulator and two real satellite datasets: "
        "Next Day Wildfire Spread (NDWS) [4] and WildfireSpreadTS [5]."
    )
    c_3 = (
        "Targeted ablations isolating each design choice: post-hoc range clamping (clamp(0, 1)), monotonic "
        "clamping (clamp(0, *u*_{*t*})), soft physics-penalty regularization (PINN), per-pixel LayerNorm "
        "2D U-Net, mid-rollout firebreak interventions, zero-shot grid scaling, and *t*_{0} = 0 oversampling "
        "verification for step-1 performance, complemented by an interactive browser workbench for spatial "
        "error inspection."
    )
    add(p_hanging_item("(1)", c_1), c_1)
    add(p_hanging_item("(2)", c_2), c_2)
    add(p_hanging_item("(3)", c_3), c_3)

    p1_4 = (
        "Active fire pixels typically occupy less than 10% of a map. Under this class imbalance, a trivial "
        "all-zero predictor exceeds 90% pixel accuracy, so pixel accuracy is omitted. Instead, we report "
        "active-fire Intersection over Union (IoU), F1, threshold-independent Area Under the Precision-Recall "
        "Curve (PR-AUC), and precision/recall where relevant. Physical consistency is measured by the negative "
        "fuel rate (cells with *u* < −10^{−3}) and the fuel increase rate (cell-steps with "
        "*u*_{*t*+1} > *u*_{*t*} + 10^{−3})."
    )
    add(p_body(p1_4), p1_4)

    # 2. Related Work
    add(p_heading(1, "2. Related Work"))
    p2_1 = (
        "Classical wildfire spread modeling builds on semi-empirical physics. Rothermel [1] formulated surface "
        "fire spread rate as a function of fuel load, moisture, wind, and slope, and FARSITE [6] embedded that "
        "formulation into a Huygens-principle fire-front simulator widely adopted for operational planning. "
        "Cellular automata represent the same local dynamics on discrete grids. Alexandridis et al. [7] "
        "reproduced the 1990 Spetses Island wildfire by conditioning neighbor-to-neighbor ignition probabilities "
        "on wind, slope, and vegetation. Such models are interpretable and conserve fuel naturally, but their "
        "parameters rely on manual specification or regional calibration and are not learned directly from "
        "satellite imagery. Our validation-calibrated Rule-Based CA represents this classical family."
    )
    add(p_body(p2_1), p2_1)

    p2_2 = (
        "Growing satellite archives recast wildfire forecasting as image-to-image prediction. Huot et al. [4] "
        "introduced NDWS, pairing daily US active-fire masks at 1 km resolution with topography, meteorology, "
        "and vegetation channels, and showed that a convolutional autoencoder beats simple baselines. Gerard "
        "et al. [5] released WildfireSpreadTS, a 375 m Visible Infrared Imaging Radiometer Suite (VIIRS) "
        "multi-day benchmark evaluated with 2D U-Net [2] as well as spatiotemporal architectures including the "
        "temporal-attention U-TAE [8] and ConvLSTM [9]. Existing satellite benchmarks evaluate fire-mask "
        "accuracy and do not test physical fuel consistency or zero-shot generalization to unseen grid sizes."
    )
    add(p_body(p2_2), p2_2)

    p2_3 = (
        "Neural Cellular Automata [3] apply one shared small network to every cell using only its local "
        "neighborhood, learning stable update rules capable of self-repair. Because the rule is compact and "
        "position-invariant, it transfers directly across grid dimensions. In physics-guided machine learning, "
        "physics-informed neural networks (PINNs) [10] penalize PDE residuals in the loss function, which "
        "reduces violations softly without guaranteeing adherence after training or under out-of-distribution "
        "interventions. More recent work enforces analytic conservation laws directly inside network "
        "architectures: Beucler et al. [11] projected network outputs onto exact mass and energy conservation "
        "constraints, and Richter-Powell et al. [12] constructed divergence-free neural conservation laws. "
        "FC-NCA brings hard architectural constraints into a compact 3×3 NCA update rule, enforcing "
        "non-negative monotonic fuel depletion and local ignition gating at every step regardless of weights."
    )
    add(p_body(p2_3), p2_3)

    # 3. Methodology
    add(p_heading(1, "3. Methodology"))
    add(p_heading(2, "3.1 State Representation and Local Perception"))
    p3_1 = (
        "Each cell (*i*, *j*) on the 2D grid holds a state vector with two physical channels, active fire "
        "intensity *f*_{*t*} ∈ [0, 1] and remaining fuel *u*_{*t*} ∈ [0, 1] (with *u*_{0} ∈ [0, 1]), alongside "
        "six learned hidden channels *c*_{*t*}. The hidden state is initialized to *c*_{0} = 0 and updated via "
        "the contractive rule *c*_{*t*+1} = 0.7*c*_{*t*} + 0.3 tanh(Δ*c*_{*t*}), where Δ*c*_{*t*} is the MLP "
        "hidden-state output. Since *c*_{0} ∈ (−1, 1), this convex combination keeps *c*_{*t*} strictly inside "
        "(−1, 1) over arbitrary rollout horizons. Each cell also reads immutable environmental forcing channels: "
        "4 channels in the synthetic simulator (elevation, two wind components, fuel moisture); 11 channels in "
        "NDWS (elevation, wind components, specific humidity, energy release component ERC, drought index PDSI, "
        "minimum and maximum temperature, precipitation, population, and an observation validity mask); and "
        "16 channels in WildfireSpreadTS (7 static terrain and land-cover channels plus 9 daily-varying "
        "meteorology and validity channels)."
    )
    add(p_body(p3_1), p3_1)

    p3_2 = (
        "Every cell perceives its 3×3 neighborhood through four fixed depthwise kernels per state channel "
        "(identity, Sobel-*x*/8, Sobel-*y*/8, and Laplacian/8). To avoid spurious boundary gradients, static "
        "forcing and fuel channels use *replicate* padding, while fire and hidden channels use constant zero "
        "(0.0) padding matching an external no-fire boundary. The resulting perception vector (48 channels on "
        "synthetic, 76 on NDWS, and 96 on WildfireSpreadTS) feeds a shared 1×1 convolutional MLP with widths "
        "*C*_{perc} → 128 → 64 → 8 and SiLU activations. Depending on the input channel count, FC-NCA contains "
        "only 15,048 (synthetic), 18,632 (NDWS), or 21,192 (WildfireSpreadTS) trainable parameters."
    )
    add(p_body(p3_2), p3_2)

    add(p_heading(2, "3.2 Hard Physical Constraint Layer"))
    p3_3 = (
        "Let *z*_{0} and *z*_{1} denote the first two scalar logits of the MLP output head. Passing them "
        "through sigmoid activations yields a burn fraction *r*_{*t*} = σ(*z*_{0}) ∈ (0, 1) and a fire decay "
        "coefficient *δ*_{*t*} = σ(*z*_{1}) ∈ (0, 1). Rather than adding unconstrained increments directly to "
        "the state, FC-NCA applies a three-step physical constraint layer cell-wise at every (*i*, *j*):"
    )
    add(p_body(p3_3), p3_3)

    for eq_xml in make_equations():
        add(eq_xml)

    p3_4 = (
        "Here *τ* = 10^{−4}, 𝒩_{3×3}(*i*, *j*) denotes the 3×3 neighborhood including cell (*i*, *j*) itself, "
        "and 𝕀(·) is the indicator function; all variables in Eqs. (2) and (3) are indexed cell-wise at "
        "(*i*, *j*). Because the indicator in Eq. (1) is discontinuous, *m*_{*t*} acts as a detached binary "
        "gate (*stop-gradient*): gradients flow through *r*_{*t*}, *u*_{*t*}, *δ*_{*t*}, and *f*_{*t*} wherever "
        "*m*_{*t*} = 1 and are zeroed where *m*_{*t*} = 0. Strictly speaking, Eqs. (1)–(3) do not conserve "
        "total *u*_{*t*} + *f*_{*t*} (fire dissipates via *δ*_{*t*}*f*_{*t*} and is upper-clipped at 1); "
        "instead, they guarantee three invariants regardless of learned weights: (i) given *u*_{0} ∈ [0, 1] "
        "and *m*_{*t*}, *r*_{*t*} ∈ [0, 1], consumed fuel satisfies Δ*u*_{*t*} ≤ *u*_{*t*}, ensuring "
        "*u*_{*t*+1} ≥ 0; (ii) since Δ*u*_{*t*} ≥ 0, remaining fuel is monotonically non-increasing "
        "(*u*_{*t*+1} ≤ *u*_{*t*}); and (iii) any cell without active fire in its 3×3 neighborhood has "
        "*m*_{*t*} = 0, preventing spontaneous ignition and fuel consumption."
    )
    add(p_body(p3_4), p3_4)

    p3_5 = (
        "Our primary ablation, Unconstrained NCA, shares the exact same perception bank, padding, MLP "
        "architecture, and parameter count, removing only Eqs. (1)–(3). Its first two raw outputs act as "
        "additive updates: *f*_{*t*+1} = clamp(*f*_{*t*} + *δf*_{*t*}, 0, 1) and "
        "*u*_{*t*+1} = *u*_{*t*} + *δu*_{*t*}, where *δu*_{*t*} is an unconstrained signed increment distinct "
        "from burned fuel Δ*u*_{*t*} in Eq. (2). Any behavioral gap between FC-NCA and Unconstrained NCA "
        "isolates the effect of the hard constraint layer."
    )
    add(p_body(p3_5), p3_5)

    add(p_heading(2, "3.3 Baselines, Training Setup, and Reproducibility"))
    p3_6 = (
        "We benchmark FC-NCA against four core baselines plus targeted ablations. Persistence repeats the "
        "initial fire mask unchanged. Rule-Based CA (synthetic only) tunes six parameters of a hand-crafted "
        "local heuristic via grid plus coordinate search strictly on the validation set. Unconstrained NCA is "
        "the exact-parameter ablation defined above; we also train a Soft-PINN variant on synthetic data adding "
        "*λ*_{phys} · (mean(ReLU(−*u*)) + mean(ReLU(*u*_{*t*+1} − *u*_{*t*}))) with *λ*_{phys} = 1.0 to the "
        "training loss. The 2D U-Net [2] is a compact two-level encoder-decoder with bottleneck (widths "
        "24 → 48 → 96 → 48 → 24), double 3×3 convolutions (padding = 1), GroupNorm(8) [13], SiLU activations, "
        "and bilinear upsampling, totaling 266,690 (synthetic), 268,177 (NDWS), or 269,257 (WildfireSpreadTS) "
        "parameters. This compact two-level architecture fits 5-day autoregressive BPTT within our 8 GB GPU "
        "budget; comparisons against larger spatiotemporal architectures such as U-TAE [8] and ConvLSTM [9] are "
        "left to future work. To test whether GroupNorm's spatial (*H*, *W*) normalization drives U-Net's "
        "zero-shot scaling drop, we also train a 266,690-parameter 2D U-Net with channel-only per-pixel "
        "LayerNorm (normalizing across *C* at each (*h*, *w*) independently, making normalization 100% "
        "invariant to *H* and *W*)."
    )
    add(p_body(p3_6), p3_6)

    p3_7 = (
        "Synthetic models train with multi-step backpropagation through time (BPTT), increasing the rollout "
        "horizon from 4 to 8 and 16 steps at epochs 0, 20, and 45. The synthetic loss sums Focal-BCE [14], "
        "squared-denominator Soft Dice [15], and remaining-fuel MSE. Because satellite datasets lack "
        "ground-truth fuel labels, satellite models train with masked Focal-BCE [14] and Soft Dice [15], "
        "excluding cloudy or missing (NaN or −1) pixels from both loss and metrics; decision thresholds are "
        "selected per model and seed on the validation split to maximize F1. All runs execute on a single "
        "8 GB RTX 5060 Laptop GPU using AdamW (weight decay 10^{−4}), CosineAnnealingLR "
        "(*η*_{min} = 10^{−4}), gradient clipping at 1.0, and bfloat16 mixed precision (Table 1)."
    )
    add(p_body(p3_7), p3_7)

    # Table 1: Reproducibility & Hyperparameter Summary
    add(
        p_table_caption(
            "Table 1.",
            "Architecture, training, and evaluation hyperparameters across all three benchmarks. All neural "
            "models use AdamW (weight decay 10^{−4}), CosineAnnealingLR (*η*_{min} = 10^{−4}), gradient clip "
            "1.0, and bfloat16 mixed precision. Abbreviations: perc. = perception channels, GN(8) = 8-group "
            "GroupNorm, LR = initial learning rate, AR = autoregressive, *γ* = focal focusing parameter, "
            "*w*_{+} = positive class weight.",
        )
    )
    t1_headers = ["Setting", "Synthetic Simulator", "NDWS (1 km)", "WildfireSpreadTS (375 m)"]
    t1_rows = [
        ["Random seeds", "3 seeds (42, 43, 44)", "3 seeds (42, 43, 44)", "5 seeds (42–46)"],
        ["FC-NCA / U-Net params", "15,048 / 266,690", "18,632 / 268,177", "21,192 / 269,257"],
        ["Perception / forcing", "48 perc. (4 static)", "76 perc. (11 static)", "96 perc. (7 static + 9 daily)"],
        ["MLP / U-Net widths", "48 → 128 → 64 → 8 (SiLU)\nU-Net: 24 → 48 → 96, GN(8)", "76 → 128 → 64 → 8 (SiLU)\nU-Net: 24 → 48 → 96, GN(8)", "96 → 128 → 64 → 8 (SiLU)\nU-Net: 24 → 48 → 96, GN(8)"],
        ["Epochs / Batch / LR", "90 / 16 / 3.0×10^{−3}", "18 / 64 / 2.5×10^{−3}", "30 / 32 / 2.0×10^{−3}"],
        ["Horizon / Substeps", "BPTT 4 → 8 → 16; test 32 steps", "Single-day; NCA *K* = 8 substeps", "5-day AR; NCA *K* = 6/day (30)"],
        ["Loss weights", "Focal-BCE(1, *γ* = 2, *w*_{+} = 3)\n+ Dice(1) + Fuel MSE(2)", "Masked Focal-BCE(1, *γ* = 2, *w*_{+} = 6)\n+ Masked Dice(1)", "Masked Focal-BCE(1, *γ* = 2, *w*_{+} = 5)\n+ Masked Dice(1)"],
        ["Forcing protocol", "Static 4-channel fields", "Day-*t* channels held constant\nacross *K* = 8 substeps", "Observed daily gridMET (oracle);\nheld constant across *K* = 6/day"],
    ]
    add(make_table(t1_headers, t1_rows, [2150, 2380, 2380, 2388], ["left", "left", "left", "left"], font_sz=15))

    add(p_heading(2, "3.4 Experimental Setup"))
    p3_8 = (
        "For controlled experiments, we implemented a vectorized, deterministic 2D Rothermel-inspired [1] "
        "simulator in which neighboring heat flux scales with downwind alignment and upslope gradient and "
        "attenuates with moisture; burned fuel converts directly into fire intensity, so the simulator itself "
        "conserves fuel. Elevation, wind, moisture, and fuel fields are generated with fixed physical spatial "
        "wavelengths so 64×64 and 256×256 maps share identical per-cell statistics, isolating grid-size change "
        "from distribution shift. Models train on 256 episodes (64×64), validate on 40 episodes, and test on "
        "48 episodes (seed offset 9000) over 32-step rollouts; zero-shot scaling uses 16 episodes at 256×256. "
        "Reported 32-step synthetic IoU is pooled micro-IoU computed globally across all test episodes, all "
        "32 steps, and all pixels. Neural models are trained across 3 seeds (42, 43, 44) and reported as "
        "mean ± std."
    )
    add(p_body(p3_8), p3_8)

    p3_9 = (
        "NDWS [4] provides 1 km 64×64 satellite chips of US wildfires with day-*t* fire mask, day-(*t* + 1) "
        "fire mask, and 11 environmental channels across the official split (14,979 train, 1,877 validation, "
        "1,689 test). Cloud and missing pixels (−1) are excluded from loss and metrics. Initial fuel *u*_{0} "
        "is scaled Normalized Difference Vegetation Index (NDVI). Because a 3×3 rule moves at most 1 km per "
        "step, both NCAs execute *K* = 8 internal substeps per day (holding the 11 day-*t* forcing channels "
        "constant across all 8 substeps) and supervise only the final substep, while 2D U-Net predicts day "
        "*t* + 1 in a single pass. All NDWS neural models train across 3 seeds (42, 43, 44)."
    )
    add(p_body(p3_9), p3_9)

    p3_10 = (
        "Because NDWS's 1 km pixels coarsen active fronts and its single-day horizon cannot measure multi-step "
        "drift, we also evaluate on WildfireSpreadTS [5] (375 m VIIRS daily time series). To stay within local "
        "storage and 8 GB GPU limits without cherry-picking, we pinned a deterministic 125-fire manifest "
        "(selection seed 2024) by uniform random sampling without replacement from sorted eligible fires "
        "(≥ 6 consecutive active fire days and grid ≥ 128×128; eligible/selected per year: 2018 102/45, "
        "2019 35/35, 2021 100/20, 2020 113/25). Strict year-based splits separate training (2018 + 2019: 632 "
        "windows), validation (2021: 129 windows), and testing (2020: 25 fires, 107 windows). Inputs comprise "
        "16 calibrated channels (excluding uncalibrated Global Forecast System (GFS) forecast wind direction and "
        "cross-year inconsistent GFS precipitation forecasts). Each 5-day autoregressive rollout supplies "
        "observed daily gridMET meteorology (oracle observed daily weather forcing), held constant across each "
        "day's *K* = 6 internal NCA substeps (30 steps total), while 2D U-Net steps autoregressively one day at "
        "a time. All models train on 64×64 crops across 5 seeds (42–46) and evaluate on both 64×64 crops and "
        "unseen 128×128 full chips."
    )
    add(p_body(p3_10), p3_10)

    # 4. Results and Discussion
    add(p_heading(1, "4. Results and Discussion"))
    add(p_heading(2, "4.1 Synthetic Simulator and Ablations"))
    add(p_heading(3, "4.1.1 Main Benchmark, Zero-Shot Scaling, Clamping, PINN, and Normalization Ablations"))

    p4_1 = (
        "Table 2 summarizes 64×64 test performance and 256×256 zero-shot scaling across all baselines and "
        "ablations. At 64×64, FC-NCA and Unconstrained NCA both achieve 0.841 IoU, diverging on physical "
        "consistency: Unconstrained NCA produces negative fuel in 5.39 ± 0.50% of cells and increases fuel in "
        "28.05 ± 4.59% of cell-steps, whereas FC-NCA stays at 0.00% on both metrics. GroupNorm 2D U-Net uses "
        "17.7× more parameters (266,690) yet reaches 0.763 ± 0.011 IoU with 9.44 ± 0.45% negative fuel and "
        "21.26 ± 5.90% fuel increase. On unseen 256×256 grids, FC-NCA retains 0.836 ± 0.007 IoU, whereas "
        "GroupNorm U-Net drops to 0.637 ± 0.155 IoU with severe seed-to-seed instability."
    )
    add(p_body(p4_1), p4_1)

    p4_2 = (
        "Three targeted ablations isolate the underlying mechanisms. First, post-hoc range clamping "
        "(clamp(0, 1)) without retraining zeroes negative fuel by definition yet leaves fuel increase high "
        "(13.87% to 27.00%) because range clipping does not constrain inter-step transitions. Stronger "
        "step-wise monotonic clamping (*u*_{*t*+1} = clamp(*u*_{*t*+1}, 0, *u*_{*t*})) drives both negative "
        "fuel and fuel increase to 0.00%, slightly reduces 64×64 IoU (Unconstrained NCA 0.841 → 0.829; U-Net "
        "0.763 → 0.756), and still fails to contain firebreaks (Section 4.1.2). Second, adding a soft physics "
        "penalty (Soft-PINN, *λ*_{phys} = 1.0) to Unconstrained NCA preserves 64×64 IoU (0.837 ± 0.005) and "
        "reduces in-distribution violations (negative fuel 5.39% → 1.61 ± 0.41%; fuel increase "
        "28.05% → 17.66 ± 2.80%), but neither eliminates violations nor preserves 256×256 scaling "
        "(0.781 ± 0.033 IoU). Third, replacing GroupNorm with 100% (*H*, *W*)-invariant per-pixel LayerNorm "
        "cuts 2D U-Net's 256×256 cross-seed standard deviation eightfold (±0.155 → ±0.019), confirming that "
        "GroupNorm's spatial statistics caused the erratic seed collapse. Even with fully grid-invariant "
        "normalization, however, per-pixel LayerNorm U-Net still drops 13.4% from 64×64 to 256×256 "
        "(0.654 ± 0.014 → 0.566 ± 0.019), loses 0.109 IoU in-domain relative to GroupNorm U-Net, and retains "
        "9.18 ± 0.36% negative fuel. Spontaneous ignition was 0.00% for all models on synthetic rollouts and "
        "is omitted from Table 2."
    )
    add(p_body(p4_2), p4_2)

    # Table 2: Synthetic main + all ablations (column-wise best bolding, including ties)
    add(
        p_table_caption(
            "Table 2.",
            "Synthetic 32-step test (64×64, 48 episodes) and zero-shot scaling (256×256, 16 episodes) results "
            "(3 seeds: 42–44, mean ± std; pooled micro-IoU; physical violation threshold *ε* = 10^{−3}). "
            "Best value per metric within each scenario is shown in bold (including ties). Abbreviations: "
            "cal. = validation-calibrated, Per-Pixel LN = per-pixel LayerNorm, mono. clamp = monotonic clamping.",
        )
    )
    t2_headers = ["Scenario", "Model", "Params", "IoU ↑", "PR-AUC ↑", "Neg. Fuel\n(%) ↓", "Fuel Inc.\n(%) ↓"]
    t2_rows = [
        ["64×64", "Rule-Based CA", "0 (cal.)", "0.701", "0.856", "**0.00**", "**0.00**"],
        ["64×64", "2D U-Net (GroupNorm)", "266,690", "0.763 ± 0.011", "0.918 ± 0.015", "9.44 ± 0.45", "21.26 ± 5.90"],
        ["64×64", "2D U-Net + clamp(0, 1)", "266,690", "0.755 ± 0.025", "0.906 ± 0.033", "**0.00 ± 0.00**", "18.84 ± 4.88"],
        ["64×64", "2D U-Net + mono. clamp", "266,690", "0.756 ± 0.025", "0.910 ± 0.032", "**0.00 ± 0.00**", "**0.00 ± 0.00**"],
        ["64×64", "2D U-Net (Per-Pixel LN)", "266,690", "0.654 ± 0.014", "0.838 ± 0.012", "9.18 ± 0.36", "7.75 ± 2.24"],
        ["64×64", "Unconstrained NCA", "15,048", "0.841 ± 0.009", "0.961 ± 0.006", "5.39 ± 0.50", "28.05 ± 4.59"],
        ["64×64", "Unconstrained NCA + clamp(0, 1)", "15,048", "0.833 ± 0.009", "0.956 ± 0.006", "**0.00 ± 0.00**", "25.97 ± 4.75"],
        ["64×64", "Unconstrained NCA + mono. clamp", "15,048", "0.829 ± 0.005", "0.957 ± 0.006", "**0.00 ± 0.00**", "**0.00 ± 0.00**"],
        ["64×64", "Unconstrained NCA + Soft-PINN (*λ*_{phys} = 1.0)", "15,048", "0.837 ± 0.005", "0.958 ± 0.004", "1.61 ± 0.41", "17.66 ± 2.80"],
        ["64×64", "FC-NCA (Proposed)", "15,048", "0.841 ± 0.010", "**0.965 ± 0.005**", "**0.00 ± 0.00**", "**0.00 ± 0.00**"],
        ["64×64", "FC-NCA (*p*_{*t*0} = 0.25)", "15,048", "**0.844 ± 0.008**", "0.961 ± 0.004", "**0.00 ± 0.00**", "**0.00 ± 0.00**"],
        ["256×256", "Rule-Based CA", "0 (cal.)", "0.651", "0.791", "**0.00**", "**0.00**"],
        ["256×256", "2D U-Net (GroupNorm)", "266,690", "0.637 ± 0.155", "0.791 ± 0.161", "1.59 ± 0.54", "19.69 ± 23.55"],
        ["256×256", "2D U-Net + clamp(0, 1)", "266,690", "0.679 ± 0.113", "0.843 ± 0.091", "**0.00 ± 0.00**", "13.87 ± 14.41"],
        ["256×256", "2D U-Net + mono. clamp", "266,690", "0.659 ± 0.143", "0.820 ± 0.129", "**0.00 ± 0.00**", "**0.00 ± 0.00**"],
        ["256×256", "2D U-Net (Per-Pixel LN)", "266,690", "0.566 ± 0.019", "0.735 ± 0.023", "1.28 ± 0.46", "4.29 ± 5.00"],
        ["256×256", "Unconstrained NCA", "15,048", "0.809 ± 0.027", "0.924 ± 0.028", "0.91 ± 0.42", "27.45 ± 9.42"],
        ["256×256", "Unconstrained NCA + clamp(0, 1)", "15,048", "0.802 ± 0.017", "0.917 ± 0.014", "**0.00 ± 0.00**", "27.00 ± 9.38"],
        ["256×256", "Unconstrained NCA + mono. clamp", "15,048", "0.798 ± 0.020", "0.915 ± 0.023", "**0.00 ± 0.00**", "**0.00 ± 0.00**"],
        ["256×256", "Unconstrained NCA + Soft-PINN (*λ*_{phys} = 1.0)", "15,048", "0.781 ± 0.033", "0.893 ± 0.040", "0.55 ± 0.14", "16.37 ± 1.11"],
        ["256×256", "FC-NCA (Proposed)", "15,048", "0.836 ± 0.007", "0.968 ± 0.005", "**0.00 ± 0.00**", "**0.00 ± 0.00**"],
        ["256×256", "FC-NCA (*p*_{*t*0} = 0.25)", "15,048", "**0.844 ± 0.004**", "**0.969 ± 0.001**", "**0.00 ± 0.00**", "**0.00 ± 0.00**"],
    ]
    add(
        make_table(
            t2_headers,
            t2_rows,
            [780, 2970, 780, 1190, 1190, 1190, 1198],
            ["left", "left", "right", "right", "right", "right", "right"],
            font_sz=14,
            section_breaks=(11,),
        )
    )

    # Figure 1
    add(p_image("rId8", Path("paper/figures/fig1_clamp_ablation.png"), 1))
    add(
        p_figure_caption(
            "Figure 1.",
            "Post-hoc clamp(0, 1) and monotonic clamp(0, *u*_{*t*}) ablation (3 seeds, mean ± std; lower error "
            "bars on non-negative percentages are clipped at 0%). Range clamping removes negative fuel without "
            "preventing fuel increase or firebreak regrowth; monotonic clamping zeroes strip fuel regrowth yet "
            "still fails to match FC-NCA's firebreak containment because fire updates remain decoupled from fuel "
            "consumption.",
        )
    )

    add(p_heading(3, "4.1.2 Firebreak Intervention"))
    p4_3 = (
        "At step *t* = 8 of a 36-step rollout, a full-span zero-fuel strip is inserted downwind ahead of the "
        "advancing front across widths of 1, 2, and 3 cells (16 scenarios per width). A scenario counts as "
        "contained if no cell in the protected region behind the strip reaches the 0.15 fire threshold through "
        "step 36. The ground-truth simulator achieves 100.0% containment and 0.0% strip regrowth at every width "
        "(Table 3)."
    )
    add(p_body(p4_3), p4_3)

    p4_4 = (
        "Both FC-NCA and FC-NCA (*p*_{*t*0} = 0.25) contain 100.0 ± 0.0% of fires at widths 2 and 3 with 0.0% "
        "fuel regrowth, dropping to 77.1 ± 3.6% at width 1. In those uncontained width-1 episodes, a "
        "sub-threshold fire halo (10^{−4} < *f* < 10^{−2}) reaches past the strip position before step 8, "
        "keeping the neighborhood mask active behind the cut. Unconstrained NCA and GroupNorm 2D U-Net regrow "
        "fuel inside the strip in 51.8% to 72.1% of cell-steps and leak across the barrier. Soft-PINN "
        "(*λ*_{phys} = 1.0) breaks down under this out-of-distribution intervention, regrowing fuel in 64.6% "
        "to 88.1% of strip cell-steps and containing only 2.1% / 43.8% / 66.7%. Monotonic clamping "
        "(clamp(0, *u*_{*t*})) forces strip regrowth to exact 0.0%, yet containment remains 6.3% / 37.5% / "
        "64.6% for Unconstrained NCA and 0.0% / 72.9% / 87.5% for 2D U-Net. Because the unconstrained fire "
        "increment *δf*_{*t*} is decoupled from fuel consumption Δ*u*_{*t*}, fire crosses the empty strip even "
        "when fuel stays zero. Per-pixel LayerNorm U-Net also regrows fuel in 38.9% to 44.4% of strip "
        "cell-steps and fails full containment."
    )
    add(p_body(p4_4), p4_4)

    # Table 3: Firebreak (column-wise best bolding for containment / regrowth independently)
    add(
        p_table_caption(
            "Table 3.",
            "Mid-rollout firebreak intervention (inserted at *t* = 8, 16 scenarios per width, 3 seeds, "
            "mean ± std): containment rate (%) / strip fuel regrowth rate (%). Ground-truth simulator gives "
            "100.0 / 0.0 at all widths. Best value per metric is shown in bold (including ties).",
        )
    )
    t3_headers = ["Model", "Width 1", "Width 2", "Width 3"]
    t3_rows = [
        ["FC-NCA (Proposed)", "**77.1 ± 3.6** / **0.0 ± 0.0**", "**100.0 ± 0.0** / **0.0 ± 0.0**", "**100.0 ± 0.0** / **0.0 ± 0.0**"],
        ["FC-NCA (*p*_{*t*0} = 0.25)", "**77.1 ± 3.6** / **0.0 ± 0.0**", "**100.0 ± 0.0** / **0.0 ± 0.0**", "**100.0 ± 0.0** / **0.0 ± 0.0**"],
        ["Unconstrained NCA", "4.2 ± 3.6 / 72.1 ± 5.9", "58.3 ± 25.3 / 63.8 ± 7.2", "70.8 ± 19.1 / 71.8 ± 8.0"],
        ["Unconstrained NCA + clamp(0, 1)", "4.2 ± 3.6 / 80.2 ± 6.1", "31.3 ± 27.2 / 70.9 ± 5.6", "66.7 ± 19.1 / 75.7 ± 6.8"],
        ["Unconstrained NCA + mono. clamp", "6.3 ± 6.3 / **0.0 ± 0.0**", "37.5 ± 32.5 / **0.0 ± 0.0**", "64.6 ± 28.2 / **0.0 ± 0.0**"],
        ["Unconstrained NCA + Soft-PINN (*λ*_{phys} = 1.0)", "2.1 ± 3.6 / 88.1 ± 4.8", "43.8 ± 22.5 / 64.6 ± 10.1", "66.7 ± 13.0 / 70.6 ± 8.5"],
        ["2D U-Net (GroupNorm)", "0.0 ± 0.0 / 56.4 ± 3.4", "75.0 ± 12.5 / 51.8 ± 22.1", "89.6 ± 13.0 / 60.3 ± 22.0"],
        ["2D U-Net + clamp(0, 1)", "0.0 ± 0.0 / 62.2 ± 3.9", "68.8 ± 10.8 / 57.0 ± 20.9", "87.5 ± 12.5 / 65.0 ± 21.1"],
        ["2D U-Net + mono. clamp", "0.0 ± 0.0 / **0.0 ± 0.0**", "72.9 ± 3.6 / **0.0 ± 0.0**", "87.5 ± 12.5 / **0.0 ± 0.0**"],
        ["2D U-Net (Per-Pixel LN)", "16.7 ± 9.5 / 41.5 ± 12.7", "85.4 ± 14.4 / 38.9 ± 16.7", "95.8 ± 3.6 / 44.4 ± 10.2"],
    ]
    add(
        make_table(
            t3_headers,
            t3_rows,
            [3250, 2016, 2016, 2016],
            ["left", "right", "right", "right"],
            font_sz=14,
        )
    )

    add(p_heading(3, "4.1.3 First-Step (*t* = 1) Diagnosis, *t*_{0} = 0 Verification, and Local Receptive Field Limit"))
    p4_5 = (
        "Two failure modes bound the synthetic model: first-step under-ignition and long-range ember spotting. "
        "At step *t* = 1, baseline FC-NCA scores 0.711 ± 0.005 IoU compared with 0.937 ± 0.019 for Unconstrained "
        "NCA and 0.950 ± 0.010 for 2D U-Net. Dissecting per-step errors shows 0.998 precision and 0.712 ± 0.005 "
        "recall: FC-NCA misses an average of 10.4 newly igniting front cells per episode, 96% of which are "
        "predicted in [0.075, 0.15) just below the 0.15 cutoff, with zero ground-truth ignitions blocked by "
        "*m*_{*t*}."
    )
    add(p_body(p4_5), p4_5)

    p4_6 = (
        "The cause is under-sampling of *t*_{0} = 0 during BPTT. Training windows start at a random time "
        "*t*_{0} in 40-step episodes, so *t*_{0} = 0 appears in only 1/25 to 1/37 of windows, even though its "
        "state (unburned fuel *u* ≈ 0.76 under hot ignition cells *f* ≈ 0.49) differs sharply from mid-rollout "
        "active cells (*u* ≈ 0.15, *f* ≈ 0.31). At *t*_{0} = 0, FC-NCA's front burn rate trails the simulator "
        "by 27% (0.098 vs. 0.134) compared with 10% mid-rollout. Starting from ground truth at *t*_{0} = 8 with "
        "zeroed hidden state (*c*_{0} = 0) lifts one-step IoU to 0.938, matching Unconstrained NCA; in a full "
        "rollout from *t*_{0} = 0, IoU recovers to 0.875 at step 2 and 0.948 at step 5. Lowering only the "
        "prediction cutoff to 0.10 lifts step-1 IoU to 0.840. To verify the diagnosis directly, we trained "
        "3 seeds of FC-NCA (*p*_{*t*0} = 0.25) with 25% of training windows starting at *t*_{0} = 0. This "
        "single change raises step-1 IoU from 0.711 ± 0.005 to 0.809 ± 0.052 (+0.098, closing 43% of the gap "
        "to Unconstrained NCA; recall 0.712 → 0.820 ± 0.061) while improving 32-step 64×64 IoU to "
        "0.844 ± 0.008 and 256×256 zero-shot IoU to 0.844 ± 0.004 with 0.00% violations (Tables 2–3 and "
        "Figure 2)."
    )
    add(p_body(p4_6), p4_6)

    p4_7 = (
        "To test the local receptive-field limit, a separate paired 20-episode spotting suite (seed offset "
        "40000; 3-seed means, whose clean baselines differ slightly from Table 2's 48-episode test split) adds "
        "downwind ember jumps of 5 to 10 cells (spotting rate *p*_{spot} = 0.04). Under spotting, FC-NCA drops "
        "from 0.844 ± 0.004 to 0.469 ± 0.001 IoU (drop 0.375 ± 0.005), missing 99.65 ± 0.19% of spotted embers. "
        "Unconstrained NCA (0.848 ± 0.005 → 0.479 ± 0.005; miss 99.59 ± 0.15%), 2D U-Net (0.775 ± 0.021 → "
        "0.455 ± 0.007; miss 98.79 ± 1.13%), and Rule-Based CA (0.725 → 0.439; miss 97.86%) degrade similarly, "
        "confirming that non-local ember transport requires an explicit long-range mechanism."
    )
    add(p_body(p4_7), p4_7)

    # Figure 2
    add(p_image("rId9", Path("paper/figures/fig2_step1_diagnosis.png"), 2))
    add(
        p_figure_caption(
            "Figure 2.",
            "Synthetic step-1 (*t* = 1) diagnosis and *p*_{*t*0} = 0.25 verification (3 seeds, mean ± std). "
            "Left: per-step IoU over the 32-step rollout; *p*_{*t*0} = 0.25 oversampling lifts step-1 IoU from "
            "0.711 to 0.809. Center: recall (thick) and precision (dotted, ×), confirming the step-1 deficit is "
            "purely low recall. Right: one-step IoU starting from ground-truth states at varying *t*_{0} with "
            "hidden state zeroed (*c*_{0} = 0), isolating the drop to *t*_{0} = 0.",
        )
    )

    # 4.2 NDWS
    add(p_heading(2, "4.2 Real Satellite Data I: NDWS (1 km, Single-Day)"))
    p4_8 = (
        "Table 4 and Figure 3 report 3-seed NDWS test results (*N* = 1,689 chips). Across the full test split, "
        "all models cluster near 0.20 IoU, with 2D U-Net ahead in PR-AUC (0.269 ± 0.008 vs. 0.246 ± 0.001 for "
        "FC-NCA and 0.235 ± 0.004 for Unconstrained NCA). Test-set composition explains this gap. The 1,689 "
        "test chips form an exact 100.0% mutually exclusive partition: 727 chips (43.04%) spread locally within "
        "8 km, 760 chips (45.00%) contain jumps exceeding 8 km in a single day, 157 chips (9.30%) undergo "
        "clear-sky overnight extinction (zero next-day fire with ≥ 80% valid target pixels), and 45 chips "
        "(2.66%) have heavily clouded day-(*t* + 1) maps (< 80% valid) with zero visible fire. Overlapping "
        "these four disjoint categories, 99 chips (5.86%: 40 local, 44 jump, 7 clear extinction, 8 cloudy "
        "target) have > 5% cloud cover on day *t*."
    )
    add(p_body(p4_8), p4_8)

    p4_9 = (
        "A 3×3 rule run for *K* = 8 internal substeps cannot reach beyond 8 km or ignite under day-*t* cloud "
        "occlusion, giving U-Net's multi-scale receptive field an advantage in both subsets. On the 727 "
        "local-spread chips within 8 km, FC-NCA attains 94.1% of U-Net's PR-AUC (0.341 ± 0.001 vs. "
        "0.363 ± 0.010) with 14.4× fewer parameters (18,632 vs. 268,177). On the 157 clear-sky extinction chips, "
        "false-positive pixel rates stay below 0.13% for all models (FC-NCA 0.084%, U-Net 0.075%, Unconstrained "
        "NCA 0.131%). In the unsupervised fuel channel, Unconstrained NCA produces negative fuel in "
        "96.51 ± 0.29% of cells and increases fuel in 7.63 ± 10.45% of cell-steps, while FC-NCA stays at 0.00%; "
        "single-pass 2D U-Net maintains no fuel state (N/A)."
    )
    add(p_body(p4_9), p4_9)

    # Table 4: NDWS (column-wise best bolding per subset)
    add(
        p_table_caption(
            "Table 4.",
            "NDWS (1 km, single-day) test results (*N* = 1,689 chips, 3 seeds: 42–44, mean ± std). NCA models "
            "execute *K* = 8 internal substeps; single-pass 2D U-Net and Persistence carry no fuel state (N/A). "
            "Fuel violation rates are measured over the full test split (– denotes subset-level values not "
            "reported separately). Best value per metric within each subset is shown in bold.",
        )
    )
    t4_headers = ["Subset (*N*)", "Model", "Params", "PR-AUC ↑", "F1 ↑", "IoU ↑", "Neg. Fuel\n(%) ↓", "Fuel Inc.\n(%) ↓"]
    t4_rows = [
        ["Full test (1,689)", "Persistence", "0", "0.107", "0.309", "0.183", "N/A", "N/A"],
        ["Full test (1,689)", "2D U-Net", "268,177", "**0.269 ± 0.008**", "**0.354 ± 0.007**", "**0.215 ± 0.005**", "N/A", "N/A"],
        ["Full test (1,689)", "Unconstrained NCA", "18,632", "0.235 ± 0.004", "0.335 ± 0.001", "0.201 ± 0.001", "96.51 ± 0.29", "7.63 ± 10.45"],
        ["Full test (1,689)", "FC-NCA (Proposed)", "18,632", "0.246 ± 0.001", "0.334 ± 0.002", "0.200 ± 0.002", "**0.00 ± 0.00**", "**0.00 ± 0.00**"],
        ["Local ≤ 8 km (727)", "Persistence", "0", "0.170", "**0.403**", "**0.252**", "–", "–"],
        ["Local ≤ 8 km (727)", "2D U-Net", "268,177", "**0.363 ± 0.010**", "0.395 ± 0.008", "0.246 ± 0.006", "–", "–"],
        ["Local ≤ 8 km (727)", "Unconstrained NCA", "18,632", "0.324 ± 0.007", "0.385 ± 0.002", "0.238 ± 0.002", "–", "–"],
        ["Local ≤ 8 km (727)", "FC-NCA (Proposed)", "18,632", "0.341 ± 0.001", "0.375 ± 0.004", "0.231 ± 0.003", "–", "–"],
        ["Jump > 8 km (760)", "Persistence", "0", "0.058", "0.201", "0.112", "–", "–"],
        ["Jump > 8 km (760)", "2D U-Net", "268,177", "**0.193 ± 0.007**", "**0.295 ± 0.007**", "**0.173 ± 0.005**", "–", "–"],
        ["Jump > 8 km (760)", "Unconstrained NCA", "18,632", "0.162 ± 0.002", "0.263 ± 0.001", "0.151 ± 0.000", "–", "–"],
        ["Jump > 8 km (760)", "FC-NCA (Proposed)", "18,632", "0.167 ± 0.001", "0.271 ± 0.001", "0.157 ± 0.001", "–", "–"],
        ["Cloudy day *t* (99)", "Persistence", "0", "0.043", "0.178", "0.098", "–", "–"],
        ["Cloudy day *t* (99)", "2D U-Net", "268,177", "**0.162 ± 0.011**", "**0.257 ± 0.013**", "**0.147 ± 0.008**", "–", "–"],
        ["Cloudy day *t* (99)", "Unconstrained NCA", "18,632", "0.121 ± 0.002", "0.245 ± 0.002", "0.140 ± 0.001", "–", "–"],
        ["Cloudy day *t* (99)", "FC-NCA (Proposed)", "18,632", "0.126 ± 0.003", "0.240 ± 0.007", "0.137 ± 0.004", "–", "–"],
    ]
    add(
        make_table(
            t4_headers,
            t4_rows,
            [1500, 1520, 800, 1100, 1080, 1080, 1108, 1110],
            ["left", "left", "right", "right", "right", "right", "right", "right"],
            font_sz=14,
            section_breaks=(4, 8, 12),
        )
    )

    # Figure 3
    add(p_image("rId10", Path("paper/figures/fig3_ndws_benchmark.png"), 3))
    add(
        p_figure_caption(
            "Figure 3.",
            "NDWS (1 km, single-day) satellite benchmark (3 seeds, mean ± std). Left: overall PR-AUC, F1, and "
            "IoU across all 1,689 test chips. Center: PR-AUC on local-spread (≤ 8 km, 43.0%), non-local jump "
            "(> 8 km, 45.0%), and heavy day-*t* cloud (> 5% cloud, 5.9%) subsets. Right: internal *K* = 8 fuel "
            "violation rates (lower error bars clipped at 0%, y-axis capped at 100%; single-pass 2D U-Net has "
            "no fuel state, N/A).",
        )
    )

    # 4.3 WildfireSpreadTS
    add(p_heading(2, "4.3 Real Satellite Data II: WildfireSpreadTS (375 m, 5-Day)"))
    p4_10 = (
        "Table 5 presents 5-day autoregressive test results pooled across all 107 test windows (5 seeds: 42–46) "
        "at the 64×64 training size and on unseen 128×128 full chips."
    )
    add(p_body(p4_10), p4_10)

    # Table 5: WSTS (column-wise best bolding per grid size, Re-burn FP (%) header)
    add(
        p_table_caption(
            "Table 5.",
            "WildfireSpreadTS 5-day autoregressive (AR) test results (5 seeds: 42–46, mean ± std; pooled across "
            "all 107 test windows). All models train on 64×64 crops; 2D U-Net (AR) and Persistence carry no "
            "fuel state (N/A). Best value per metric within each grid size is shown in bold.",
        )
    )
    t5_headers = ["Grid", "Model", "Params", "PR-AUC ↑", "F1 ↑", "IoU ↑", "Precision ↑", "Recall ↑", "Re-burn FP\n(%) ↓", "Neg. Fuel\n(%) ↓"]
    t5_rows = [
        ["64×64", "Persistence", "0", "0.067", "0.214", "0.120", "0.179", "0.267", "54.5", "N/A"],
        ["64×64", "2D U-Net (AR)", "269,257", "0.184 ± 0.012", "0.258 ± 0.014", "0.148 ± 0.009", "0.221 ± 0.011", "0.313 ± 0.041", "**24.1 ± 3.1**", "N/A"],
        ["64×64", "Unconstrained NCA", "21,192", "0.167 ± 0.005", "0.257 ± 0.003", "0.147 ± 0.002", "0.204 ± 0.007", "0.346 ± 0.013", "42.6 ± 4.5", "38.40 ± 23.18"],
        ["64×64", "FC-NCA (Proposed)", "21,192", "**0.194 ± 0.009**", "**0.273 ± 0.007**", "**0.158 ± 0.005**", "**0.224 ± 0.005**", "**0.351 ± 0.018**", "41.3 ± 1.9", "**0.00 ± 0.00**"],
        ["128×128", "Persistence", "0", "0.054", "0.209", "0.117", "0.176", "0.257", "53.9", "N/A"],
        ["128×128", "2D U-Net (AR)", "269,257", "0.147 ± 0.011", "0.207 ± 0.009", "0.115 ± 0.005", "0.147 ± 0.009", "**0.353 ± 0.037**", "**30.6 ± 3.9**", "N/A"],
        ["128×128", "Unconstrained NCA", "21,192", "0.148 ± 0.006", "0.249 ± 0.003", "0.142 ± 0.002", "0.198 ± 0.007", "0.335 ± 0.014", "43.4 ± 4.4", "38.65 ± 23.78"],
        ["128×128", "FC-NCA (Proposed)", "21,192", "**0.171 ± 0.007**", "**0.260 ± 0.005**", "**0.149 ± 0.003**", "**0.218 ± 0.005**", "0.321 ± 0.015", "40.3 ± 1.9", "**0.00 ± 0.00**"],
    ]
    add(
        make_table(
            t5_headers,
            t5_rows,
            [620, 1280, 620, 960, 960, 960, 960, 960, 960, 1018],
            ["left", "left", "right", "right", "right", "right", "right", "right", "right", "right"],
            font_sz=13,
            section_breaks=(4,),
            cell_pad_lr=36,
        )
    )

    p4_11 = (
        "At 64×64, FC-NCA records the highest mean across PR-AUC (0.194 ± 0.009), F1 (0.273 ± 0.007), and IoU "
        "(0.158 ± 0.005), though its margin over 2D U-Net is small and statistically indistinguishable at the "
        "fire level (raw *p* = 0.09 to 0.61). At the training resolution, FC-NCA matches 2D U-Net using 12.7× "
        "fewer parameters."
    )
    add(p_body(p4_11), p4_11)

    p4_12 = (
        "On zero-shot 128×128 chips, 2D U-Net's pooled F1 drops by 19.7% (0.258 → 0.207), matching Persistence "
        "(0.209). Precision and recall clarify why: U-Net's precision collapses from 0.221 to 0.147 while its "
        "recall rises from 0.313 to 0.353, over-predicting false positives across the larger map. FC-NCA loses "
        "only 5.0% F1 (0.273 → 0.260), maintains 0.218 ± 0.005 precision, exceeds U-Net by 16.8% in pooled "
        "PR-AUC and 29.4% in pooled IoU, and keeps fuel violations at 0.00%. Unconstrained NCA produces "
        "negative fuel in 38.65 ± 23.78% of cells at this scale."
    )
    add(p_body(p4_12), p4_12)

    p4_13 = (
        "Because windows extracted from the same fire overlap, window-level hypothesis tests violate "
        "independence. We therefore pooled predictions per fire, averaged scores over the 5 seeds, and ran "
        "two-sided paired Wilcoxon signed-rank tests [16] with 10,000-sample paired bootstrap 95% confidence "
        "intervals over the *N* = 25 independent test fires (Table 6; averaging seeds prior to pairing evaluates "
        "seed-averaged performance). Under uncorrected Wilcoxon tests, differences pass *p* < 0.05 against U-Net "
        "on 128×128 F1 (*p* = 0.037) and IoU (*p* = 0.040), and against Unconstrained NCA on PR-AUC at both grid "
        "sizes (*p* = 0.006 and *p* = 0.024). Applying Holm multiple-comparison correction [17] across all 12 "
        "tests yields a minimum adjusted *p*-value of 0.067, so no fire-level difference reaches statistical "
        "significance at the 0.05 threshold; fire-level evidence is accordingly treated as suggestive."
    )
    add(p_body(p4_13), p4_13)

    p4_14 = (
        "Magnitudes differ between Table 5 and Table 6 because Table 5 computes micro-averages pooled across "
        "all 107 windows while Table 6 computes macro-averages over 25 independent fires. For 128×128 PR-AUC "
        "versus U-Net, the pooled gap is +0.024 whereas the per-fire mean gap is +0.010; here the paired "
        "bootstrap 95% CI ([+0.0004, +0.022]) excludes zero while the rank-based Wilcoxon test gives *p* = 0.10, "
        "reflecting right-skew from a small number of large, multi-window fires lifting the mean above median "
        "rank differences. Similarly, against Unconstrained NCA on 128×128, pooled F1 (+0.011) and IoU "
        "(+0.007) are positive while fire-level macro differences flip sign (ΔF1 = −0.006, *p* = 0.80; "
        "ΔIoU = −0.003, *p* = 0.78), showing that FC-NCA's consistent advantage over Unconstrained NCA lies in "
        "threshold-free ranking (ΔPR-AUC = +0.016, raw *p* = 0.024) and zero fuel violations."
    )
    add(p_body(p4_14), p4_14)

    # Table 6: WSTS paired tests
    add(
        p_table_caption(
            "Table 6.",
            "WildfireSpreadTS fire-level paired significance tests (*N* = 25 independent fires; scores averaged "
            "across 5 seeds before pairing to test seed-averaged performance). Each cell lists FC-NCA minus "
            "competitor macro difference, uncorrected two-sided Wilcoxon *p*-value [16], and 10,000-sample "
            "paired bootstrap 95% CI. After Holm correction [17] across all 12 comparisons, minimum adjusted "
            "*p* = 0.067 (none < 0.05).",
        )
    )
    t6_headers = ["Grid", "Competitor", "Δ PR-AUC", "Δ F1", "Δ IoU"]
    t6_rows = [
        ["64×64", "2D U-Net", "+0.005 (*p* = 0.61)\n[−0.006, +0.019]", "+0.013 (*p* = 0.09)\n[−0.002, +0.029]", "+0.008 (*p* = 0.11)\n[−0.001, +0.017]"],
        ["64×64", "Unconstrained NCA", "+0.013 (*p* = 0.006)\n[+0.003, +0.026]", "+0.002 (*p* = 0.93)\n[−0.008, +0.014]", "+0.001 (*p* = 0.96)\n[−0.006, +0.008]"],
        ["128×128", "2D U-Net", "+0.010 (*p* = 0.10)\n[+0.0004, +0.022]", "+0.026 (*p* = 0.037)\n[+0.003, +0.049]", "+0.017 (*p* = 0.040)\n[+0.003, +0.031]"],
        ["128×128", "Unconstrained NCA", "+0.016 (*p* = 0.024)\n[+0.004, +0.029]", "−0.006 (*p* = 0.80)\n[−0.025, +0.012]", "−0.003 (*p* = 0.78)\n[−0.014, +0.007]"],
    ]
    add(
        make_table(
            t6_headers,
            t6_rows,
            [950, 1550, 2266, 2266, 2266],
            ["left", "left", "center", "center", "center"],
            font_sz=15,
            section_breaks=(2,),
        )
    )

    # Figure 4
    add(p_image("rId11", Path("paper/figures/fig4_wsts_benchmark.png"), 4))
    add(
        p_figure_caption(
            "Figure 4.",
            "WildfireSpreadTS (375 m VIIRS, 5 days) benchmark (5 seeds, mean ± std). Left and center: daily "
            "PR-AUC on 64×64 and zero-shot 128×128 tests; on 64×64 U-Net catches up on days 4–5, while on "
            "128×128 FC-NCA leads on every day. Right: re-burn false-positive rate on previously burned pixels. "
            "At 64×64, U-Net has lower recall (0.313 vs. 0.351); at 128×128, U-Net has higher recall (0.353 vs. "
            "0.321) and collapsed precision (0.147 vs. 0.218), over-predicting outside the scar, whereas "
            "FC-NCA's 40.3% re-burn rate reflects small per-step consumption learned from NDVI-proxy "
            "initialization without direct fuel supervision.",
        )
    )

    # 4.4 Interactive Workbench
    add(p_heading(2, "4.4 Interactive Workbench"))
    p4_15 = (
        "To inspect spatial error patterns and mid-rollout firebreak interventions across all three datasets, "
        "we developed a browser-based workbench (Figure 5). A FastAPI backend steps each model on the GPU and "
        "streams raw fire and fuel grids over WebSocket to a client canvas that switches directly among the "
        "synthetic, NDWS 1 km, and WildfireSpreadTS 375 m regimes. Predictions are colored against ground "
        "truth (red for true positives, blue for false positives, orange for missed active cells), overlaid "
        "with elevation contours and 4-step fire-front outlines. Users can scrub backward in time, paint "
        "firebreaks or ignitions on the map, and resume rollout from that state. Beneath the map, the "
        "*Fuel below zero* chart tracks cells with negative fuel per model across rollout steps and acts as "
        "an interactive timeline scrubber, with FC-NCA remaining on zero throughout."
    )
    add(p_body(p4_15), p4_15)

    # Figure 5
    add(p_image("rId12", Path("paper/figures/demo_workbench.png"), 5, width_emu=4600000))
    add(
        p_figure_caption(
            "Figure 5.",
            "Interactive workbench at step 24 of a 64×64 synthetic scenario (seed 42). The map colors FC-NCA "
            "against the ground-truth simulator; the right rail reports per-model IoU and negative-fuel counts, "
            "and the bottom *Fuel below zero* timeline plots negative-fuel cells per step (2D U-Net: 473, "
            "Unconstrained NCA: 162, FC-NCA: 0 cells).",
        )
    )

    # 4.5 Limitations
    add(p_heading(2, "4.5 Discussion and Limitations"))
    p4_16 = "Three limitations bound the interpretation of these results:"
    add(p_body(p4_16), p4_16)

    lim1 = (
        "**Local receptive field.** A 3×3 update rule advances at most one cell per step and cannot capture "
        "long-range ember spotting (99.65% miss rate in the synthetic spotting suite) or daily jumps beyond "
        "8 km (45.00% of NDWS test chips)."
    )
    lim2 = (
        "**Indirect fuel supervision and re-burn.** Because satellite archives lack biomass consumption labels, "
        "*u*_{0} is initialized from NDVI and supervised only through active-fire masks. Without direct fuel "
        "supervision, FC-NCA satisfies Eq. (2) through small per-step consumption that leaves burned pixels "
        "partially fueled, leading to a 40.3% multi-day re-burn false-positive rate on WildfireSpreadTS "
        "128×128 (vs. 30.6% for U-Net)."
    )
    lim3 = (
        "**Statistical power, forcing assumptions, and baseline scope.** The 2020 WildfireSpreadTS test year "
        "contains only 25 independent fires, so no fire-level difference passes Holm correction at 0.05 "
        "(min adjusted *p* = 0.067), and 5-day rollouts use observed daily gridMET meteorology (oracle weather "
        "forcing). While the synthetic step-1 deficit was verified and reduced by *p*_{*t*0} = 0.25 oversampling "
        "(0.711 → 0.809 IoU), the remaining 0.128 gap reflects cold hidden-state initialization (*c*_{0} = 0) "
        "and single-step consumption bounds. Full 4-fold leave-one-year-out evaluation and comparisons with "
        "U-TAE [8] and ConvLSTM [9] remain future work."
    )
    add(p_hanging_item("(1)", lim1), lim1)
    add(p_hanging_item("(2)", lim2), lim2)
    add(p_hanging_item("(3)", lim3), lim3)

    # 5. Conclusion
    add(p_heading(1, "5. Conclusion"))
    p5_1 = (
        "Embedding non-negative monotonic fuel depletion and local ignition gating directly inside a compact "
        "3×3 NCA update rule resolves physical inconsistencies that post-hoc corrections and soft penalties "
        "leave open. Across synthetic and satellite benchmarks, zero-shot generalization to larger grids "
        "(synthetic 256×256 and WildfireSpreadTS 128×128) stems primarily from the local, position-invariant "
        "NCA inductive bias shared by both NCAs, whereas exact 0.00% fuel violations across all three "
        "environments and 100% containment on width-2 and width-3 synthetic firebreaks come directly from the "
        "hard constraint layer. Post-hoc range clamping, monotonic clamping, and Soft-PINN ablations confirm "
        "that constraining fuel alone or penalizing violations softly cannot stop firebreak leakage while fire "
        "creation remains decoupled from fuel consumption. The per-pixel LayerNorm U-Net ablation confirms "
        "that GroupNorm drives U-Net's large cross-seed variance on 256×256, yet grid-invariant normalization "
        "still leaves a 13.4% scaling drop and 9.18% negative fuel. The primary failure modes arise from "
        "locality itself: long-range ember spotting and cloud-occluded ignitions. Future work should couple "
        "local FC-NCA dynamics with a sparse long-range attention or probabilistic spotting module placed "
        "upstream of the hard constraint layer so fuel depletion invariants continue to hold by construction."
    )
    add(p_body(p5_1), p5_1)

    # References (17 verified IEEE entries, sequential order of first citation)
    add(p_heading(1, "References"))
    refs = [
        'R. C. Rothermel, “A mathematical model for predicting fire spread in wildland fuels,” USDA Forest Service, Intermountain Forest and Range Experiment Station, Ogden, UT, USA, Res. Pap. INT-115, 1972.',
        'O. Ronneberger, P. Fischer, and T. Brox, “U-Net: Convolutional networks for biomedical image segmentation,” in *Proc. Int. Conf. Med. Image Comput. Comput.-Assist. Interv. (MICCAI)*, 2015, pp. 234–241, doi: 10.1007/978-3-319-24574-4_28.',
        'A. Mordvintsev, E. Randazzo, E. Niklasson, and M. Levin, “Growing neural cellular automata,” *Distill*, vol. 5, no. 2, Art. no. e23, 2020, doi: 10.23915/distill.00023.',
        'F. Huot, R. L. Hu, N. Goyal, T. Sankar, M. Ihme, and Y.-F. Chen, “Next day wildfire spread: A machine learning dataset to predict wildfire spreading from remote-sensing data,” *IEEE Trans. Geosci. Remote Sens.*, vol. 60, pp. 1–13, 2022, doi: 10.1109/TGRS.2022.3192974.',
        'S. Gerard, Y. Zhao, and J. Sullivan, “WildfireSpreadTS: A dataset of multi-modal time series for wildfire spread prediction,” in *Proc. Adv. Neural Inf. Process. Syst. (NeurIPS)*, Datasets and Benchmarks Track, vol. 36, 2023, pp. 74515–74529.',
        'M. A. Finney, “FARSITE: Fire Area Simulator, model development and evaluation,” USDA Forest Service, Rocky Mountain Research Station, Ogden, UT, USA, Res. Pap. RMRS-RP-4, 1998.',
        'A. Alexandridis, D. Vakalis, C. I. Siettos, and G. V. Bafas, “A cellular automata model for forest fire spread prediction: The case of the wildfire that swept through Spetses Island in 1990,” *Appl. Math. Comput.*, vol. 204, no. 1, pp. 191–201, 2008, doi: 10.1016/j.amc.2008.06.046.',
        'V. S. F. Garnot and L. Landrieu, “Panoptic segmentation of satellite image time series with convolutional temporal attention networks,” in *Proc. IEEE/CVF Int. Conf. Comput. Vis. (ICCV)*, 2021, pp. 4872–4881, doi: 10.1109/ICCV48922.2021.00483.',
        'X. Shi, Z. Chen, H. Wang, D.-Y. Yeung, W.-K. Wong, and W.-C. Woo, “Convolutional LSTM network: A machine learning approach for precipitation nowcasting,” in *Proc. Adv. Neural Inf. Process. Syst. (NeurIPS)*, vol. 28, 2015, pp. 802–810.',
        'M. Raissi, P. Perdikaris, and G. E. Karniadakis, “Physics-informed neural networks: A deep learning framework for solving forward and inverse problems involving nonlinear partial differential equations,” *J. Comput. Phys.*, vol. 378, pp. 686–707, 2019, doi: 10.1016/j.jcp.2018.10.045.',
        'T. Beucler, M. Pritchard, S. Rasp, J. Ott, P. Baldi, and P. Gentine, “Enforcing analytic constraints in neural networks emulating physical systems,” *Phys. Rev. Lett.*, vol. 126, no. 9, Art. no. 098302, 2021, doi: 10.1103/PhysRevLett.126.098302.',
        'J. Richter-Powell, Y. Lipman, and R. T. Q. Chen, “Neural conservation laws: A divergence-free perspective,” in *Proc. Adv. Neural Inf. Process. Syst. (NeurIPS)*, vol. 35, 2022, pp. 38075–38088.',
        'Y. Wu and K. He, “Group normalization,” in *Proc. Eur. Conf. Comput. Vis. (ECCV)*, 2018, pp. 3–19, doi: 10.1007/978-3-030-01261-8_1.',
        'T.-Y. Lin, P. Goyal, R. Girshick, K. He, and P. Dollár, “Focal loss for dense object detection,” in *Proc. IEEE Int. Conf. Comput. Vis. (ICCV)*, 2017, pp. 2980–2988, doi: 10.1109/ICCV.2017.324.',
        'F. Milletari, N. Navab, and S.-A. Ahmadi, “V-Net: Fully convolutional neural networks for volumetric medical image segmentation,” in *Proc. 4th Int. Conf. 3D Vis. (3DV)*, 2016, pp. 565–571, doi: 10.1109/3DV.2016.79.',
        'F. Wilcoxon, “Individual comparisons by ranking methods,” *Biometrics Bull.*, vol. 1, no. 6, pp. 80–83, 1945, doi: 10.2307/3001968.',
        'S. Holm, “A simple sequentially rejective multiple test procedure,” *Scand. J. Stat.*, vol. 6, no. 2, pp. 65–70, 1979.',
    ]
    for i, r in enumerate(refs, start=1):
        add(p_reference(i, r))

    return els, texts


def verify_prose(texts: Sequence[str], n_refs: int) -> None:
    joined = "\n".join(texts)
    low = joined.lower()
    assert "\u2014" not in joined, "Found forbidden em-dash!"
    for w in BANNED_WORDS:
        assert w not in low, f"Found banned LLM word: {w!r}"
    for art in FORBIDDEN_CODE_ARTIFACTS:
        assert art not in low, f"Found forbidden code artifact or spelling: {art!r}"
    allowed_sig = (
        "no fire-level difference reaches statistical significance",
        "paired significance tests",
        "did not reach statistical significance",
        "no test reaches statistical significance",
    )
    for m in re.finditer(r"significan\w*", low):
        ctx = joined[max(0, m.start() - 80) : min(len(joined), m.end() + 80)]
        assert any(ok in ctx.lower() for ok in allowed_sig), (
            f"Disallowed significance wording: {ctx!r}"
        )
    seen: List[int] = []
    for m in re.finditer(r"\[(\d+)\]", joined):
        num = int(m.group(1))
        assert 1 <= num <= n_refs, f"Out-of-range citation [{num}]"
        if num not in seen:
            seen.append(num)
    expected = list(range(1, n_refs + 1))
    assert seen == expected, f"Citation first-appearance order mismatch: got {seen}, expected {expected}"
    print(f"Verified sequential citations [1]..[{n_refs}], zero em-dashes, zero banned words, zero code artifacts, strict significance.", flush=True)


def verify_full_xml(doc_xml: str) -> None:
    root = ET.fromstring(doc_xml.encode("utf-8"))
    ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
    all_text = " ".join(t.text or "" for t in root.findall(".//w:t", ns))
    assert "\u2014" not in all_text, "Found forbidden em-dash in full document XML!"
    low = all_text.lower()
    for w in BANNED_WORDS:
        assert w not in low, f"Found banned LLM word in full document XML: {w!r}"
    for art in FORBIDDEN_CODE_ARTIFACTS:
        assert art not in low, f"Found forbidden code artifact in full document XML: {art!r}"
    # Verify no raw underscore outside DOIs (10.1007/..._28, 10.1007/..._1)
    non_doi = re.sub(r"doi:\s*\S+", "", all_text)
    assert "_" not in non_doi, f"Found raw underscore outside DOI in document XML: {non_doi[non_doi.find('_')-20:non_doi.find('_')+20]!r}"
    print("Verified full document XML: zero em-dashes, zero banned words, zero raw underscores outside DOIs.", flush=True)


def verify_figure_source(fig_script: Path) -> None:
    src = fig_script.read_text(encoding="utf-8")
    # Check plotted strings in DISPLAY_NAMES, set_title, suptitle, set_xlabel, set_ylabel for raw unescaped underscores outside $...$
    for lineno, line in enumerate(src.splitlines(), start=1):
        if any(k in line for k in ("suptitle", "set_title", "set_xlabel", "set_ylabel")):
            for lit in re.findall(r'"([^"]*)"', line):
                outside_math = re.sub(r"\$[^$]*\$", "", lit)
                assert "_" not in outside_math, f"Raw underscore in figure text at {fig_script}:{lineno}: {lit!r}"
    print("Verified figure generator script: zero raw underscores outside mathtext in titles/labels.", flush=True)


def main() -> None:
    template_docx = Path("paper/fc_nca_rapor.docx")
    out_docx = Path("paper/fc_nca_paper.docx")
    assert template_docx.exists(), f"OOXML template missing: {template_docx}"

    verify_figure_source(Path("src/experiments/make_paper_figures.py"))
    elements, plain_texts = build_body_elements()
    verify_prose(plain_texts, n_refs=17)

    new_doc_xml = DOC_OPEN + "".join(elements) + DOC_CLOSE
    verify_full_xml(new_doc_xml)

    media_map = {
        "word/media/image1.png": Path("paper/figures/fig1_clamp_ablation.png").read_bytes(),
        "word/media/image2.png": Path("paper/figures/fig2_step1_diagnosis.png").read_bytes(),
        "word/media/image3.png": Path("paper/figures/fig3_ndws_benchmark.png").read_bytes(),
        "word/media/image4.png": Path("paper/figures/fig4_wsts_benchmark.png").read_bytes(),
        "word/media/image5.png": Path("paper/figures/demo_workbench.png").read_bytes(),
    }

    with zipfile.ZipFile(template_docx, "r") as zin:
        entries = [(item.filename, zin.read(item.filename)) for item in zin.infolist()]

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zout:
        for name, data in entries:
            if name == "word/document.xml":
                zout.writestr(name, new_doc_xml.encode("utf-8"))
            elif name == "docProps/core.xml":
                zout.writestr(name, CORE_XML.encode("utf-8"))
            elif name in media_map:
                zout.writestr(name, media_map[name])
            else:
                zout.writestr(name, data)

    tmp_path = out_docx.with_suffix(".docx.tmp")
    tmp_path.write_bytes(buf.getvalue())
    with zipfile.ZipFile(tmp_path, "r") as zchk:
        bad = zchk.testzip()
        assert bad is None, f"Corrupt zip entry: {bad}"
    tmp_path.replace(out_docx)
    print(f"Successfully built {out_docx} ({out_docx.stat().st_size:,} bytes)", flush=True)


if __name__ == "__main__":
    main()
