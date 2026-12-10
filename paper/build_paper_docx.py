"""Build the publication-grade English manuscript paper/fc_nca_paper.docx
integrating all Phase A, Round 1, and Round 2 verified experimental results,
300-DPI unified-palette English figures, and Appendices A-C.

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
    "<dc:title>Wildfire Spread Prediction with Fuel-Constrained Neural Cellular Automata (FC-NCA)</dc:title>"
    "<dc:creator>Mehmet Arda Hakbilen</dc:creator>"
    "<cp:revision>4</cp:revision>"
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

FORBIDDEN_ARTIFACTS = (
    "out_0",
    "out_1",
    "selection_seed",
    "spotting_rate",
    "p_t0",
    "u_t",
    "totalling",
    "fuel-conserving",
    "soft-pinn",
    "exact-parameter",
    "100% invariant",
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


def p_omml_eq(omml_inner: str, eq_label: str | int, *, keep_next: bool = False, prefix_text: str = "") -> str:
    kn = "<w:keepNext/>" if keep_next else ""
    prefix_xml = f'<w:r><w:t xml:space="preserve">{escape(prefix_text)}</w:t></w:r>' if prefix_text else ""
    return (
        f'<w:p><w:pPr>{kn}<w:tabs><w:tab w:val="center" w:pos="4649"/>'
        '<w:tab w:val="right" w:pos="9298"/></w:tabs>'
        '<w:spacing w:before="60" w:after="100"/></w:pPr>'
        "<w:r><w:tab/></w:r>"
        f"{prefix_xml}"
        f"<m:oMath>{omml_inner}</m:oMath>"
        f'<w:r><w:tab/><w:t xml:space="preserve">({eq_label})</w:t></w:r></w:p>'
    )


def m_r(t: str) -> str:
    return f'<m:r><m:t xml:space="preserve">{escape(t)}</m:t></m:r>'


def m_op(t: str) -> str:
    return f'<m:r><m:rPr><m:sty m:val="p"/></m:rPr><m:t xml:space="preserve">{escape(t)}</m:t></m:r>'


def m_sub(base: str, sub: str, *, base_plain: bool = False, sub_plain: bool = False) -> str:
    b_xml = m_op(base) if base_plain else m_r(base)
    s_xml = m_op(sub) if sub_plain else m_r(sub)
    return f"<m:sSub><m:sSubPr/><m:e>{b_xml}</m:e><m:sub>{s_xml}</m:sub></m:sSub>"


def m_sub_sup(base: str, sub: str, sup: str, *, base_plain: bool = False, sub_plain: bool = False, sup_plain: bool = False) -> str:
    b_xml = m_op(base) if base_plain else m_r(base)
    s_xml = m_op(sub) if sub_plain else m_r(sub)
    p_xml = m_op(sup) if sup_plain else m_r(sup)
    return f"<m:sSubSup><m:sSubSupPr/><m:e>{b_xml}</m:e><m:sub>{s_xml}</m:sub><m:sup>{p_xml}</m:sup></m:sSubSup>"


def m_frac(num_xml: str, den_xml: str) -> str:
    return f"<m:f><m:fPr/><m:num>{num_xml}</m:num><m:den>{den_xml}</m:den></m:f>"


def make_core_equations() -> List[str]:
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


def m_nor(t: str) -> str:
    return f'<m:r><m:rPr><m:nor/><m:sty m:val="p"/></m:rPr><m:t xml:space="preserve">{escape(t)}</m:t></m:r>'


def m_sum(sub_xml: str, sup_xml: str, body_xml: str) -> str:
    return (
        '<m:nary><m:naryPr><m:chr m:val="∑"/><m:limLoc m:val="subSup"/></m:naryPr>'
        f"<m:sub>{sub_xml}</m:sub><m:sup>{sup_xml}</m:sup><m:e>{body_xml}</m:e></m:nary>"
    )


def make_reburn_equation() -> str:
    s_d = m_sub("𝒮", "d")
    inner_sum = m_sum(
        m_r("x ∈ ") + s_d,
        "",
        m_op("𝕀") + m_r("(") + m_sub("p", "d") + m_r("(x) ≥ ") + m_sub("θ", "val", sub_plain=True) + m_r(")"),
    )
    num = m_sum(m_r("d = 1"), m_r("T"), inner_sum)
    den = m_sum(m_r("d = 1"), m_r("T"), m_r("|") + s_d + m_r("|"))
    eq = m_r("= 100 ⋅ ") + m_frac(num, den)
    return p_omml_eq(eq, 4, prefix_text="Re-burn FP (%) ")


def make_appendix_a_equations() -> Tuple[List[str], List[str]]:
    # Main simulator equations (A1)-(A4)
    a1 = (
        m_sub("ϕ", "wind", sub_plain=True)
        + m_r("(i, j) = ")
        + m_op("exp")
        + m_r("(")
        + m_sub("c", "w")
        + m_r("(")
        + m_sub("w", "x")
        + m_sub("û", "x")
        + m_r(" + ")
        + m_sub("w", "y")
        + m_sub("û", "y")
        + m_r(")),\u2003")
        + m_sub("ϕ", "slope", sub_plain=True)
        + m_r("(i, j) = 1 + 12")
        + m_sub("c", "s")
        + m_op("max")
        + m_r("(0, ")
        + m_frac(m_sub("z", "i") + m_r(" − ") + m_sub("z", "j"), m_sub("d", "ij"))
        + m_r(")")
    )
    a2 = (
        m_sub("q", "t")
        + m_r("(i) = ")
        + m_frac(m_sub("r", "0", sub_plain=True), m_sub("Z", "d"))
        + m_op("exp")
        + m_r("(−")
        + m_sub("c", "h")
        + m_sub("h", "i")
        + m_r(") ")
        + "<m:nary><m:naryPr><m:chr m:val=\"∑\"/><m:limLoc m:val=\"subSup\"/></m:naryPr>"
        + f"<m:sub>{m_r('j ∈ ')}{m_sub('𝒩', '8', sub_plain=True)}{m_r('(i)')}</m:sub><m:sup/>"
        + f"<m:e>{m_frac(m_op('1'), m_sub('d', 'ij'))}{m_sub('ϕ', 'wind', sub_plain=True)}{m_r('(i,j)')}{m_sub('ϕ', 'slope', sub_plain=True)}{m_r('(i,j)')}{m_sub('f', 't')}{m_r('(j)')}</m:e></m:nary>"
    )
    a3 = (
        m_sub_sup("m", "t", "sim", sup_plain=True)
        + m_r(" = ")
        + m_op("𝕀")
        + m_r("(")
        + m_sub("max", "𝒩₃", base_plain=True, sub_plain=True)
        + m_r(" ")
        + m_sub("f", "t")
        + m_r(" > ")
        + m_sub("τ", "sim", sub_plain=True)
        + m_r("),\u2003")
        + m_sub("D", "t")
        + m_r(" = ")
        + m_op("max")
        + m_r("(0, ")
        + m_sub_sup("m", "t", "sim", sup_plain=True)
        + m_r("(")
        + m_sub("α", "heat", sub_plain=True)
        + m_sub("f", "t")
        + m_r(" + ")
        + m_sub("q", "t")
        + m_r(") − ")
        + m_sub("θ", "ign", sub_plain=True)
        + m_r(")")
    )
    a4 = (
        m_op("Δ")
        + m_sub("u", "t")
        + m_r(" = ")
        + m_op("min")
        + m_r("(")
        + m_sub("u", "t")
        + m_r(", ")
        + m_sub_sup("m", "t", "sim", sup_plain=True)
        + m_r("(1 − ")
        + m_op("exp")
        + m_r("(−6")
        + m_sub("k", "b")
        + m_sub("D", "t")
        + m_r("))")
        + m_sub("u", "t")
        + m_r(")")
    )
    a5 = (
        m_sub_sup("u", "t+1", "base", sup_plain=True)
        + m_r(" = ")
        + m_sub("u", "t")
        + m_r(" − ")
        + m_op("Δ")
        + m_sub("u", "t")
        + m_r(",\u2003\u2003")
        + m_sub_sup("f", "t+1", "base", sup_plain=True)
        + m_r(" = ")
        + m_op("clamp")
        + m_r("((1 − ")
        + m_sub("δ", "sim", sub_plain=True)
        + m_r(")")
        + m_sub("f", "t")
        + m_r(" + ")
        + m_op("Δ")
        + m_sub("u", "t")
        + m_r(", 0, 1)")
    )

    # Misspecified simulator perturbation equations (A6)-(A7)
    a6 = (
        m_sub("u", "t+1")
        + m_r(" = ")
        + m_op("clamp")
        + m_r("(")
        + m_sub_sup("u", "t+1", "base", sup_plain=True)
        + m_r(" + ")
        + m_sub("ρ", "rec", sub_plain=True)
        + m_sub("𝒮", "t")
        + m_op("max")
        + m_r("(0, ")
        + m_sub("u", "rec", sub_plain=True)
        + m_r(" − ")
        + m_sub_sup("u", "t+1", "base", sup_plain=True)
        + m_r("), 0, 1)")
    )
    a7 = (
        m_sub("f", "t+1")
        + m_r(" = ")
        + m_op("clamp")
        + m_r("(")
        + m_sub_sup("f", "t+1", "base", sup_plain=True)
        + m_r(" + ")
        + m_sub("ρ", "smold", sub_plain=True)
        + m_sub("𝒵", "t")
        + m_op("max")
        + m_r("(0, ‖w‖ − ")
        + m_sub("w", "min", sub_plain=True)
        + m_r(")(1 − h)")
        + m_sub("u", "t+1")
        + m_r(", 0, 1)")
    )
    main_eqs = [
        p_omml_eq(a1, "A1", keep_next=True),
        p_omml_eq(a2, "A2", keep_next=True),
        p_omml_eq(a3, "A3", keep_next=True),
        p_omml_eq(a4, "A4", keep_next=True),
        p_omml_eq(a5, "A5"),
    ]
    mis_eqs = [
        p_omml_eq(a6, "A6", keep_next=True),
        p_omml_eq(a7, "A7"),
    ]
    return main_eqs, mis_eqs


def make_table(
    headers: Sequence[str],
    rows: Sequence[Sequence[str]],
    col_widths: Sequence[int],
    alignments: Sequence[str],
    *,
    font_sz: int = 16,
    section_breaks: Sequence[int] = (),
    keep_together: bool = True,
    cell_pad_lr: int = 56,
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
            f'<w:tcMar><w:top w:w="38" w:type="dxa"/><w:left w:w="{cell_pad_lr}" w:type="dxa"/>'
            f'<w:bottom w:w="38" w:type="dxa"/><w:right w:w="{cell_pad_lr}" w:type="dxa"/></w:tcMar>'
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

    # =========================================================================
    # Title Block & Abstract
    # =========================================================================
    add(p_title("Wildfire Spread Prediction with Fuel-Constrained Neural Cellular Automata (FC-NCA)"))
    add(p_center("Mehmet Arda Hakbilen", sz=23))
    add(p_center("Department of Software Engineering, Ankara University", sz=21, italic=True))
    add(p_center("[YOUR_ACADEMIC_EMAIL]", sz=19, before=20, after=40))
    add(p_center("December 2026 (Preview Draft)", sz=20, before=40, after=240))

    add(p_center("Abstract", sz=22, bold=True, after=100))
    abs_txt = (
        "Deep learning models for wildfire spread achieve strong short-horizon accuracy, yet their predictions "
        "carry no physical guarantees: during autoregressive rollouts, fuel can drop below zero or regrow "
        "without source, and accuracy degrades on grids larger than those seen during training. We propose a "
        "Fuel-Constrained Neural Cellular Automaton (FC-NCA) with 15,048 to 21,192 parameters in which each "
        "cell reads only its 3×3 neighborhood and passes its outputs through a three-step hard monotonic "
        "fuel-depletion and local-ignition layer. Across multiple seeds, we evaluate FC-NCA against a "
        "parameter-matched Unconstrained NCA, Soft-Penalty regularization, and full-grid, sliding-window "
        "Tiled, and Per-Pixel LayerNorm 2D U-Nets across a controlled physical simulator and two satellite "
        "benchmarks: Next Day Wildfire Spread (NDWS; 1 km, single-day) and WildfireSpreadTS (375 m, 5-day). "
        "On the clean simulator, FC-NCA matches Unconstrained NCA in-domain (0.841 Intersection over Union, "
        "IoU), eliminates fuel violations, contains 100% of width-2 and width-3 firebreaks (and 100% across "
        "widths 1–3 when tuned to ignition gate *τ* = 10^{−2}, where post-hoc monotonic clamping and "
        "Soft-Penalty baselines still leak), and outperforms both full-grid (0.637) and Tiled (0.655) "
        "GroupNorm 2D U-Nets on 256×256 zero-shot scaling (0.836 IoU, driven primarily by the local NCA "
        "inductive bias shared with Unconstrained NCA's 0.809). On NDWS, FC-NCA trails 2D U-Net across "
        "subsets (0.246 vs. 0.269 Area Under the Precision-Recall Curve, PR-AUC, at *K* = 8 substeps, "
        "narrowing to 0.259 at *K* = 32). On WildfireSpreadTS 128×128 zero-shot rollouts, FC-NCA exceeds "
        "full-grid (0.147), Tiled (0.130), and Per-Pixel LayerNorm (0.091) 2D U-Nets in pooled PR-AUC "
        "(0.171 baseline; 0.177 with burned-pixel weak fuel supervision, which also cuts multi-day re-burn "
        "false positives from 40.3% to 28.1%). Exact 0.00% fuel violations on satellite data serve as a "
        "structural sanity check and operational counterfactual guarantee rather than a direct accuracy "
        "driver. Two clear boundaries govern these results: under synthetic model misspecification (7.32% "
        "ground-truth fuel recovery and smoldering), hard constraints cap FC-NCA at 0.506 IoU versus 0.656 "
        "for Unconstrained NCA, and fire-level differences against GroupNorm 2D U-Net and Unconstrained NCA "
        "on WildfireSpreadTS (*N* = 25 fires) remain suggestive after Holm correction (*p* > 0.05)."
    )
    add(p_abstract(abs_txt), abs_txt)
    kw_txt = (
        "Wildfire spread prediction, Neural Cellular Automata, physics-constrained deep learning, "
        "monotonic fuel depletion, remote sensing."
    )
    add(p_keywords(kw_txt), kw_txt)

    # =========================================================================
    # 1. Introduction
    # =========================================================================
    add(p_heading(1, "1. Introduction"))
    p1_1 = (
        "Surface wildfire spread is a local physical process. A cell ignites from heat transferred by burning "
        "neighbors, and the spread rate depends nonlinearly on wind direction, terrain slope, fuel load, and "
        "fuel moisture [1]: a front advancing downwind and upslope travels several times faster than one "
        "burning against the wind across identical fuel. Error accumulation over multi-step rollouts is the "
        "primary modeling obstacle. To forecast hours or days ahead, a model feeds its own prediction back "
        "as input, so small single-step errors compound into the initial condition of every subsequent step "
        "and can grow over 30 steps into spurious burning across large portions of the map."
    )
    add(p_body(p1_1), p1_1)

    p1_2 = (
        "Convolutional architectures widely used in this domain, such as 2D U-Net [2], exhibit two structural "
        "limitations. First, their outputs obey no physical constraints. While minimizing pixel-wise training "
        "loss, a network regressing fire intensity and remaining fuel can drive fuel below zero or regenerate "
        "fuel inside burned scars; larger parameter counts (over 266,000 in 2D U-Net) do not prevent these "
        "violations. Second, encoder-decoder architectures and spatial normalization layers implicitly adapt "
        "to the training grid dimensions. When a model trained on 64×64 chips is evaluated on 128×128 or "
        "256×256 domains, accuracy degrades sharply, and operational workarounds such as sliding-window "
        "tiling introduce seam attenuation and out-of-distribution empty-tile statistics."
    )
    add(p_body(p1_2), p1_2)

    p1_3 = (
        "We test whether embedding non-negative monotonic fuel depletion and local ignition gating directly "
        "inside a compact 3×3 Neural Cellular Automaton (NCA) update rule eliminates physical violations and "
        "preserves accuracy across unseen grid sizes while remaining competitive with larger convolutional "
        "models. Our main findings and artifacts are threefold:"
    )
    add(p_body(p1_3), p1_3)

    c_1 = (
        "**Hard local fuel-depletion architecture and counterfactual containment.** FC-NCA pairs the 3×3 "
        "local perception of Neural Cellular Automata [3] with a three-step constraint layer that enforces "
        "zero negative fuel, zero fuel regrowth, and zero spontaneous ignition regardless of learned weights. "
        "With ignition gate *τ* = 10^{−2}, FC-NCA achieves 100% containment across width-1, width-2, and "
        "width-3 firebreaks, whereas post-hoc monotonic clamping and Soft-Penalty baselines still leak because "
        "their fire updates remain decoupled from fuel consumption."
    )
    c_2 = (
        "**Empirical separation of local scaling, reach limits, and model misspecification.** Across a "
        "controlled simulator, NDWS [4], and WildfireSpreadTS [5], we show that zero-shot grid-size transfer "
        "comes primarily from the local NCA inductive bias (outperforming full-grid, sliding-window Tiled, "
        "and Per-Pixel LayerNorm 2D U-Nets), that expanding NDWS substeps from *K* = 8 to *K* = 32 closes "
        "over half of the PR-AUC gap on reachable jumps without removing the local-gating limit, and that "
        "hard constraints impose a −0.150 IoU ceiling when true physics violate monotonicity."
    )
    c_3 = (
        "**Burned-pixel weak fuel supervision and open evaluation artifacts.** On WildfireSpreadTS, adding "
        "an auxiliary fuel-depletion penalty strictly over observed training fire history cuts FC-NCA's "
        "128×128 multi-day re-burn false-positive rate from 40.3% to 28.1% (below full-grid 2D U-Net's "
        "30.6%) while lifting pooled PR-AUC from 0.171 to 0.177. All code, pinned dataset manifests, "
        "deterministic simulators, and an interactive inspection workbench are released for reproducibility."
    )
    add(p_hanging_item("(1)", c_1), c_1)
    add(p_hanging_item("(2)", c_2), c_2)
    add(p_hanging_item("(3)", c_3), c_3)

    # =========================================================================
    # 2. Related Work
    # =========================================================================
    add(p_heading(1, "2. Related Work"))
    p2_1 = (
        "Classical wildfire spread modeling builds on semi-empirical physics. Rothermel [1] formulated "
        "surface spread rate as a function of fuel load, moisture, wind, and slope, and FARSITE [6] embedded "
        "that formulation into a Huygens-principle fire-front simulator widely used in operational planning. "
        "Cellular automata represent the same local dynamics on discrete grids: Alexandridis et al. [7] "
        "reproduced the 1990 Spetses Island wildfire by conditioning neighbor-to-neighbor ignition "
        "probabilities on wind, slope, and vegetation. To accelerate physical simulators, Hodges and "
        "Lattimer [8] trained convolutional neural networks directly as fast surrogates of Rothermel-based "
        "wildland fire spread. Classical and surrogate approaches either require manual calibration of local "
        "parameters or omit structural fuel-depletion guarantees once transferred to noisy observations. Our "
        "validation-calibrated Rule-Based CA represents the classical heuristic family."
    )
    add(p_body(p2_1), p2_1)

    p2_2 = (
        "Satellite archives recast wildfire forecasting as image-to-image prediction. Huot et al. [4] "
        "introduced NDWS, pairing daily US active-fire masks at 1 km resolution with topography, meteorology, "
        "and vegetation channels. Gerard et al. [5] released WildfireSpreadTS, a 375 m Visible Infrared "
        "Imaging Radiometer Suite (VIIRS) multi-day benchmark evaluated with 2D U-Net [2] alongside "
        "spatiotemporal architectures including the temporal-attention U-TAE [9] and ConvLSTM [10]. Existing "
        "satellite benchmarks score fire-mask overlap and do not test internal fuel consistency, mid-rollout "
        "firebreak interventions, or zero-shot transfer to larger grids."
    )
    add(p_body(p2_2), p2_2)

    p2_3 = (
        "Neural Cellular Automata [3] apply one shared small network to every cell using only its local "
        "neighborhood, yielding position-invariant rules that transfer across grid sizes. Recent work "
        "extends NCAs to physical spatiotemporal dynamics and partial differential equations (PDEs): "
        "Richardson et al. [11] learned reaction-diffusion and spatiotemporal biological patterns with NCAs, "
        "and Pajouheshgar et al. [12] discovered explicit governing PDEs from NCA update rules. In "
        "physics-guided machine learning, physics-informed neural networks (PINNs) [13] penalize PDE "
        "residuals in the training loss, including recent wildfire parameter-learning formulations [14]; "
        "because penalties are soft, they reduce violations without guaranteeing adherence after training or "
        "under out-of-distribution interventions. Hard-constrained neural architectures address this gap "
        "directly: Beucler et al. [15] projected outputs onto exact mass and energy constraints, Donti "
        "et al. [16] enforced hard equality and inequality constraints via differentiable completion and "
        "correction (DC3), Richter-Powell et al. [17] parameterized divergence-free neural conservation "
        "laws, and Hansen et al. [18] projected predictive distributions onto conservation laws via "
        "ProbConserv. FC-NCA brings hard inequality and monotonicity constraints into a compact 3×3 NCA "
        "update rule, coupling fire creation directly to non-negative fuel depletion at every step."
    )
    add(p_body(p2_3), p2_3)

    # =========================================================================
    # 3. Methodology
    # =========================================================================
    add(p_heading(1, "3. Methodology"))
    add(p_heading(2, "3.1 State Representation and Local Perception"))
    p3_1 = (
        "Each cell (*i*, *j*) on the 2D grid holds two physical channels, active fire intensity "
        "*f*_{*t*} ∈ [0, 1] and remaining fuel *u*_{*t*} ∈ [0, 1] (with *u*_{0} ∈ [0, 1]), alongside six "
        "learned hidden channels *c*_{*t*}. The hidden state starts at *c*_{0} = 0 and updates via the "
        "contractive rule *c*_{*t*+1} = 0.7*c*_{*t*} + 0.3 tanh(Δ*c*_{*t*}), where Δ*c*_{*t*} is the MLP "
        "hidden-state output. Because *c*_{0} ∈ (−1, 1), this convex combination keeps *c*_{*t*} strictly "
        "within (−1, 1) over arbitrary rollout horizons. Each cell also reads immutable environmental forcing "
        "channels: 4 channels on the synthetic simulator (elevation, two wind components, fuel moisture); 11 "
        "channels on NDWS (elevation, wind components, specific humidity, energy release component ERC, "
        "drought index PDSI, minimum and maximum temperature, precipitation, population, and day-*t* validity "
        "mask); and 16 channels on WildfireSpreadTS (7 static terrain and land-cover channels plus 9 "
        "daily-varying meteorology and validity channels)."
    )
    add(p_body(p3_1), p3_1)

    p3_2 = (
        "Every cell perceives its 3×3 neighborhood through four fixed depthwise kernels per state channel "
        "(identity, Sobel-*x*/8, Sobel-*y*/8, and Laplacian/8). To avoid spurious boundary gradients, static "
        "forcing and fuel channels use *replicate* padding, whereas fire and hidden channels use constant "
        "zero (0.0) padding matching an external no-fire boundary. The resulting perception vector (48 "
        "channels on synthetic, 76 on NDWS, and 96 on WildfireSpreadTS) feeds a shared 1×1 convolutional MLP "
        "with widths *C*_{perc} → 128 → 64 → 8 and SiLU activations, giving 15,048 (synthetic), 18,632 "
        "(NDWS), or 21,192 (WildfireSpreadTS) trainable parameters."
    )
    add(p_body(p3_2), p3_2)

    add(p_heading(2, "3.2 Hard Physical Constraint Layer"))
    p3_3 = (
        "Let *z*_{0} and *z*_{1} denote the first two scalar logits of the MLP output head. Passing them "
        "through sigmoid activations yields a burn fraction *r*_{*t*} = σ(*z*_{0}) ∈ (0, 1) and a fire decay "
        "coefficient *δ*_{*t*} = σ(*z*_{1}) ∈ (0, 1). Rather than adding unconstrained increments directly "
        "to the state, FC-NCA applies a three-step hard constraint layer cell-wise at every (*i*, *j*):"
    )
    add(p_body(p3_3), p3_3)

    for eq_xml in make_core_equations():
        add(eq_xml)

    p3_4 = (
        "Here *τ* = 10^{−4} by default (ablated up to *τ* = 0.15 in Section 4.1.2), 𝒩_{3×3}(*i*, *j*) is "
        "the 3×3 Moore neighborhood including cell (*i*, *j*), and 𝕀(·) is the indicator function; all "
        "variables in Eqs. (2) and (3) are indexed cell-wise at (*i*, *j*). Because Eq. (1) is discontinuous, "
        "*m*_{*t*} acts as a detached binary gate (*stop-gradient*): gradients flow through *r*_{*t*}, "
        "*u*_{*t*}, *δ*_{*t*}, and *f*_{*t*} wherever *m*_{*t*} = 1 and are zeroed where *m*_{*t*} = 0. "
        "Eqs. (1)–(3) do not conserve the sum *u*_{*t*} + *f*_{*t*} (fire dissipates via "
        "*δ*_{*t*}*f*_{*t*} and is upper-clipped at 1); instead, they enforce three hard fuel constraints "
        "regardless of learned weights: (i) given *u*_{0} ∈ [0, 1] and *m*_{*t*}, *r*_{*t*} ∈ [0, 1], "
        "consumed fuel satisfies Δ*u*_{*t*} ≤ *u*_{*t*}, guaranteeing *u*_{*t*+1} ≥ 0; (ii) since "
        "Δ*u*_{*t*} ≥ 0, remaining fuel is monotonically non-increasing (*u*_{*t*+1} ≤ *u*_{*t*}); and "
        "(iii) any cell without active fire above *τ* in its 3×3 neighborhood has *m*_{*t*} = 0, preventing "
        "spontaneous ignition and fuel loss."
    )
    add(p_body(p3_4), p3_4)

    p3_5 = (
        "Our primary ablation, Unconstrained NCA, shares the identical perception bank, padding, MLP "
        "architecture, and parameter count, removing only Eqs. (1)–(3). Its first two raw outputs act as "
        "additive increments: *f*_{*t*+1} = clamp(*f*_{*t*} + *δf*_{*t*}, 0, 1) and "
        "*u*_{*t*+1} = *u*_{*t*} + *δu*_{*t*}, where *δu*_{*t*} is an unconstrained signed update distinct "
        "from burned fuel Δ*u*_{*t*} in Eq. (2). Any behavioral difference between FC-NCA and Unconstrained "
        "NCA isolates the hard constraint layer."
    )
    add(p_body(p3_5), p3_5)

    add(p_heading(2, "3.3 Baselines, Training Setup, and Code Availability"))
    p3_6 = (
        "We compare FC-NCA against four core baselines and targeted ablations. Persistence repeats the "
        "initial fire mask unchanged. Rule-Based CA (synthetic only) tunes six parameters of a hand-crafted "
        "local heuristic via grid plus coordinate search strictly on the validation split. Unconstrained NCA "
        "is the parameter-matched ablation above; we also train a Soft-Penalty variant adding the inequality "
        "penalty *λ*_{phys} · (mean(ReLU(−*u*)) + mean(ReLU(*u*_{*t*+1} − *u*_{*t*}))) with "
        "*λ*_{phys} = 1.0 to the synthetic training loss (distinguished from PDE-residual PINNs [13] because "
        "it penalizes monotonicity inequalities directly). The 2D U-Net [2] is a compact two-level "
        "encoder-decoder with bottleneck (widths 24 → 48 → 96 → 48 → 24), double 3×3 convolutions "
        "(padding = 1), GroupNorm(8) [19], SiLU activations, and bilinear upsampling, totaling 266,690 "
        "(synthetic), 268,177 (NDWS), or 269,257 (WildfireSpreadTS) parameters. This compact U-Net fits "
        "5-day autoregressive BPTT inside our 8 GB GPU budget; comparisons against larger spatiotemporal "
        "architectures such as U-TAE [9] and ConvLSTM [10] are left to future work. To isolate spatial "
        "scaling mechanisms on both synthetic and WildfireSpreadTS benchmarks, we evaluate two additional "
        "U-Net baselines: (a) a sliding-window Tiled 2D U-Net that runs the 64×64-trained GroupNorm U-Net on "
        "overlapping 64×64 tiles (stride 32) at every autoregressive step and blends tiles with a "
        "cell-centered Hann (cosine) window (plus uniform averaging in Appendix B); and (b) a "
        "parameter-matched Per-Pixel LayerNorm 2D U-Net normalizing across *C* independently at each "
        "(*h*, *w*) so normalization is exactly invariant to (*H*, *W*)."
    )
    add(p_body(p3_6), p3_6)

    p3_7 = (
        "Synthetic models train with multi-step backpropagation through time (BPTT), increasing the rollout "
        "horizon from 4 to 8 and 16 steps at epochs 0, 20, and 45. The synthetic loss sums Focal-BCE [20], "
        "squared-denominator Soft Dice [21], and remaining-fuel MSE. Because satellite archives lack "
        "ground-truth fuel consumption labels, satellite models train with masked Focal-BCE [20] and Soft "
        "Dice [21], excluding cloudy or missing (NaN or −1) pixels from both loss and metrics. On "
        "WildfireSpreadTS, we also test a zero-leakage burned-pixel weak fuel depletion term, "
        "*λ*_{dep} · mean(*u*_{*d*} | *x* ∈ 𝒮_{*d*}), where 𝒮_{*d*} contains pixels confirmed active on an "
        "earlier training day (0 to *d*) and confirmed inactive on day *d* + 1 (valid mask only; no test "
        "targets are accessed during rollout). All runs execute on a single 8 GB RTX 5060 Laptop GPU using "
        "AdamW (weight decay 10^{−4}), CosineAnnealingLR (*η*_{min} = 10^{−4}), gradient clipping at 1.0, "
        "and bfloat16 mixed precision (Table 1). Note an architectural temporal-memory asymmetry on "
        "WildfireSpreadTS: both NCAs propagate six continuous hidden channels *c*_{*t*} across all 5 days, "
        "whereas autoregressive 2D U-Net is Markovian across days (carrying no hidden state between daily "
        "passes); benchmarking against recurrent encoder-decoders such as ConvLSTM [10] remains future work."
    )
    add(p_body(p3_7), p3_7)

    p3_avail = (
        "**Code and data availability.** The full PyTorch codebase, pinned 125-fire WildfireSpreadTS manifest "
        "(selection seed 2024), deterministic synthetic and misspecified simulator scripts, unit tests (57 "
        "offline tests), and reproducible evaluation pipelines are publicly maintained in the project "
        "repository. An interactive FastAPI and WebSocket browser workbench supporting live firebreak "
        "interventions across all three benchmarks is documented in Appendix C."
    )
    add(p_body(p3_avail), p3_avail)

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
        ["Horizon / Substeps", "BPTT 4 → 8 → 16; test 32 steps", "Single-day; *K* ∈ {8, 16, 32}", "5-day AR; NCA *K* = 6/day (30)"],
        ["Loss weights", "Focal-BCE(1, *γ* = 2, *w*_{+} = 3)\n+ Dice(1) + Fuel MSE(2)", "Masked Focal-BCE(1, *γ* = 2, *w*_{+} = 6)\n+ Masked Dice(1)", "Masked Focal-BCE(1, *γ* = 2, *w*_{+} = 5)\n+ Masked Dice(1) [+ *λ*_{dep} = 1.0]"],
        ["Forcing protocol", "Static 4-channel fields", "Day-*t* channels held constant\nacross *K* internal substeps", "Observed daily gridMET (oracle);\nheld constant across *K* = 6/day"],
    ]
    add(make_table(t1_headers, t1_rows, [2120, 2380, 2380, 2418], ["left", "left", "left", "left"], font_sz=15))

    add(p_heading(2, "3.4 Datasets, Evaluation Protocol, and Metrics"))
    p3_metrics = (
        "Active fire pixels typically occupy less than 10% of a grid, so a trivial all-zero predictor exceeds "
        "90% pixel accuracy. We omit pixel accuracy and report active-fire Intersection over Union (IoU), "
        "F1, threshold-independent Area Under the Precision-Recall Curve (PR-AUC), and precision/recall. "
        "Threshold selection matches each domain's physics: synthetic rollouts predict continuous fire "
        "intensity *f*_{*t*} ∈ [0, 1] and are evaluated at the fixed 0.15 active-fire cutoff matching the "
        "simulator's active-front regime, whereas satellite datasets provide binary fire detections and "
        "therefore tune the decision threshold *θ*_{val} per model and seed strictly on the validation split "
        "to maximize F1. Physical fuel consistency is measured by the negative fuel rate (cells with "
        "*u* < −10^{−3}) and the fuel increase rate (cell-steps with *u*_{*t*+1} > *u*_{*t*} + 10^{−3}), "
        "using *ε* = 10^{−3} to exclude sub-10^{−3} floating-point rounding. On multi-day WildfireSpreadTS "
        "rollouts, we also measure false re-ignition on previously burned-out scars via the Re-burn "
        "false-positive rate (Re-burn FP):"
    )
    add(p_body(p3_metrics), p3_metrics)
    add(make_reburn_equation())
    p3_rb_def = (
        "where 𝒮_{*d*} denotes the set of valid pixels on forecast day *d* ∈ {1, …, *T*} that were active "
        "in ground truth on at least one earlier day (0 to *d* − 1) and are confirmed inactive on day *d*, "
        "and *p*_{*d*}(*x*) is the predicted fire probability."
    )
    add(p_body(p3_rb_def), p3_rb_def)

    p3_8 = (
        "**Synthetic simulators.** For controlled experiments, we implemented a vectorized, deterministic 2D "
        "Rothermel-inspired [1] simulator (exact equations in Appendix A) in which directional heat flux "
        "scales with wind alignment and upslope gradient, attenuates with moisture, and converts burned fuel "
        "directly into fire intensity. Elevation, wind, moisture, and fuel fields use fixed pixel-space "
        "wavelengths so 64×64 and 256×256 maps share identical per-cell statistics, isolating grid-size "
        "change from distribution shift. Models train on 256 episodes (64×64), validate on 40 episodes, and "
        "test on 48 episodes (seed offset 9000) over 32-step rollouts; zero-shot scaling uses 16 episodes "
        "at 256×256. Reported 32-step synthetic IoU is pooled micro-IoU over all episodes, steps, and pixels. "
        "To quantify the accuracy cost of hard constraints when physical assumptions break, we also build a "
        "strictly Markovian misspecified simulator (Appendix A) that adds post-burn duff/litter fuel "
        "availability recovery (7.32% ground-truth cell-steps with fuel increase) and dry-wind sub-surface "
        "smoldering flare-ups inside burned scars (0.0 unburned spontaneous ignitions). All synthetic neural "
        "models train across 3 seeds (42, 43, 44) and are reported as mean ± std."
    )
    add(p_body(p3_8), p3_8)

    p3_9 = (
        "**NDWS (1 km, single-day).** NDWS [4] provides 1 km 64×64 satellite chips of US wildfires across "
        "the official split (14,979 train, 1,877 validation, 1,689 test), with cloud and missing pixels (−1) "
        "excluded from loss and metrics and initial fuel *u*_{0} set to scaled Normalized Difference "
        "Vegetation Index (NDVI). Because a 3×3 Moore-neighborhood rule advances at most 1 cell per step "
        "in Chebyshev (*L*_{∞}) distance, running *K* internal substeps gives an exact causal receptive "
        "field of max(|Δ*y*|, |Δ*x*|) ≤ *K* km (maximum diagonal Euclidean *L*_{2} reach *K*√2 km: 11.31 km "
        "at *K* = 8, 22.63 km at *K* = 16, and 45.25 km at *K* = 32). All NDWS distance-band subsets use "
        "this exact Chebyshev (*L*_{∞}) metric matching the NCA causal cone (Euclidean *L*_{2} chip counts "
        "are noted alongside in Section 4.2). Both NCAs hold day-*t* forcing constant across *K* substeps "
        "(baseline *K* = 8, plus *K* ∈ {16, 32} ablation for FC-NCA) and supervise only step *K*, while 2D "
        "U-Net predicts day *t* + 1 in a single pass across 3 seeds (42, 43, 44)."
    )
    add(p_body(p3_9), p3_9)

    p3_10 = (
        "**WildfireSpreadTS (375 m, 5-day).** WildfireSpreadTS [5] provides 375 m VIIRS daily multi-day "
        "sequences across 2018, 2019, 2020, and 2021. To stay within local storage and 8 GB GPU limits "
        "without manual selection, we pinned a deterministic 125-fire manifest (selection seed 2024) by "
        "uniform sampling without replacement from sorted eligible fires (≥ 6 consecutive active days and "
        "grid ≥ 128×128; eligible/selected chronologically: 2018 102/45, 2019 35/35, 2020 113/25, and 2021 "
        "100/20). Strict leave-one-year-out splits assign 2018–2019 to training (632 windows), 2021 to "
        "validation (129 windows), and 2020 to testing (25 fires, 107 windows). Inputs comprise 16 "
        "calibrated channels, excluding uncalibrated Global Forecast System (GFS) wind direction forecasts "
        "and cross-year inconsistent GFS precipitation forecasts. Each 5-day autoregressive rollout supplies "
        "observed daily gridMET meteorology (oracle observed daily weather forcing), held constant across "
        "each day's *K* = 6 internal NCA substeps (30 steps total), while 2D U-Net steps autoregressively "
        "one day at a time. All models train on 64×64 crops across 5 seeds (42–46) and evaluate on both "
        "64×64 crops and unseen 128×128 full chips."
    )
    add(p_body(p3_10), p3_10)

    # =========================================================================
    # 4. Results and Discussion
    # =========================================================================
    add(p_heading(1, "4. Results and Discussion"))
    add(p_heading(2, "4.1 Synthetic Simulator and Ablations"))
    add(p_heading(3, "4.1.1 Main Benchmark, Zero-Shot Scaling, Tiling, and Normalization"))

    p4_1 = (
        "Table 2 summarizes core synthetic 64×64 test accuracy, 256×256 zero-shot scaling, and single-scene "
        "inference latency across all models (extended post-hoc clamping tables appear in Appendix B). At "
        "64×64, FC-NCA (*τ* = 10^{−4}) and Unconstrained NCA both reach 0.841 IoU, diverging sharply on "
        "physical consistency: Unconstrained NCA drives fuel below zero in 5.39 ± 0.50% of cells and creates "
        "fuel in 28.05 ± 4.59% of cell-steps, whereas FC-NCA stays at 0.00% on both metrics. Retraining "
        "FC-NCA with a tighter ignition gate (*τ* = 10^{−2}, Section 4.1.2) raises 64×64 IoU to "
        "0.847 ± 0.004 and PR-AUC to 0.971 ± 0.002. GroupNorm 2D U-Net uses 17.7× more parameters (266,690) "
        "yet reaches 0.763 ± 0.011 IoU with 9.44 ± 0.45% negative fuel and 21.26 ± 5.90% fuel increase. On "
        "unseen 256×256 grids, FC-NCA retains 0.836 ± 0.007 IoU (0.839 ± 0.001 at *τ* = 10^{−2}), closely "
        "followed by Unconstrained NCA at 0.809 ± 0.027, whereas GroupNorm U-Net drops 16.5% to "
        "0.637 ± 0.155 IoU with large cross-seed spread."
    )
    add(p_body(p4_1), p4_1)

    p4_2 = (
        "Three baselines test whether engineering workarounds close U-Net's scaling gap or replace hard "
        "constraints (Table 2 and Figure 1a,c,f). First, sliding-window cosine tiling (64×64 tiles, stride "
        "32) does not rescue GroupNorm U-Net on 256×256: IoU moves only from 0.637 to 0.655 ± 0.142, PR-AUC "
        "drops from 0.791 to 0.770 ± 0.169, fuel violations persist (1.69% negative, 18.10% increase), and "
        "latency jumps to 254.7 ms/episode (12.1× FC-NCA's 21.1 ms vs. 2.9× for full-grid U-Net) because "
        "most peripheral 64×64 tiles contain sparse or empty fire unseen during fire-centered training "
        "(uniform overlap averaging performs worse at 0.587 IoU). Second, replacing GroupNorm with "
        "Per-Pixel LayerNorm (exactly invariant to (*H*, *W*)) lowers U-Net's 256×256 cross-seed standard "
        "deviation from ±0.155 to ±0.019 (across *n* = 3 seeds), confirming that GroupNorm's spatial "
        "statistics caused the erratic seed collapse; yet Per-Pixel LayerNorm U-Net still drops 13.5% from "
        "64×64 to 256×256 (0.654 → 0.566), loses 0.109 IoU in-domain relative to GroupNorm U-Net, and "
        "retains 9.18 ± 0.36% negative fuel. Third, Soft-Penalty regularization (*λ*_{phys} = 1.0) on "
        "Unconstrained NCA preserves 64×64 IoU (0.837 ± 0.005) and reduces violations (negative fuel "
        "5.39% → 1.61%; fuel increase 28.05% → 17.66%) without eliminating them or matching FC-NCA on "
        "256×256 (0.781 ± 0.033). Spontaneous ignition was 0.00% for all models and is omitted."
    )
    add(p_body(p4_2), p4_2)

    # Table 2: Streamlined Core Synthetic Table
    add(
        p_table_caption(
            "Table 2.",
            "Core synthetic 32-step test (64×64, 48 episodes) and zero-shot scaling (256×256, 16 episodes) "
            "results (3 seeds: 42–44, mean ± std; pooled micro-IoU; violation threshold *ε* = 10^{−3}). "
            "256×256 latency ratios report single-scene (*b* = 1) rollout time relative to FC-NCA (21.1 ms). "
            "Best value per metric within each scenario is shown in bold (including ties). Post-hoc clamping "
            "and fair *p*_{*t*0} = 0.25 tables appear in Appendix B. Abbreviations: cal. = validation-calibrated, "
            "GN = GroupNorm, Per-Pixel LN = per-pixel LayerNorm.",
        )
    )
    t2_headers = ["Scenario", "Model", "Params", "IoU ↑", "PR-AUC ↑", "Neg. Fuel\n(%) ↓", "Fuel Inc.\n(%) ↓", "Lat.\nRatio"]
    t2_rows = [
        ["64×64", "Rule-Based CA", "0 (cal.)", "0.701", "0.856", "**0.00**", "**0.00**", "–"],
        ["64×64", "2D U-Net (GN)", "266,690", "0.763 ± 0.011", "0.918 ± 0.015", "9.44 ± 0.45", "21.26 ± 5.90", "–"],
        ["64×64", "2D U-Net (Per-Pixel LN)", "266,690", "0.654 ± 0.014", "0.838 ± 0.012", "9.18 ± 0.36", "7.75 ± 2.24", "–"],
        ["64×64", "Unconstrained NCA", "15,048", "0.841 ± 0.009", "0.961 ± 0.006", "5.39 ± 0.50", "28.05 ± 4.59", "–"],
        ["64×64", "Unc. NCA + Soft-Penalty (*λ*_{phys} = 1.0)", "15,048", "0.837 ± 0.005", "0.958 ± 0.004", "1.61 ± 0.41", "17.66 ± 2.80", "–"],
        ["64×64", "FC-NCA (Proposed, *τ* = 10^{−4})", "15,048", "0.841 ± 0.010", "0.965 ± 0.005", "**0.00 ± 0.00**", "**0.00 ± 0.00**", "–"],
        ["64×64", "FC-NCA (Retrained, *τ* = 10^{−2})", "15,048", "**0.847 ± 0.004**", "**0.971 ± 0.002**", "**0.00 ± 0.00**", "**0.00 ± 0.00**", "–"],
        ["256×256", "Rule-Based CA", "0 (cal.)", "0.651", "0.791", "**0.00**", "**0.00**", "–"],
        ["256×256", "2D U-Net (GN, full grid)", "266,690", "0.637 ± 0.155", "0.791 ± 0.161", "1.59 ± 0.54", "19.69 ± 23.55", "2.9×"],
        ["256×256", "2D U-Net (Tiled Cosine)", "266,690", "0.655 ± 0.142", "0.770 ± 0.169", "1.69 ± 0.65", "18.10 ± 18.13", "12.1×"],
        ["256×256", "2D U-Net (Per-Pixel LN)", "266,690", "0.566 ± 0.019", "0.735 ± 0.023", "1.28 ± 0.46", "4.29 ± 5.00", "–"],
        ["256×256", "Unconstrained NCA", "15,048", "0.809 ± 0.027", "0.924 ± 0.028", "0.91 ± 0.42", "27.45 ± 9.42", "1.0×"],
        ["256×256", "Unc. NCA + Soft-Penalty (*λ*_{phys} = 1.0)", "15,048", "0.781 ± 0.033", "0.893 ± 0.040", "0.55 ± 0.14", "16.37 ± 1.11", "1.0×"],
        ["256×256", "FC-NCA (Proposed, *τ* = 10^{−4})", "15,048", "0.836 ± 0.007", "0.968 ± 0.005", "**0.00 ± 0.00**", "**0.00 ± 0.00**", "**1.0×**"],
        ["256×256", "FC-NCA (Retrained, *τ* = 10^{−2})", "15,048", "**0.839 ± 0.001**", "**0.971 ± 0.002**", "**0.00 ± 0.00**", "**0.00 ± 0.00**", "**1.0×**"],
    ]
    add(
        make_table(
            t2_headers,
            t2_rows,
            [720, 2720, 740, 1110, 1110, 1110, 1110, 678],
            ["left", "left", "right", "right", "right", "right", "right", "right"],
            font_sz=14,
            section_breaks=(7,),
            cell_pad_lr=40,
        )
    )

    # Figure 1
    add(p_image("rId8", Path("paper/figures/fig1_clamp_ablation.png"), 1))
    add(
        p_figure_caption(
            "Figure 1.",
            "Synthetic ablation overview (3 seeds, mean ± std; lower error bars on non-negative percentages "
            "clipped at 0%). (a) Zero-shot 256×256 IoU across scaling and normalization baselines: neither "
            "sliding-window cosine tiling nor Per-Pixel LayerNorm closes U-Net's gap to FC-NCA. (b) Clean "
            "versus misspecified 64×64 IoU: hard constraints cap FC-NCA at 0.506 under smoldering recovery. "
            "(c, f) 64×64 fuel increase and negative fuel rates across clamping and Soft-Penalty variants. "
            "(d, e) Firebreak containment and strip regrowth across widths 1–3: retraining FC-NCA at "
            "*τ* = 10^{−2} reaches 100.0% containment at all widths, whereas monotonic clamping zeroes strip "
            "regrowth yet still leaks because fire creation remains decoupled from fuel consumption.",
        )
    )

    add(p_heading(3, "4.1.2 Firebreak Interventions and Ignition Gate Threshold (*τ*)"))
    p4_3 = (
        "At step *t* = 8 of a 36-step rollout, a full-span zero-fuel strip is cut downwind ahead of the "
        "advancing front across widths of 1, 2, and 3 cells (16 scenarios per width). A scenario is "
        "contained if no cell behind the strip reaches the 0.15 fire threshold through step 36; the "
        "ground-truth simulator achieves 100.0% containment and 0.0% strip regrowth at every width (Table 3)."
    )
    add(p_body(p4_3), p4_3)

    p4_4 = (
        "Default FC-NCA (*τ* = 10^{−4}) contains 100.0 ± 0.0% of fires at widths 2 and 3 with 0.0% fuel "
        "regrowth, dropping to 77.1 ± 3.6% (62.3 ± 14.1 bleed cells) at width 1 because a sub-threshold fire "
        "halo (10^{−4} < *f* < 10^{−2}) extends past the strip before step 8, keeping *m*_{*t*} = 1 behind "
        "the cut. Sweeping *τ* at inference time from 10^{−4} to 0.15 (Table B3) confirms this diagnosis: "
        "raising *τ* to 10^{−2} lifts width-1 containment to 100.0 ± 0.0% (0.0 bleed cells) at minor "
        "inference-only IoU cost (0.837 at 64×64, 0.824 at 256×256), while higher gates (*τ* ≥ 0.05) clip "
        "valid low-intensity fronts. Retraining 3 seeds at *τ* = 10^{−2} achieves 100.0 ± 0.0% containment "
        "and 0.0 bleed cells across all three widths while improving 64×64 IoU to 0.847 ± 0.004 and 256×256 "
        "IoU to 0.839 ± 0.001. By contrast, Unconstrained NCA, GroupNorm 2D U-Net, Per-Pixel LN U-Net, and "
        "Soft-Penalty (*λ*_{phys} = 1.0) all regrow fuel inside the strip (38.9% to 88.1%) and leak across "
        "the barrier. Step-wise monotonic clamping (*u*_{*t*+1} = clamp(*u*_{*t*+1}, 0, *u*_{*t*})) forces "
        "strip regrowth to exact 0.0% yet leaves containment at 6.3% / 37.5% / 64.6% (Unconstrained NCA) and "
        "0.0% / 72.9% / 87.5% (2D U-Net): because *δf*_{*t*} is decoupled from Δ*u*_{*t*}, fire crosses the "
        "empty strip even when fuel stays zero."
    )
    add(p_body(p4_4), p4_4)

    # Table 3: Firebreak
    add(
        p_table_caption(
            "Table 3.",
            "Mid-rollout firebreak intervention (inserted at *t* = 8, 16 scenarios per width, 3 seeds, "
            "mean ± std): containment rate (%) / strip fuel regrowth rate (%). Ground-truth simulator gives "
            "100.0 / 0.0 at all widths. Best value per metric is shown in bold (including ties). Full range "
            "clamping rows are in Table B1.",
        )
    )
    t3_headers = ["Model", "Width 1", "Width 2", "Width 3"]
    t3_rows = [
        ["FC-NCA (Proposed, *τ* = 10^{−4})", "77.1 ± 3.6 / **0.0 ± 0.0**", "**100.0 ± 0.0** / **0.0 ± 0.0**", "**100.0 ± 0.0** / **0.0 ± 0.0**"],
        ["FC-NCA (Retrained, *τ* = 10^{−2})", "**100.0 ± 0.0** / **0.0 ± 0.0**", "**100.0 ± 0.0** / **0.0 ± 0.0**", "**100.0 ± 0.0** / **0.0 ± 0.0**"],
        ["Unconstrained NCA", "4.2 ± 3.6 / 72.1 ± 5.9", "58.3 ± 25.3 / 63.8 ± 7.2", "70.8 ± 19.1 / 71.8 ± 8.0"],
        ["Unconstrained NCA + mono. clamp", "6.3 ± 6.3 / **0.0 ± 0.0**", "37.5 ± 32.5 / **0.0 ± 0.0**", "64.6 ± 28.2 / **0.0 ± 0.0**"],
        ["Unc. NCA + Soft-Penalty (*λ*_{phys} = 1.0)", "2.1 ± 3.6 / 88.1 ± 4.8", "43.8 ± 22.5 / 64.6 ± 10.1", "66.7 ± 13.0 / 70.6 ± 8.5"],
        ["2D U-Net (GN)", "0.0 ± 0.0 / 56.4 ± 3.4", "75.0 ± 12.5 / 51.8 ± 22.1", "89.6 ± 13.0 / 60.3 ± 22.0"],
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

    add(p_heading(3, "4.1.3 First-Step (*t* = 1) Diagnosis, Fair *p*_{*t*0} = 0.25 Verification, and Spotting Limit"))
    p4_5 = (
        "At step *t* = 1, baseline FC-NCA scores 0.711 ± 0.005 IoU versus 0.937 ± 0.019 for Unconstrained "
        "NCA and 0.950 ± 0.010 for 2D U-Net, with 0.998 precision and 0.712 ± 0.005 recall: 96% of missed "
        "front cells fall in [0.075, 0.15) just below the 0.15 cutoff, with zero ignitions blocked by "
        "*m*_{*t*}. Because BPTT samples window start times *t*_{0} uniformly over 40-step episodes, "
        "*t*_{0} = 0 (unburned fuel *u* ≈ 0.76 under hot ignition spots *f* ≈ 0.49 vs. mid-rollout "
        "*u* ≈ 0.15, *f* ≈ 0.31) appears in only 1/25 to 1/37 of windows. Starting from ground truth at "
        "*t*_{0} = 8 with zeroed hidden state (*c*_{0} = 0) restores one-step IoU to 0.938; in full rollouts "
        "from *t*_{0} = 0, IoU recovers to 0.875 at step 2 and 0.948 at step 5 (Figure 2). Applying uniform "
        "*p*_{*t*0} = 0.25 oversampling (25% of training windows starting at *t*_{0} = 0) fairly across all "
        "three architectures (Table B2) lifts FC-NCA step-1 IoU from 0.711 to 0.809 ± 0.052 (+0.098; 64×64 "
        "IoU 0.844 ± 0.008; 256×256 IoU 0.844 ± 0.004; 0.00% violations). Under the same *p*_{*t*0} = 0.25 "
        "schedule, Unconstrained NCA dips slightly (64×64 IoU 0.838, 256×256 0.796; 5.63% neg. fuel, 29.64% "
        "fuel inc.), and 2D U-Net stabilizes on 256×256 (0.637 ± 0.155 → 0.723 ± 0.024) while still trailing "
        "FC-NCA by 0.121 IoU on 256×256 with 7.03% negative fuel, 31.90% fuel increase, and 4.2% / 70.8% / "
        "89.6% firebreak containment."
    )
    add(p_body(p4_5), p4_5)

    p4_7 = (
        "On a separate paired 20-episode downwind ember-spotting suite (5–10 cell jumps, spotting rate "
        "*p*_{spot} = 0.04; Table B4), FC-NCA drops from 0.844 ± 0.004 to 0.469 ± 0.001 IoU (99.65 ± 0.19% "
        "ember miss rate), and Unconstrained NCA (0.848 → 0.479, 99.59% miss), 2D U-Net (0.775 → 0.455, "
        "98.79% miss), and Rule-Based CA (0.725 → 0.439, 97.86% miss) degrade similarly. Because none of "
        "these models were trained on spotting trajectories, this suite specifically demonstrates zero-shot "
        "failure of local rules under non-local ignitions rather than whether a wider convolutional model "
        "could learn spotting if trained on it."
    )
    add(p_body(p4_7), p4_7)

    # Figure 2
    add(p_image("rId9", Path("paper/figures/fig2_step1_diagnosis.png"), 2))
    add(
        p_figure_caption(
            "Figure 2.",
            "Synthetic step-1 (*t* = 1) diagnosis and *p*_{*t*0} = 0.25 verification (3 seeds, mean ± std). "
            "(a) Per-step IoU over the 32-step rollout; *p*_{*t*0} = 0.25 oversampling lifts FC-NCA step-1 IoU "
            "from 0.711 to 0.809. (b) Recall (thick) and precision (dotted, ×), showing the step-1 deficit is "
            "purely low recall. (c) One-step IoU from ground-truth states at varying *t*_{0} with zeroed hidden "
            "state (*c*_{0} = 0), isolating the drop to *t*_{0} = 0.",
        )
    )

    add(p_heading(3, "4.1.4 Model-Misspecification Stress Test"))
    p4_mis = (
        "Because the clean synthetic simulator itself enforces monotonic fuel depletion and local ignition, "
        "strong performance there partly reflects alignment between the data generator and FC-NCA's "
        "inductive bias. Table 4 directly quantifies the price of hard constraints when true physics violate "
        "Eqs. (1)–(3) via post-burn duff fuel recovery (7.32% ground-truth cell-steps with fuel increase) "
        "and dry-wind smoldering flare-ups inside scars (Appendix A, Eqs. A6–A7). Evaluated zero-shot with "
        "clean-trained weights, all four models drop near the clean-vs-misspecified ceiling (0.452 to 0.476 "
        "IoU), with FC-NCA retaining the highest PR-AUC (0.728 ± 0.003). When retrained directly on the "
        "misspecified simulator, however, unconstrained models adapt to the non-monotonic dynamics whereas "
        "FC-NCA hits a structural ceiling: Unconstrained NCA reaches 0.656 ± 0.011 IoU (+0.150 over "
        "FC-NCA's 0.506 ± 0.004), Soft-Penalty (*λ*_{phys} = 1.0) bends to fit the data at 0.635 ± 0.017 "
        "(+0.129), and 2D U-Net reaches 0.628 ± 0.004 (+0.122). Hard architectural constraints thus deliver "
        "guaranteed physical invariants only when the encoded constraint matches the target dynamics; under "
        "genuine physical misspecification, soft penalties or unconstrained updates retain substantial "
        "accuracy headroom."
    )
    add(p_body(p4_mis), p4_mis)

    # Table 4: Misspecification
    add(
        p_table_caption(
            "Table 4.",
            "Model-misspecification synthetic test (64×64, 48 test episodes, 32 steps, 3 seeds: 42–44, "
            "mean ± std). Ground-truth misspecified trajectories exhibit 7.32% cell-steps with fuel increase "
            "(Δ*u* > 10^{−3}) from post-burn duff recovery and smoldering re-ignition (Appendix A). Best value "
            "per accuracy metric within each regime is shown in bold.",
        )
    )
    t4m_headers = ["Training Regime", "Model", "IoU ↑", "PR-AUC ↑", "Neg. Fuel\n(%) ↓", "Fuel Inc. (%)\n(GT = 7.32%)"]
    t4m_rows = [
        ["Zero-shot (clean)", "FC-NCA (Proposed)", "0.473 ± 0.002", "**0.728 ± 0.003**", "**0.00 ± 0.00**", "0.00 ± 0.00"],
        ["Zero-shot (clean)", "Unconstrained NCA", "**0.476 ± 0.002**", "0.660 ± 0.013", "5.39 ± 0.50", "28.05 ± 4.59"],
        ["Zero-shot (clean)", "Unc. NCA + Soft-Penalty (*λ*_{phys} = 1.0)", "0.471 ± 0.002", "0.669 ± 0.020", "1.61 ± 0.41", "17.66 ± 2.80"],
        ["Zero-shot (clean)", "2D U-Net (GN)", "0.452 ± 0.013", "0.653 ± 0.004", "9.44 ± 0.45", "21.26 ± 5.90"],
        ["Trained on misspec.", "FC-NCA (Proposed)", "0.506 ± 0.004", "0.822 ± 0.014", "**0.00 ± 0.00**", "0.00 ± 0.00"],
        ["Trained on misspec.", "Unconstrained NCA", "**0.656 ± 0.011**", "**0.859 ± 0.009**", "0.78 ± 0.39", "22.99 ± 4.49"],
        ["Trained on misspec.", "Unc. NCA + Soft-Penalty (*λ*_{phys} = 1.0)", "0.635 ± 0.017", "0.857 ± 0.012", "0.47 ± 0.16", "26.90 ± 15.72"],
        ["Trained on misspec.", "2D U-Net (GN)", "0.628 ± 0.004", "0.833 ± 0.005", "1.91 ± 0.14", "20.53 ± 8.67"],
    ]
    add(
        make_table(
            t4m_headers,
            t4m_rows,
            [1580, 2900, 1200, 1200, 1180, 1238],
            ["left", "left", "right", "right", "right", "right"],
            font_sz=14,
            section_breaks=(4,),
            cell_pad_lr=44,
        )
    )

    # =========================================================================
    # 4.2 NDWS
    # =========================================================================
    add(p_heading(2, "4.2 Real Satellite Data I: NDWS (1 km, Single-Day)"))
    p4_8 = (
        "Tables 5–6 and Figure 3 report 3-seed NDWS test results (*N* = 1,689 chips). Across the full test "
        "split (Table 5), 2D U-Net leads in PR-AUC (0.269 ± 0.008 vs. 0.246 ± 0.001 for FC-NCA at *K* = 8 "
        "and 0.235 ± 0.004 for Unconstrained NCA), F1 (0.354 vs. 0.334), and IoU (0.215 vs. 0.200). "
        "Partitioning the 1,689 test chips by exact Chebyshev (*L*_{∞}) spread distance explains this "
        "deficit: 727 chips (43.04%; 676 under Euclidean *L*_{2}) spread locally within 8 km, 760 chips "
        "(45.00%; 811 under *L*_{2}) contain jumps exceeding 8 km (split further into 259 chips in "
        "8 < *d* ≤ 16 km, 424 in 16 < *d* ≤ 32 km, and 77 beyond 32 km), 157 chips (9.30%) undergo "
        "clear-sky overnight extinction (zero next-day fire with ≥ 80% valid target pixels), and 45 chips "
        "(2.66%) have heavily clouded day-(*t* + 1) maps (< 80% valid, zero visible fire). Overlapping these "
        "four disjoint categories, 99 chips (5.86%) have > 5% cloud cover on day *t*."
    )
    add(p_body(p4_8), p4_8)

    p4_9 = (
        "On the 727 local-spread chips (≤ 8 km), FC-NCA (*K* = 8) attains 93.9% of U-Net's PR-AUC "
        "(0.341 ± 0.001 vs. 0.363 ± 0.010) with 14.4× fewer parameters (18,632 vs. 268,177). Persistence "
        "scores highest in fixed-threshold F1 (0.403) and IoU (0.252) on this local subset while trailing "
        "all learned models by roughly 2× in PR-AUC (0.170 vs. 0.324–0.363): at 1 km resolution, slowly "
        "moving local fires overlap heavily with the day-*t* footprint so repeating the binary mask "
        "maximizes fixed-threshold overlap, whereas threshold-free ranking (PR-AUC) reflects learned "
        "spread direction and perimeter growth. On the 157 clear-sky extinction chips, false-positive pixel "
        "rates stay below 0.13% for all models (FC-NCA 0.084%, U-Net 0.075%, Unconstrained NCA 0.131%). In "
        "the unsupervised fuel channel, Unconstrained NCA drives fuel negative in 96.51 ± 0.29% of cells "
        "and increases fuel in 7.63 ± 10.45% of cell-steps, whereas FC-NCA remains at 0.00% across all *K* "
        "(single-pass 2D U-Net carries no fuel state, N/A)."
    )
    add(p_body(p4_9), p4_9)

    p4_ndws_k = (
        "To test whether NDWS's locality ceiling is merely an artifact of *K* = 8 internal substeps, we "
        "trained 3 seeds each of FC-NCA at *K* = 16 and *K* = 32 (Table 6 and Figure 3b). Expanding *K* "
        "from 8 to 32 lifts overall PR-AUC from 0.246 to 0.252 (*K* = 16) and 0.259 (*K* = 32), closing "
        "56.5% of the PR-AUC gap to 2D U-Net (0.269) with 0.00% fuel violations. Gains track the exact "
        "Chebyshev causal cone: on 8 < *d* ≤ 16 km chips (*N* = 259), PR-AUC rises from 0.230 to 0.241 at "
        "*K* = 16 (55.0% gap closure vs. U-Net's 0.250) and saturates at 0.244 at *K* = 32 (70.0% closure); "
        "on 16 < *d* ≤ 32 km (*N* = 424), PR-AUC climbs from 0.128 to 0.149 (72.4% closure vs. 0.157); and "
        "on *d* > 32 km (*N* = 77), PR-AUC remains at floor (0.031 → 0.035 vs. 0.070). However, binary F1 "
        "and IoU remain nearly flat (overall F1 0.334 → 0.332; > 8 km F1 0.271 → 0.276 vs. U-Net's 0.295) "
        "while per-batch inference latency scales strictly linearly from 74.1 ms (*K* = 8) to 147.9 ms "
        "(2.00×) and 294.3 ms (3.97×). Even when *K* = 32 spans nearly the full 64×64 chip, contiguous "
        "local-ignition gating (*m*_{*t*}) cannot bridge disconnected ignitions across unburned gaps."
    )
    add(p_body(p4_ndws_k), p4_ndws_k)

    # Table 5: NDWS Full Test (with fuel columns)
    add(
        p_table_caption(
            "Table 5.",
            "NDWS (1 km, single-day) full test set results (*N* = 1,689 chips, 3 seeds: 42–44, mean ± std). "
            "Single-pass 2D U-Net and Persistence carry no internal fuel state (N/A). Best value per metric "
            "is shown in bold (including ties).",
        )
    )
    t5n_headers = ["Model", "Params", "PR-AUC ↑", "F1 ↑", "IoU ↑", "Neg. Fuel\n(%) ↓", "Fuel Inc.\n(%) ↓", "Batch Time\n(ms, *b* = 128)"]
    t5n_rows = [
        ["Persistence", "0", "0.107", "0.309", "0.183", "N/A", "N/A", "–"],
        ["2D U-Net (GN)", "268,177", "**0.269 ± 0.008**", "**0.354 ± 0.007**", "**0.215 ± 0.005**", "N/A", "N/A", "–"],
        ["Unconstrained NCA (*K* = 8)", "18,632", "0.235 ± 0.004", "0.335 ± 0.001", "0.201 ± 0.001", "96.51 ± 0.29", "7.63 ± 10.45", "–"],
        ["FC-NCA (*K* = 8)", "18,632", "0.246 ± 0.001", "0.334 ± 0.002", "0.200 ± 0.002", "**0.00 ± 0.00**", "**0.00 ± 0.00**", "**74.1 ± 0.2**"],
        ["FC-NCA (*K* = 16)", "18,632", "0.252 ± 0.001", "0.331 ± 0.005", "0.199 ± 0.003", "**0.00 ± 0.00**", "**0.00 ± 0.00**", "147.9 ± 0.0"],
        ["FC-NCA (*K* = 32)", "18,632", "0.259 ± 0.005", "0.332 ± 0.005", "0.199 ± 0.003", "**0.00 ± 0.00**", "**0.00 ± 0.00**", "294.3 ± 0.1"],
    ]
    add(
        make_table(
            t5n_headers,
            t5n_rows,
            [2180, 740, 1080, 1060, 1060, 1080, 1060, 1038],
            ["left", "right", "right", "right", "right", "right", "right", "right"],
            font_sz=14,
            cell_pad_lr=36,
        )
    )

    # Table 6: NDWS Subsets & K-Substep Reach Bands (no empty fuel columns)
    add(
        p_table_caption(
            "Table 6.",
            "NDWS diagnostic subset and Chebyshev (*L*_{∞}) distance-band breakdown (3 seeds: 42–44, "
            "mean ± std; PR-AUC / F1 / IoU). Every FC-NCA *K* variant maintains 0.00% negative fuel and "
            "0.00% fuel increase. Best value per metric within each subset is shown in bold.",
        )
    )
    t6n_headers = ["Subset (*N*, *L*_{∞})", "FC-NCA (*K* = 8)", "FC-NCA (*K* = 16)", "FC-NCA (*K* = 32)", "2D U-Net (GN)", "Persistence"]
    t6n_rows = [
        ["Local ≤ 8 km (727)", "0.341 / 0.375 / 0.231", "0.342 / 0.370 / 0.227", "0.350 / 0.368 / 0.226", "**0.363** / 0.395 / 0.246", "0.170 / **0.403** / **0.252**"],
        ["Jump > 8 km (760)", "0.167 / 0.271 / 0.157", "0.178 / 0.271 / 0.157", "0.185 / 0.276 / 0.160", "**0.193** / **0.295** / **0.173**", "0.058 / 0.201 / 0.112"],
        ["8 < *d* ≤ 16 km (259)", "0.230 / 0.320 / 0.190", "0.241 / 0.319 / 0.190", "0.244 / 0.324 / 0.193", "**0.250** / **0.339** / **0.204**", "–"],
        ["16 < *d* ≤ 32 km (424)", "0.128 / 0.227 / 0.128", "0.140 / 0.227 / 0.128", "0.149 / 0.232 / 0.131", "**0.157** / **0.260** / **0.149**", "–"],
        ["*d* > 32 km (77)", "0.031 / 0.108 / 0.057", "0.034 / 0.117 / 0.062", "0.035 / 0.115 / 0.061", "**0.070** / **0.133** / **0.071**", "–"],
        ["Cloudy day *t* (99)", "0.126 / 0.240 / 0.137", "0.125 / 0.239 / 0.136", "0.131 / 0.247 / 0.141", "**0.162** / **0.257** / **0.147**", "0.043 / 0.178 / 0.098"],
    ]
    add(
        make_table(
            t6n_headers,
            t6n_rows,
            [1680, 1550, 1550, 1550, 1580, 1388],
            ["left", "right", "right", "right", "right", "right"],
            font_sz=13,
            section_breaks=(2, 5),
            cell_pad_lr=34,
        )
    )

    # Figure 3
    add(p_image("rId10", Path("paper/figures/fig3_ndws_benchmark.png"), 3))
    add(
        p_figure_caption(
            "Figure 3.",
            "NDWS (1 km, single-day) satellite benchmark (3 seeds, mean ± std). (a) Overall PR-AUC, F1, and "
            "IoU across all 1,689 test chips. (b) *K*-substep PR-AUC progression across Chebyshev (*L*_{∞}) "
            "distance bands: expanding *K* from 8 to 32 recovers 55% to 72% of the PR-AUC gap to 2D U-Net on "
            "8–16 km and 16–32 km jumps, while > 32 km chips stay near floor. (c) Internal *K* = 8 fuel "
            "violation rates (lower error bars clipped at 0%, y-axis capped at 100%; single-pass 2D U-Net "
            "carries no fuel state, N/A).",
        )
    )

    # =========================================================================
    # 4.3 WildfireSpreadTS
    # =========================================================================
    add(p_heading(2, "4.3 Real Satellite Data II: WildfireSpreadTS (375 m, 5-Day)"))
    p4_10 = (
        "Table 7 presents 5-day autoregressive test results pooled across all 107 test windows (5 seeds: "
        "42–46) at the 64×64 training size and on unseen 128×128 full chips, incorporating the sliding-window "
        "Tiled 2D U-Net, Per-Pixel LayerNorm 2D U-Net, and FC-NCA with burned-pixel weak fuel depletion "
        "supervision (*λ*_{dep} = 1.0, selected strictly on the 2021 validation split from "
        "*λ*_{dep} ∈ {0.1, 0.25, 0.5, 1.0}, where *λ*_{dep} = 1.0 achieved the highest validation PR-AUC of "
        "0.2353 vs. 0.2345 baseline while reducing validation re-burn FP from 39.5% to 31.9%)."
    )
    add(p_body(p4_10), p4_10)

    # Table 7: WSTS Pooled
    add(
        p_table_caption(
            "Table 7.",
            "WildfireSpreadTS 5-day autoregressive (AR) test results (5 seeds: 42–46, mean ± std; pooled "
            "across all 107 test windows). All models train on 64×64 crops; 2D U-Net variants and "
            "Persistence carry no fuel state (N/A). Best value per metric within each grid size is shown in "
            "bold (including ties).",
        )
    )
    t7_headers = ["Grid", "Model", "Params", "PR-AUC ↑", "F1 ↑", "IoU ↑", "Prec. ↑", "Rec. ↑", "Re-burn FP\n(%) ↓", "Neg. Fuel\n(%) ↓"]
    t7_rows = [
        ["64×64", "Persistence", "0", "0.067", "0.214", "0.120", "0.179", "0.267", "54.5", "N/A"],
        ["64×64", "2D U-Net (GN, AR)", "269,257", "0.184 ± 0.012", "0.258 ± 0.014", "0.148 ± 0.009", "0.221 ± 0.011", "0.313 ± 0.041", "**24.1 ± 3.1**", "N/A"],
        ["64×64", "2D U-Net (Per-Pixel LN)", "269,257", "0.109 ± 0.016", "0.201 ± 0.026", "0.112 ± 0.016", "0.131 ± 0.025", "**0.473 ± 0.095**", "58.9 ± 11.7", "N/A"],
        ["64×64", "Unconstrained NCA", "21,192", "0.167 ± 0.005", "0.257 ± 0.003", "0.147 ± 0.002", "0.204 ± 0.007", "0.346 ± 0.013", "42.6 ± 4.5", "38.40 ± 23.18"],
        ["64×64", "FC-NCA (Baseline)", "21,192", "0.194 ± 0.009", "0.273 ± 0.007", "0.158 ± 0.005", "0.224 ± 0.005", "0.351 ± 0.018", "41.3 ± 1.9", "**0.00 ± 0.00**"],
        ["64×64", "FC-NCA + Weak Fuel (*λ*_{dep} = 1.0)", "21,192", "**0.200 ± 0.003**", "**0.283 ± 0.002**", "**0.165 ± 0.002**", "**0.257 ± 0.010**", "0.316 ± 0.016", "30.3 ± 2.4", "**0.00 ± 0.00**"],
        ["128×128", "Persistence", "0", "0.054", "0.209", "0.117", "0.176", "0.257", "53.9", "N/A"],
        ["128×128", "2D U-Net (GN, full grid)", "269,257", "0.147 ± 0.011", "0.207 ± 0.009", "0.115 ± 0.005", "0.147 ± 0.009", "0.353 ± 0.037", "30.6 ± 3.9", "N/A"],
        ["128×128", "2D U-Net (Tiled Cosine)", "269,257", "0.130 ± 0.014", "0.203 ± 0.022", "0.113 ± 0.013", "0.170 ± 0.017", "0.256 ± 0.044", "**19.2 ± 4.6**", "N/A"],
        ["128×128", "2D U-Net (Per-Pixel LN)", "269,257", "0.091 ± 0.013", "0.185 ± 0.026", "0.102 ± 0.015", "0.120 ± 0.023", "**0.437 ± 0.090**", "57.5 ± 11.7", "N/A"],
        ["128×128", "Unconstrained NCA", "21,192", "0.148 ± 0.006", "0.249 ± 0.003", "0.142 ± 0.002", "0.198 ± 0.007", "0.335 ± 0.014", "43.4 ± 4.4", "38.65 ± 23.78"],
        ["128×128", "FC-NCA (Baseline)", "21,192", "0.171 ± 0.007", "0.260 ± 0.005", "0.149 ± 0.003", "0.218 ± 0.005", "0.321 ± 0.015", "40.3 ± 1.9", "**0.00 ± 0.00**"],
        ["128×128", "FC-NCA + Weak Fuel (*λ*_{dep} = 1.0)", "21,192", "**0.177 ± 0.002**", "**0.271 ± 0.002**", "**0.157 ± 0.002**", "**0.257 ± 0.012**", "0.288 ± 0.014", "28.1 ± 2.5", "**0.00 ± 0.00**"],
    ]
    add(
        make_table(
            t7_headers,
            t7_rows,
            [590, 1730, 580, 910, 910, 910, 910, 910, 890, 958],
            ["left", "left", "right", "right", "right", "right", "right", "right", "right", "right"],
            font_sz=12,
            section_breaks=(6,),
            cell_pad_lr=28,
        )
    )

    p4_11 = (
        "At 64×64, baseline FC-NCA matches GroupNorm 2D U-Net with 12.7× fewer parameters (0.194 vs. 0.184 "
        "PR-AUC; fire-level raw *p* = 0.0918 to 0.6071). On zero-shot 128×128 chips, GroupNorm U-Net's "
        "pooled F1 drops 19.8% (0.258 → 0.207), matching Persistence (0.209). Precision and recall explain "
        "both the scaling drop and the re-burn behavior: at 64×64, GroupNorm U-Net has lower recall than "
        "baseline FC-NCA (0.313 vs. 0.351) and lower re-burn FP (24.1% vs. 41.3%), whereas at 128×128 "
        "U-Net's precision collapses from 0.221 to 0.147 while its recall rises to 0.353, over-predicting "
        "outside the burned scar. Baseline FC-NCA loses only 4.8% F1 (0.273 → 0.260), maintains 0.218 "
        "precision, exceeds full-grid U-Net by 16.3% in pooled PR-AUC (0.171 vs. 0.147) and 29.6% in pooled "
        "IoU (0.149 vs. 0.115), and keeps fuel violations at 0.00% (vs. 38.65 ± 23.78% negative fuel for "
        "Unconstrained NCA)."
    )
    add(p_body(p4_11), p4_11)

    p4_12 = (
        "Neither sliding-window tiling nor Per-Pixel LayerNorm rescues 2D U-Net on 128×128. Cosine tiling "
        "(9 overlapping 64×64 tiles/day) degrades PR-AUC below full-grid U-Net (0.130 vs. 0.147; uniform "
        "tiling 0.129) because sparse peripheral tiles cut recall from 0.353 to 0.256, while erasing "
        "U-Net's speed advantage (7.96 ms vs. 8.07 ms/window for FC-NCA at *b* = 1, ratio 1.01×; 0.99× at "
        "*b* = 16; vs. 0.49× for full-grid U-Net). Per-Pixel LayerNorm reduces U-Net's relative F1 drop from "
        "64×64 to 128×128 (−8.0% vs. −19.8% for GroupNorm) and holds precision nearly steady (0.131 → 0.120), "
        "confirming GroupNorm's calibration shift, yet degrades absolute accuracy severely on both grids "
        "(0.109 → 0.091 PR-AUC; 57.5% re-burn FP). Conversely, adding burned-pixel weak fuel depletion "
        "supervision (*λ*_{dep} = 1.0) to FC-NCA directly resolves its high re-burn rate without external "
        "fuel labels: 128×128 Re-burn FP drops by 12.2 percentage points (40.3% → 28.1 ± 2.5%, below "
        "full-grid U-Net's 30.6%), precision rises to 0.257 (invariant across 64×64 and 128×128), cross-seed "
        "std shrinks 2–3×, and pooled 128×128 gains over full-grid U-Net widen to +20.4% PR-AUC (0.177 vs. "
        "0.147), +30.9% F1 (0.271 vs. 0.207), and +36.5% IoU (0.157 vs. 0.115) with 0.00% fuel violations."
    )
    add(p_body(p4_12), p4_12)

    p4_13 = (
        "Because overlapping windows from the same fire violate independence, we pooled predictions per "
        "fire, averaged scores over the 5 seeds, and ran two-sided paired Wilcoxon signed-rank tests [22] "
        "with 10,000-sample paired bootstrap 95% confidence intervals over the *N* = 25 independent test "
        "fires (Table 8; seed averaging prior to pairing tests seed-averaged performance). Within the "
        "original *M* = 12 core family (baseline FC-NCA vs. GroupNorm U-Net and Unconstrained NCA across "
        "both grids), uncorrected differences pass *p* < 0.05 against GroupNorm U-Net on 128×128 F1 "
        "(*p* = 0.0370) and IoU (*p* = 0.0397) and against Unconstrained NCA on PR-AUC (*p* = 0.0056 at "
        "64×64 and *p* = 0.0240 at 128×128), but Holm correction [23] across *M* = 12 gives minimum adjusted "
        "*p* = 0.0056 × 12 = 0.0672 (> 0.05). Across the full *M* = 24 family in Table 8 (adding Tiled "
        "U-Net, Per-Pixel LN U-Net, and Weak-Fuel FC-NCA), only comparisons against Per-Pixel LN U-Net "
        "reach statistical significance after Holm correction (adjusted *p* ≤ 0.0432; 20–23/25 wins). "
        "Against Tiled Cosine U-Net on 128×128, baseline FC-NCA wins 19/25 fires in F1 (raw *p* = 0.0086) "
        "and IoU (raw *p* = 0.0066), and Weak-Fuel FC-NCA wins 17–18/25 fires (raw *p* = 0.0119 to 0.0152), "
        "yet neither survives *M* = 24 Holm adjustment (adjusted *p* ≥ 0.119). Macro fire-level differences "
        "between Weak-Fuel and baseline FC-NCA are small on 128×128 (raw *p* = 0.3944 to 0.9544), indicating "
        "that pooled accuracy gains concentrate on large multi-day fires where scar re-burning was severest."
    )
    add(p_body(p4_13), p4_13)

    p4_14 = (
        "Table 7 and Table 8 differ in magnitude because Table 7 computes micro-averages pooled over all "
        "107 windows whereas Table 8 computes macro-averages over 25 independent fires. For 128×128 PR-AUC "
        "against GroupNorm U-Net, the pooled gap is +0.024 while the macro gap is +0.010, where the "
        "bootstrap 95% CI ([+0.0004, +0.0215]) excludes zero even though Wilcoxon gives *p* = 0.1034, "
        "reflecting right-skew from a few large multi-window fires lifting the mean over rank differences. "
        "Against Unconstrained NCA on 128×128, pooled F1 (+0.011) and IoU (+0.007) are positive while "
        "fire-level macro differences flip sign (ΔF1 = −0.006, *p* = 0.7971; ΔIoU = −0.003, *p* = 0.7751), "
        "confirming that FC-NCA's consistent advantage over Unconstrained NCA lies in threshold-free "
        "ranking (ΔPR-AUC = +0.016, raw *p* = 0.0240) and zero fuel violations."
    )
    add(p_body(p4_14), p4_14)

    # Table 8: WSTS Paired Significance (4-decimal p-values, explicit Holm M=12 & M=24)
    add(
        p_table_caption(
            "Table 8.",
            "WildfireSpreadTS fire-level paired significance tests (*N* = 25 independent fires; scores "
            "averaged across 5 seeds before pairing). Each cell reports model minus competitor macro "
            "difference, uncorrected two-sided Wilcoxon *p*-value [22] (4 decimals), and 10,000-sample "
            "paired bootstrap 95% CI. Under Holm correction [23] across the *M* = 12 core tests (first four "
            "rows), minimum adjusted *p* = 0.0672 (none < 0.05). Across all *M* = 24 tests in this table, "
            "comparisons marked with † survive Holm correction at adjusted *p* < 0.05 (all against Per-Pixel "
            "LN U-Net; remaining comparisons stay suggestive).",
        )
    )
    t8_headers = ["Grid", "Comparison", "Δ PR-AUC", "Δ F1", "Δ IoU"]
    t8_rows = [
        ["64×64", "FC-NCA vs. U-Net (GN)", "+0.005 (*p* = 0.6071)\n[−0.0061, +0.0194]", "+0.013 (*p* = 0.0918)\n[−0.0016, +0.0286]", "+0.008 (*p* = 0.1060)\n[−0.0010, +0.0171]"],
        ["64×64", "FC-NCA vs. Unc. NCA", "+0.013 (*p* = 0.0056)\n[+0.0026, +0.0257]", "+0.002 (*p* = 0.9308)\n[−0.0084, +0.0135]", "+0.001 (*p* = 0.9584)\n[−0.0056, +0.0077]"],
        ["128×128", "FC-NCA vs. U-Net (GN)", "+0.010 (*p* = 0.1034)\n[+0.0004, +0.0215]", "+0.026 (*p* = 0.0370)\n[+0.0032, +0.0492]", "+0.017 (*p* = 0.0397)\n[+0.0031, +0.0307]"],
        ["128×128", "FC-NCA vs. Unc. NCA", "+0.016 (*p* = 0.0240)\n[+0.0041, +0.0288]", "−0.006 (*p* = 0.7971)\n[−0.0247, +0.0117]", "−0.003 (*p* = 0.7751)\n[−0.0138, +0.0067]"],
        ["128×128", "FC-NCA vs. U-Net (Tiled)", "+0.022 (*p* = 0.0223)\n[+0.0064, +0.0395]", "+0.029 (*p* = 0.0086)\n[+0.0082, +0.0498]", "+0.018 (*p* = 0.0066)\n[+0.0058, +0.0304]"],
        ["128×128", "FC-NCA vs. U-Net (LN)", "+0.059 (*p* = 0.0002)†\n[+0.0295, +0.0934]", "+0.046 (*p* = 0.0019)†\n[+0.0245, +0.0681]", "+0.028 (*p* = 0.0016)†\n[+0.0145, +0.0413]"],
        ["128×128", "Weak-Fuel vs. U-Net (GN)", "+0.010 (*p* = 0.1531)\n[−0.0006, +0.0240]", "+0.031 (*p* = 0.0425)\n[+0.0039, +0.0594]", "+0.021 (*p* = 0.0345)\n[+0.0039, +0.0383]"],
        ["128×128", "Weak-Fuel vs. U-Net (Tiled)", "+0.022 (*p* = 0.0140)\n[+0.0061, +0.0409]", "+0.034 (*p* = 0.0152)\n[+0.0078, +0.0620]", "+0.022 (*p* = 0.0119)\n[+0.0059, +0.0395]"],
    ]
    add(
        make_table(
            t8_headers,
            t8_rows,
            [820, 2120, 2116, 2116, 2126],
            ["left", "left", "center", "center", "center"],
            font_sz=13,
            section_breaks=(2, 4, 6),
            cell_pad_lr=34,
        )
    )

    # Figure 4 (concise descriptive caption; recall/precision explanation stays in Section 4.3 prose)
    add(p_image("rId11", Path("paper/figures/fig4_wsts_benchmark.png"), 4))
    add(
        p_figure_caption(
            "Figure 4.",
            "WildfireSpreadTS (375 m VIIRS, 5 days) benchmark (5 seeds, mean ± std). (a, b) Daily PR-AUC "
            "on 64×64 and zero-shot 128×128 test splits, including FC-NCA + Weak Fuel (*λ*_{dep} = 1.0) and "
            "sliding-window Tiled 2D U-Net on 128×128. (c) Multi-day re-burn false-positive rate on "
            "previously burned pixels: burned-pixel weak fuel supervision reduces FC-NCA's 128×128 re-burn "
            "rate from 40.3% to 28.1%.",
        )
    )

    # =========================================================================
    # 4.4 Discussion and Limitations
    # =========================================================================
    add(p_heading(2, "4.4 Discussion and Limitations"))
    p4_disc1 = (
        "**Why hard constraints help PR-AUC more consistently than fixed-threshold F1/IoU.** Across both "
        "satellite benchmarks, FC-NCA consistently outperforms Unconstrained NCA in threshold-independent "
        "PR-AUC (NDWS 0.246 vs. 0.235; WildfireSpreadTS 64×64 0.194 vs. 0.167; 128×128 0.171 vs. 0.148) "
        "even when fixed-threshold F1 and IoU are close or reverse sign at the fire-level macro scale. "
        "Coupling fire creation to bounded fuel consumption (*Δu*_{*t*} ≤ *u*_{*t*}) and neighborhood gating "
        "(*m*_{*t*}) suppresses low-level probability haze outside the advancing front, sharpening the "
        "precision-recall curve across all thresholds, whereas binary F1 and IoU depend heavily on a single "
        "validation-tuned cutoff that can shift between validation (2021) and test (2020) fire regimes."
    )
    add(p_body(p4_disc1), p4_disc1)

    p4_disc2 = (
        "**Role of zero fuel violations on satellite benchmarks.** Because NDWS and WildfireSpreadTS lack "
        "ground-truth biomass measurements, exact 0.00% negative fuel and fuel increase on satellite data "
        "should be interpreted as a structural sanity check rather than a direct proxy for fire-mask "
        "accuracy: single-pass 2D U-Net has no fuel channel yet leads NDWS overall. The practical value of "
        "hard fuel constraints emerges in counterfactual operational planning (such as inserting a "
        "zero-fuel firebreak or thinning a fuel corridor) where an unconstrained network silently regrows "
        "fuel or creates fire without fuel, and where burned-pixel weak fuel supervision (*λ*_{dep} = 1.0) "
        "aligns the internal fuel ledger with observed burn scars."
    )
    add(p_body(p4_disc2), p4_disc2)

    p4_disc3 = (
        "**Inductive bias versus model misspecification.** Taken together, the clean synthetic benchmark "
        "(0.847 IoU, 100% firebreak containment at *τ* = 10^{−2}) and the smoldering misspecification test "
        "(0.506 vs. 0.656 IoU) define the operating envelope of hard architectural constraints. Hard "
        "constraints are preferable when domain laws are reliable and counterfactual interventions must be "
        "respected strictly; when real physical processes violate the encoded law (e.g., sub-surface "
        "smoldering recovery or non-local ember spotting), soft penalties or hybrid architectures that "
        "expose explicit source terms are necessary. Four main limitations bound our findings:"
    )
    add(p_body(p4_disc3), p4_disc3)

    lim1 = (
        "**Local receptive field and non-local ignitions.** Even at *K* = 32 internal substeps (3.97× "
        "compute), a contiguous 3×3 ignition gate cannot bridge disconnected ignitions across unburned gaps "
        "or long-range spotting (99.65% miss rate on the synthetic spotting suite; 0.035 vs. 0.070 PR-AUC on "
        "NDWS *d* > 32 km jumps)."
    )
    lim2 = (
        "**Indirect fuel initialization.** Although burned-pixel weak fuel supervision cuts 128×128 re-burn "
        "FP from 40.3% to 28.1% without external labels, initial fuel *u*_{0} remains an NDVI proxy that "
        "cannot distinguish surface fine fuels from canopy biomass or sub-surface duff."
    )
    lim3 = (
        "**Statistical power, oracle weather forcing, and baseline scope.** The 2020 WildfireSpreadTS test "
        "split contains 25 independent fires, so fire-level comparisons against GroupNorm U-Net, Tiled "
        "U-Net, and Unconstrained NCA remain suggestive after Holm correction. Five-day rollouts also use "
        "observed daily gridMET meteorology (oracle forcing), and autoregressive 2D U-Net carries no hidden "
        "state across days unlike NCAs; 4-fold cross-year evaluation, operational forecast weather forcing, "
        "and recurrent baselines (U-TAE [9], ConvLSTM [10]) remain future work."
    )
    lim4 = (
        "**Synthetic step-1 cold start.** Fair *p*_{*t*0} = 0.25 oversampling lifts FC-NCA's step-1 IoU from "
        "0.711 to 0.809 without hurting rollout accuracy, yet a 0.110 gap to Unconstrained NCA (0.919) "
        "remains due to cold hidden-state initialization (*c*_{0} = 0) and single-step consumption bounds."
    )
    add(p_hanging_item("(1)", lim1), lim1)
    add(p_hanging_item("(2)", lim2), lim2)
    add(p_hanging_item("(3)", lim3), lim3)
    add(p_hanging_item("(4)", lim4), lim4)

    # =========================================================================
    # 5. Conclusion
    # =========================================================================
    add(p_heading(1, "5. Conclusion"))
    p5_1 = (
        "Embedding non-negative monotonic fuel depletion and local ignition gating directly inside a compact "
        "3×3 Neural Cellular Automaton enforces physical invariants that post-hoc range clamping, monotonic "
        "clamping, and Soft-Penalty regularization fail to guarantee under out-of-distribution firebreak "
        "interventions. Across synthetic and multi-day satellite benchmarks, zero-shot grid-size transfer "
        "(synthetic 256×256 and WildfireSpreadTS 128×128) stems primarily from the local, position-invariant "
        "NCA inductive bias shared with Unconstrained NCA, outperforming full-grid, sliding-window Tiled, "
        "and Per-Pixel LayerNorm 2D U-Nets. Meanwhile, exact 0.00% fuel violations across all three "
        "environments and 100% firebreak containment across widths 1–3 (at *τ* = 10^{−2}) come directly from "
        "the hard constraint layer, and burned-pixel weak fuel supervision reduces WildfireSpreadTS 128×128 "
        "multi-day re-burn false positives from 40.3% to 28.1% while improving pooled PR-AUC to 0.177. "
        "Equally, our ablations define clear limits: local gating trails multi-scale CNNs on disconnected "
        "single-day NDWS jumps even at *K* = 32, and hard monotonicity caps accuracy when underlying physics "
        "include fuel recovery and smoldering (0.506 vs. 0.656 IoU). Future work should couple local FC-NCA "
        "dynamics with a sparse long-range spotting module placed upstream of the constraint layer so "
        "non-local ember ignitions can occur while local fuel-depletion bounds remain intact."
    )
    add(p_body(p5_1), p5_1)

    # =========================================================================
    # References ([1]-[23], verified primary sources, strict sequential order)
    # =========================================================================
    add(p_heading(1, "References"))
    refs = [
        'R. C. Rothermel, “A mathematical model for predicting fire spread in wildland fuels,” USDA Forest Service, Intermountain Forest and Range Experiment Station, Ogden, UT, USA, Res. Pap. INT-115, 1972.',
        'O. Ronneberger, P. Fischer, and T. Brox, “U-Net: Convolutional networks for biomedical image segmentation,” in *Proc. Int. Conf. Med. Image Comput. Comput.-Assist. Interv. (MICCAI)*, 2015, pp. 234–241, doi: 10.1007/978-3-319-24574-4_28.',
        'A. Mordvintsev, E. Randazzo, E. Niklasson, and M. Levin, “Growing neural cellular automata,” *Distill*, vol. 5, no. 2, Art. no. e23, 2020, doi: 10.23915/distill.00023.',
        'F. Huot, R. L. Hu, N. Goyal, T. Sankar, M. Ihme, and Y.-F. Chen, “Next day wildfire spread: A machine learning dataset to predict wildfire spreading from remote-sensing data,” *IEEE Trans. Geosci. Remote Sens.*, vol. 60, pp. 1–13, 2022, doi: 10.1109/TGRS.2022.3192974.',
        'S. Gerard, Y. Zhao, and J. Sullivan, “WildfireSpreadTS: A dataset of multi-modal time series for wildfire spread prediction,” in *Proc. Adv. Neural Inf. Process. Syst. (NeurIPS)*, Datasets and Benchmarks Track, vol. 36, 2023, pp. 74515–74529.',
        'M. A. Finney, “FARSITE: Fire Area Simulator, model development and evaluation,” USDA Forest Service, Rocky Mountain Research Station, Ogden, UT, USA, Res. Pap. RMRS-RP-4, 1998.',
        'A. Alexandridis, D. Vakalis, C. I. Siettos, and G. V. Bafas, “A cellular automata model for forest fire spread prediction: The case of the wildfire that swept through Spetses Island in 1990,” *Appl. Math. Comput.*, vol. 204, no. 1, pp. 191–201, 2008, doi: 10.1016/j.amc.2008.06.046.',
        'J. L. Hodges and B. Y. Lattimer, “Wildland fire spread modeling using convolutional neural networks,” *Fire Technol.*, vol. 55, no. 6, pp. 2115–2142, 2019, doi: 10.1007/s10694-019-00846-4.',
        'V. S. F. Garnot and L. Landrieu, “Panoptic segmentation of satellite image time series with convolutional temporal attention networks,” in *Proc. IEEE/CVF Int. Conf. Comput. Vis. (ICCV)*, 2021, pp. 4872–4881, doi: 10.1109/ICCV48922.2021.00483.',
        'X. Shi, Z. Chen, H. Wang, D.-Y. Yeung, W.-K. Wong, and W.-C. Woo, “Convolutional LSTM network: A machine learning approach for precipitation nowcasting,” in *Proc. Adv. Neural Inf. Process. Syst. (NeurIPS)*, vol. 28, 2015, pp. 802–810.',
        'A. D. Richardson, T. Antal, R. A. Blythe, and L. J. Schumacher, “Learning spatio-temporal patterns with neural cellular automata,” *PLOS Comput. Biol.*, vol. 20, no. 4, Art. no. e1011589, 2024, doi: 10.1371/journal.pcbi.1011589.',
        'E. Pajouheshgar, Y. Xu, and S. Süsstrunk, “Discovering partial differential equations with neural cellular automata,” *Artif. Life*, vol. 32, no. 1, pp. 4–22, 2026, doi: 10.1162/ARTL.a.454.',
        'M. Raissi, P. Perdikaris, and G. E. Karniadakis, “Physics-informed neural networks: A deep learning framework for solving forward and inverse problems involving nonlinear partial differential equations,” *J. Comput. Phys.*, vol. 378, pp. 686–707, 2019, doi: 10.1016/j.jcp.2018.10.045.',
        'K. Vogiatzoglou, C. Papadimitriou, V. Bontozoglou, and K. Ampountolas, “Physics-informed neural networks for parameter learning of wildfire spreading,” *Comput. Methods Appl. Mech. Eng.*, vol. 434, Art. no. 117545, 2025, doi: 10.1016/j.cma.2024.117545.',
        'T. Beucler, M. Pritchard, S. Rasp, J. Ott, P. Baldi, and P. Gentine, “Enforcing analytic constraints in neural networks emulating physical systems,” *Phys. Rev. Lett.*, vol. 126, no. 9, Art. no. 098302, 2021, doi: 10.1103/PhysRevLett.126.098302.',
        'P. L. Donti, D. Rolnick, and J. Z. Kolter, “DC3: A learning method for optimization with hard constraints,” in *Proc. Int. Conf. Learn. Represent. (ICLR)*, 2021.',
        'J. Richter-Powell, Y. Lipman, and R. T. Q. Chen, “Neural conservation laws: A divergence-free perspective,” in *Proc. Adv. Neural Inf. Process. Syst. (NeurIPS)*, vol. 35, 2022, pp. 38075–38088.',
        'D. Hansen, D. C. Maddix, S. Alizadeh, G. Gupta, and M. W. Mahoney, “Learning physical models that can respect conservation laws,” in *Proc. Int. Conf. Mach. Learn. (ICML)*, PMLR, vol. 202, 2023, pp. 12469–12510.',
        'Y. Wu and K. He, “Group normalization,” in *Proc. Eur. Conf. Comput. Vis. (ECCV)*, 2018, pp. 3–19, doi: 10.1007/978-3-030-01261-8_1.',
        'T.-Y. Lin, P. Goyal, R. Girshick, K. He, and P. Dollár, “Focal loss for dense object detection,” in *Proc. IEEE Int. Conf. Comput. Vis. (ICCV)*, 2017, pp. 2980–2988, doi: 10.1109/ICCV.2017.324.',
        'F. Milletari, N. Navab, and S.-A. Ahmadi, “V-Net: Fully convolutional neural networks for volumetric medical image segmentation,” in *Proc. 4th Int. Conf. 3D Vis. (3DV)*, 2016, pp. 565–571, doi: 10.1109/3DV.2016.79.',
        'F. Wilcoxon, “Individual comparisons by ranking methods,” *Biometrics Bull.*, vol. 1, no. 6, pp. 80–83, 1945, doi: 10.2307/3001968.',
        'S. Holm, “A simple sequentially rejective multiple test procedure,” *Scand. J. Stat.*, vol. 6, no. 2, pp. 65–70, 1979.',
    ]
    for i, r in enumerate(refs, start=1):
        add(p_reference(i, r))

    # =========================================================================
    # Appendix A: Exact Synthetic Simulator Equations
    # =========================================================================
    add(p_heading(1, "Appendix A. Exact Synthetic Simulator Formulations"))
    pa_1 = (
        "**Main Rothermel-inspired simulator.** Given static fields (*z*, *w*_{*x*}, *w*_{*y*}, *h*) ∈ "
        "[0, 1] × [−1, 1]^{2} × [0.05, 0.85], active fire *f*_{*t*} ∈ [0, 1], and remaining fuel "
        "*u*_{*t*} ∈ [0, 1], let 𝒩_{8} = {(Δ*y*, Δ*x*) ∈ {−1, 0, 1}^{2} \\ {(0, 0)}}, "
        "*d*_{*ij*} = √(Δ*y*^{2} + Δ*x*^{2}), (*û*_{*x*}, *û*_{*y*}) = (Δ*x* / *d*_{*ij*}, Δ*y* / *d*_{*ij*}), "
        "and *Z*_{*d*} = 4 + 2√2. Elevation uses *replicate* padding and fire uses zero padding. Each step "
        "computes directional wind and upslope factors (*c*_{*w*} = 0.90, *c*_{*s*} = 1.40), moisture-damped "
        "heat flux (*r*_{0} = 1.25, *c*_{*h*} = 1.40), neighborhood gating and effective drive "
        "(*τ*_{sim} = 10^{−4}, *α*_{heat} = 0.25, *θ*_{ign} = 0.015), and irreversible fuel consumption "
        "(*k*_{*b*} = 0.60, *δ*_{sim} = 0.32):"
    )
    add(p_body(pa_1), pa_1)

    main_eqs, mis_eqs = make_appendix_a_equations()
    for eq_xml in main_eqs:
        add(eq_xml)

    pa_2 = (
        "**Model-misspecification simulator.** To test hard constraints when true physics violate monotonic "
        "fuel depletion and surface-neighbor gating, the misspecified simulator applies Eqs. (A1)–(A5) and "
        "then adds two strictly Markovian perturbations inside burned scars (bare rock satisfies *u* = 0; "
        "unburned forest satisfies *u*_{0} ≥ 0.253 > *u*_{cap}). With *u*_{rec} = *u*_{cap}(1 − 0.3*h*), "
        "scar mask 𝒮_{*t*} = 𝕀(*u*_{*t*} > *ε*_{rock}) · 𝕀(*u*_{*t*+1}^{base} < *u*_{rec}) · "
        "𝕀(*f*_{*t*} < *f*_{rec}), and smoldering zone "
        "𝒵_{*t*} = 𝕀(*u*_{min} < *u*_{*t*+1} < *u*_{max}) · 𝕀(*f*_{*t*} < *f*_{smold}) using parameters "
        "*u*_{cap} = 0.24, *ρ*_{rec} = 0.20, *f*_{rec} = 0.22, *ε*_{rock} = 10^{−6}, *ρ*_{smold} = 4.50, "
        "*u*_{min} = 0.08, *u*_{max} = 0.24, *f*_{smold} = 0.18, and *w*_{min} = 0.15:"
    )
    add(p_body(pa_2), pa_2)

    for eq_xml in mis_eqs:
        add(eq_xml)

    # =========================================================================
    # Appendix B: Extended Synthetic Ablation Tables
    # =========================================================================
    add(p_heading(1, "Appendix B. Extended Synthetic Ablation Tables"))

    # Table B1: Post-hoc clamping (range & monotonic)
    add(
        p_table_caption(
            "Table B1.",
            "Post-hoc range clamping (clamp(0, 1)) and monotonic clamping (clamp(0, *u*_{*t*})) ablation "
            "(3 seeds: 42–44, mean ± std). Firebreak columns report containment (%) / strip regrowth (%).",
        )
    )
    tb1_headers = ["Model", "64×64 IoU", "256×256 IoU", "64×64\nNeg. / Inc. (%)", "FB W1", "FB W2", "FB W3"]
    tb1_rows = [
        ["FC-NCA (Proposed, *τ* = 10^{−4})", "0.841 ± 0.010", "0.836 ± 0.007", "0.00 / 0.00", "77.1 / 0.0", "100.0 / 0.0", "100.0 / 0.0"],
        ["Unc. NCA (unclamped)", "0.841 ± 0.009", "0.809 ± 0.027", "5.39 / 28.05", "4.2 / 72.1", "58.3 / 63.8", "70.8 / 71.8"],
        ["Unc. NCA + clamp(0, 1)", "0.833 ± 0.009", "0.802 ± 0.017", "0.00 / 25.97", "4.2 / 80.2", "31.3 / 70.9", "66.7 / 75.7"],
        ["Unc. NCA + mono. clamp", "0.829 ± 0.005", "0.798 ± 0.020", "0.00 / 0.00", "6.3 / 0.0", "37.5 / 0.0", "64.6 / 0.0"],
        ["2D U-Net (unclamped)", "0.763 ± 0.011", "0.637 ± 0.155", "9.44 / 21.26", "0.0 / 56.4", "75.0 / 51.8", "89.6 / 60.3"],
        ["2D U-Net + clamp(0, 1)", "0.755 ± 0.025", "0.679 ± 0.113", "0.00 / 18.84", "0.0 / 62.2", "68.8 / 57.0", "87.5 / 65.0"],
        ["2D U-Net + mono. clamp", "0.756 ± 0.025", "0.659 ± 0.143", "0.00 / 0.00", "0.0 / 0.0", "72.9 / 0.0", "87.5 / 0.0"],
    ]
    add(
        make_table(
            tb1_headers,
            tb1_rows,
            [2460, 1180, 1180, 1340, 1020, 1060, 1058],
            ["left", "right", "right", "right", "right", "right", "right"],
            font_sz=13,
            section_breaks=(1, 4),
            cell_pad_lr=36,
        )
    )

    # Table B2: Fair p_t0 = 0.25 across all 3 synthetic models
    add(
        p_table_caption(
            "Table B2.",
            "Fair *p*_{*t*0} = 0.25 oversampling applied across all three synthetic architectures (3 seeds: "
            "42–44, mean ± std). Firebreak column lists containment (%) across widths 1 / 2 / 3.",
        )
    )
    tb2_headers = ["Model", "*p*_{*t*0}", "*t* = 1 IoU (P / R)", "64×64 IoU", "256×256 IoU", "64×64 Neg. / Inc. (%)", "FB W1 / W2 / W3 (%)"]
    tb2_rows = [
        ["FC-NCA", "0.00", "0.711 ± 0.005 (0.998 / 0.712)", "0.841 ± 0.010", "0.836 ± 0.007", "0.00 / 0.00", "77.1 / 100.0 / 100.0"],
        ["FC-NCA", "0.25", "0.809 ± 0.052 (0.984 / 0.820)", "**0.844 ± 0.008**", "**0.844 ± 0.004**", "**0.00 / 0.00**", "**77.1 / 100.0 / 100.0**"],
        ["Unc. NCA", "0.00", "0.937 ± 0.019 (0.943 / 0.993)", "0.841 ± 0.009", "0.809 ± 0.027", "5.39 / 28.05", "4.2 / 58.3 / 70.8"],
        ["Unc. NCA", "0.25", "0.919 ± 0.020 (0.919 / 1.000)", "0.838 ± 0.002", "0.796 ± 0.017", "5.63 / 29.64", "4.2 / 47.9 / 62.5"],
        ["2D U-Net (GN)", "0.00", "0.950 ± 0.010 (0.973 / 0.975)", "0.763 ± 0.011", "0.637 ± 0.155", "9.44 / 21.26", "0.0 / 75.0 / 89.6"],
        ["2D U-Net (GN)", "0.25", "**0.955 ± 0.007** (0.964 / 0.990)", "0.776 ± 0.006", "0.723 ± 0.024", "7.03 / 31.90", "4.2 / 70.8 / 89.6"],
    ]
    add(
        make_table(
            tb2_headers,
            tb2_rows,
            [1180, 500, 2120, 1140, 1140, 1340, 1878],
            ["left", "right", "right", "right", "right", "right", "right"],
            font_sz=12,
            section_breaks=(2, 4),
            cell_pad_lr=30,
        )
    )

    # Table B3: Ignition gate tau sweep + retrained
    add(
        p_table_caption(
            "Table B3.",
            "Ignition gate threshold *τ* ablation on FC-NCA (3 seeds: 42–44, mean ± std): inference-time "
            "sweep on baseline weights plus 3-seed retrained verification at *τ* = 10^{−2}. All rows maintain "
            "0.00% negative fuel, 0.00% fuel increase, and 0.0% strip regrowth.",
        )
    )
    tb3_headers = ["Mode", "*τ*", "*t* = 1 IoU", "64×64 IoU", "256×256 IoU", "W1 Contain (%)", "W1 Bleed (cells)", "W2 / W3 (%)"]
    tb3_rows = [
        ["Inference sweep", "10^{−4}", "0.711 ± 0.005", "0.841 ± 0.010", "0.836 ± 0.007", "77.1 ± 3.6", "62.3 ± 14.1", "100.0 / 100.0"],
        ["Inference sweep", "10^{−3}", "0.711 ± 0.005", "0.841 ± 0.009", "0.836 ± 0.007", "89.6 ± 3.6", "30.2 ± 13.3", "100.0 / 100.0"],
        ["Inference sweep", "10^{−2}", "0.711 ± 0.005", "0.837 ± 0.007", "0.824 ± 0.005", "**100.0 ± 0.0**", "**0.0 ± 0.0**", "100.0 / 100.0"],
        ["Inference sweep", "5×10^{−2}", "0.711 ± 0.005", "0.816 ± 0.007", "0.796 ± 0.005", "**100.0 ± 0.0**", "**0.0 ± 0.0**", "100.0 / 100.0"],
        ["Inference sweep", "0.10", "0.711 ± 0.005", "0.789 ± 0.007", "0.766 ± 0.006", "**100.0 ± 0.0**", "**0.0 ± 0.0**", "100.0 / 100.0"],
        ["Inference sweep", "0.15", "0.711 ± 0.005", "0.740 ± 0.013", "0.715 ± 0.011", "**100.0 ± 0.0**", "**0.0 ± 0.0**", "100.0 / 100.0"],
        ["Retrained (3 seeds)", "10^{−2}", "**0.712 ± 0.002**", "**0.847 ± 0.004**", "**0.839 ± 0.001**", "**100.0 ± 0.0**", "**0.0 ± 0.0**", "**100.0 / 100.0**"],
    ]
    add(
        make_table(
            tb3_headers,
            tb3_rows,
            [1480, 740, 1140, 1160, 1160, 1160, 1200, 1258],
            ["left", "right", "right", "right", "right", "right", "right", "right"],
            font_sz=13,
            section_breaks=(6,),
            cell_pad_lr=34,
        )
    )

    # Table B4: Spotting failure suite
    add(
        p_table_caption(
            "Table B4.",
            "Paired 20-episode long-range ember spotting failure suite (64×64, 32 steps, seed offset 40000, "
            "spotting rate *p*_{spot} = 0.04, 5–10 cell downwind jumps; 3 seeds: 42–44, mean ± std). No model "
            "was trained on spotting trajectories.",
        )
    )
    tb4_headers = ["Model", "Clean Suite IoU", "Spotting IoU", "IoU Drop", "Spot-Fire Miss Rate (%)"]
    tb4_rows = [
        ["FC-NCA (Proposed)", "0.844 ± 0.004", "0.469 ± 0.001", "0.375 ± 0.005", "99.65 ± 0.19"],
        ["Unconstrained NCA", "0.848 ± 0.005", "0.479 ± 0.005", "0.369 ± 0.009", "99.59 ± 0.15"],
        ["2D U-Net (GN)", "0.775 ± 0.021", "0.455 ± 0.007", "0.319 ± 0.017", "98.79 ± 1.13"],
        ["Rule-Based CA", "0.725", "0.439", "0.286", "97.86"],
    ]
    add(
        make_table(
            tb4_headers,
            tb4_rows,
            [2400, 1720, 1720, 1620, 1838],
            ["left", "right", "right", "right", "right"],
            font_sz=14,
            cell_pad_lr=48,
        )
    )

    # =========================================================================
    # Appendix C: Interactive Browser Workbench
    # =========================================================================
    add(p_heading(1, "Appendix C. Interactive Browser Workbench"))
    pc_1 = (
        "To inspect spatial error patterns and mid-rollout firebreak interventions across all three "
        "benchmarks, we developed a browser-based inspection workbench (Figure 5). A FastAPI backend steps "
        "each model on the GPU and streams raw fire and fuel grids over WebSocket to a client canvas that "
        "switches directly among the synthetic simulator, NDWS (1 km), and WildfireSpreadTS (375 m, 64×64 "
        "and 128×128). Predictions are colored against ground truth (red for true positives, blue for false "
        "positives, orange for missed active cells), overlaid with elevation contours and 4-step fire-front "
        "outlines. Users can rewind rollouts, paint custom firebreaks or ignitions on the map, and resume "
        "from that modified state. Beneath the map, the *Fuel below zero* timeline plots cells with negative "
        "fuel per model across rollout steps and doubles as an interactive scrubber, with FC-NCA remaining "
        "at zero throughout."
    )
    add(p_body(pc_1), pc_1)

    add(p_image("rId12", Path("paper/figures/demo_workbench.png"), 5, width_emu=4600000))
    add(
        p_figure_caption(
            "Figure 5.",
            "Interactive workbench at step 24 of a 64×64 synthetic scenario (seed 42). The map colors FC-NCA "
            "against the ground-truth simulator; the right rail reports per-model IoU and negative-fuel "
            "counts, and the bottom *Fuel below zero* timeline plots negative-fuel cells per step (2D U-Net: "
            "473, Unconstrained NCA: 162, FC-NCA: 0 cells).",
        )
    )

    return els, texts


def verify_prose(texts: Sequence[str], n_refs: int) -> None:
    joined = "\n".join(texts)
    low = joined.lower()
    assert "\u2014" not in joined, "Found forbidden em-dash!"
    for w in BANNED_WORDS:
        assert w not in low, f"Found banned LLM word: {w!r}"
    for art in FORBIDDEN_ARTIFACTS:
        assert art not in low, f"Found forbidden artifact/old name: {art!r}"
    allowed_sig = (
        "paired significance tests",
        "only comparisons against per-pixel ln u-net reach statistical significance after holm",
        "no fire-level difference reaches statistical significance",
    )
    for m in re.finditer(r"significan\w*", low):
        ctx = joined[max(0, m.start() - 100) : min(len(joined), m.end() + 100)]
        assert any(ok in ctx.lower() for ok in allowed_sig), f"Disallowed significance wording: {ctx!r}"
    seen: List[int] = []
    for m in re.finditer(r"\[(\d+)\]", joined):
        num = int(m.group(1))
        assert 1 <= num <= n_refs, f"Out-of-range citation [{num}]"
        if num not in seen:
            seen.append(num)
    expected = list(range(1, n_refs + 1))
    assert seen == expected, f"Citation first-appearance order mismatch: got {seen}, expected {expected}"
    print(f"Verified sequential citations [1]..[{n_refs}], zero em-dashes, zero banned words, zero forbidden names, strict significance.", flush=True)


def verify_arithmetic(texts: Sequence[str]) -> None:
    """Confirm every reported relative percentage matches displayed rounded table values."""
    checks = [
        ("WSTS 128 baseline PR-AUC +16.3%", round((0.171 - 0.147) / 0.147 * 100, 1), 16.3),
        ("WSTS 128 baseline IoU +29.6%", round((0.149 - 0.115) / 0.115 * 100, 1), 29.6),
        ("WSTS 64->128 FC-NCA F1 -4.8%", round((0.260 - 0.273) / 0.273 * 100, 1), -4.8),
        ("WSTS 64->128 GN U-Net F1 -19.8%", round((0.207 - 0.258) / 0.258 * 100, 1), -19.8),
        ("WSTS 128 weak-fuel PR-AUC +20.4%", round((0.177 - 0.147) / 0.147 * 100, 1), 20.4),
        ("WSTS 128 weak-fuel F1 +30.9%", round((0.271 - 0.207) / 0.207 * 100, 1), 30.9),
        ("WSTS 128 weak-fuel IoU +36.5%", round((0.157 - 0.115) / 0.115 * 100, 1), 36.5),
        ("NDWS local PR-AUC 93.9%", round(0.341 / 0.363 * 100, 1), 93.9),
        ("Synthetic LN U-Net drop -13.5%", round((0.566 - 0.654) / 0.654 * 100, 1), -13.5),
        ("Synthetic GN U-Net drop -16.5%", round((0.637 - 0.763) / 0.763 * 100, 1), -16.5),
        ("Synthetic Tiled latency ratio 12.1x", round(254.7 / 21.1, 1), 12.1),
        ("Holm M=12 min adj p 0.0672", round(0.0056 * 12, 4), 0.0672),
    ]
    for name, got, want in checks:
        assert got == want, f"Arithmetic mismatch for {name}: got {got}, expected {want}"
    joined = "\n".join(texts)
    for stale in ("16.8%", "29.4%", "94.1%", "13.4%", "19.7%", "5.0% F1"):
        assert stale not in joined, f"Found stale unrounded percentage in prose: {stale!r}"
    print(f"Verified {len(checks)} display-number arithmetic checks and zero stale percentages.", flush=True)


def verify_full_xml(doc_xml: str) -> None:
    root = ET.fromstring(doc_xml.encode("utf-8"))
    ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
    all_text = " ".join(t.text or "" for t in root.findall(".//w:t", ns))
    assert "\u2014" not in all_text, "Found forbidden em-dash in full document XML!"
    low = all_text.lower()
    for w in BANNED_WORDS:
        assert w not in low, f"Found banned LLM word in full document XML: {w!r}"
    for art in FORBIDDEN_ARTIFACTS:
        assert art not in low, f"Found forbidden artifact/old name in full document XML: {art!r}"
    assert "[YOUR_ACADEMIC_EMAIL]" in all_text, "Missing [YOUR_ACADEMIC_EMAIL] placeholder!"
    # Verify no raw underscore outside DOIs and explicit [YOUR_ACADEMIC_EMAIL] placeholder
    cleaned = re.sub(r"doi:\s*\S+", "", all_text).replace("[YOUR_ACADEMIC_EMAIL]", "")
    assert "_" not in cleaned, f"Found raw underscore outside DOI/placeholder: {cleaned[cleaned.find('_')-20:cleaned.find('_')+20]!r}"
    print("Verified full document XML: zero em-dashes, zero banned words, zero raw underscores outside DOIs/placeholder.", flush=True)


def verify_figure_source(fig_script: Path) -> None:
    src = fig_script.read_text(encoding="utf-8")
    assert "fig.suptitle" not in src, "Redundant fig.suptitle must be removed from all figures!"
    for lineno, line in enumerate(src.splitlines(), start=1):
        if any(k in line for k in ("set_title", "set_xlabel", "set_ylabel")):
            for lit in re.findall(r'"([^"]*)"', line):
                outside_math = re.sub(r"\$[^$]*\$", "", lit)
                assert "_" not in outside_math, f"Raw underscore in figure text at {fig_script}:{lineno}: {lit!r}"
    print("Verified figure generator script: zero suptitles, zero raw underscores outside mathtext.", flush=True)


def main() -> None:
    template_docx = Path("paper/fc_nca_rapor.docx")
    out_docx = Path("paper/fc_nca_paper.docx")
    assert template_docx.exists(), f"OOXML template missing: {template_docx}"

    verify_figure_source(Path("src/experiments/make_paper_figures.py"))
    elements, plain_texts = build_body_elements()
    verify_prose(plain_texts, n_refs=23)
    verify_arithmetic(plain_texts)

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
