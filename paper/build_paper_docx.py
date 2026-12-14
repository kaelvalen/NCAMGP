"""Build the publication-grade English manuscript paper/fc_nca_paper.docx (v5)
integrating all Phase A and Round 1-5 verified experimental results (complete 2x2
architecture x constraint matrix, FLOPs/latency audit, theta_u sensitivity, and
substep WSTS firebreak diagnostic), 300-DPI unified-palette figures, and Appendices A-C.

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
    "<cp:revision>6</cp:revision>"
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


def m_sum(sub_xml: str, sup_xml: str, body_xml: str) -> str:
    return (
        '<m:nary><m:naryPr><m:chr m:val="∑"/><m:limLoc m:val="subSup"/></m:naryPr>'
        f"<m:sub>{sub_xml}</m:sub><m:sup>{sup_xml}</m:sup><m:e>{body_xml}</m:e></m:nary>"
    )


def make_reburn_equation() -> str:
    b_d = m_sub("ℬ", "d")
    inner_sum = m_sum(
        m_r("x ∈ ") + b_d,
        "",
        m_op("𝕀") + m_r("(") + m_sub("p", "d") + m_r("(x) ≥ ") + m_sub("θ", "val", sub_plain=True) + m_r(")"),
    )
    num = m_sum(m_r("d = 1"), m_r("T"), inner_sum)
    den = m_sum(m_r("d = 1"), m_r("T"), m_r("|") + b_d + m_r("|"))
    eq = m_r("= 100 ⋅ ") + m_frac(num, den)
    return p_omml_eq(eq, 4, prefix_text="Re-burn FP (%) ")


def make_appendix_a_equations() -> Tuple[List[str], List[str], List[str]]:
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
    a6 = (
        m_sub("u", "t+1")
        + m_r(" = ")
        + m_op("clamp")
        + m_r("(")
        + m_sub_sup("u", "t+1", "base", sup_plain=True)
        + m_r(" + ")
        + m_sub("ρ", "rec", sub_plain=True)
        + m_sub_sup("M", "t", "scar", sup_plain=True)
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
    a8 = (
        m_sub("u", "t+1")
        + m_r(" = ")
        + m_op("clamp")
        + m_r("(")
        + m_sub_sup("u", "t+1", "base", sup_plain=True)
        + m_r(" + ")
        + m_sub("ρ", "rec,B", sub_plain=True)
        + m_r("(0.3 + 0.7h)")
        + m_sub_sup("M", "t", "B", sup_plain=True)
        + m_op("max")
        + m_r("(0, ")
        + m_sub("u", "rec,B", sub_plain=True)
        + m_r(" − ")
        + m_sub_sup("u", "t+1", "base", sup_plain=True)
        + m_r("), 0, 1)")
    )
    a9 = (
        m_sub("f", "t+1")
        + m_r(" = ")
        + m_op("clamp")
        + m_r("(")
        + m_sub_sup("f", "t+1", "base", sup_plain=True)
        + m_r(" + ")
        + m_sub("ρ", "reb", sub_plain=True)
        + m_sub_sup("𝒵", "t", "B", sup_plain=True)
        + m_r("(0.35 + 4‖∇z‖)(0.25 + ‖w‖)")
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
    mis_a_eqs = [p_omml_eq(a6, "A6", keep_next=True), p_omml_eq(a7, "A7")]
    mis_b_eqs = [p_omml_eq(a8, "A8", keep_next=True), p_omml_eq(a9, "A9")]
    return main_eqs, mis_a_eqs, mis_b_eqs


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
            f'<w:tcMar><w:top w:w="36" w:type="dxa"/><w:left w:w="{cell_pad_lr}" w:type="dxa"/>'
            f'<w:bottom w:w="36" w:type="dxa"/><w:right w:w="{cell_pad_lr}" w:type="dxa"/></w:tcMar>'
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
    add(p_center("23291164@ogrenci.ankara.edu.tr", sz=19, before=20, after=40))
    add(p_center("December 2026 (Preview Draft)", sz=20, before=40, after=240))

    add(p_center("Abstract", sz=22, bold=True, after=100))
    abs_txt = (
        "Autoregressive neural wildfire models achieve strong short-horizon accuracy but obey no fuel "
        "conservation or locality constraints, and spatial normalization (GroupNorm) degrades zero-shot "
        "transfer to larger grids. We propose a Fuel-Constrained Neural Cellular Automaton (FC-NCA, "
        "15,048–21,192 parameters) embedding non-negative monotonic fuel depletion and local ignition gating "
        "inside a 3×3 update rule, and evaluate a 2×2 design pairing NCAs and unnormalized (No-Norm) 2D "
        "U-Nets with post-hoc versus train-time geodesic fuel-reachability masking. Removing GroupNorm cures "
        "U-Net's resolution drop on synthetic (0.872 64×64 IoU) and WildfireSpreadTS (0.208 64×64 PR-AUC) "
        "grids, and train-time reachability masking elevates No-Norm U-Net to 0.897 synthetic IoU (64×64 and "
        "256×256) and 0.183 pooled 128×128 WildfireSpreadTS PR-AUC with 0.00% firebreak breach. With "
        "12.7×–17.7× fewer parameters (a memory-footprint advantage, though multi-substep NCAs incur higher "
        "satellite FLOPs and latency than daily U-Nets), FC-NCA outperforms post-hoc masked Unconstrained "
        "NCA on both satellite benchmarks and matches Train-Time Masked No-Norm U-Net on WildfireSpreadTS "
        "fire-level averages (*N* = 25, *p* ≥ 0.57). On single-day NDWS, unmasked U-Net leads (0.269 vs. "
        "0.244 PR-AUC), while Train-Time Masked No-Norm U-Net (*K* = 8) also drops to 0.244. Under two "
        "misspecification regimes, strict monotonicity caps accuracy unless extended with a "
        "simulator-agnostic scar-gated recovery head (+131 parameters)."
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
        "Surface wildfire spread is a local physical process: cells ignite from heat transferred by burning "
        "neighbors, at rates shaped nonlinearly by wind, terrain slope, fuel load, and fuel moisture [1]. "
        "Autoregressive error accumulation is the main forecasting obstacle because each predicted state "
        "becomes the initial condition of the next step, allowing small errors to compound over multi-step "
        "horizons. Standard convolutional models such as 2D U-Net [2] carry two structural vulnerabilities: "
        "their outputs violate fuel physics (driving remaining fuel negative or regrowing fuel inside cleared "
        "firebreaks), and spatial normalization layers (GroupNorm) couple activations to training-chip fire "
        "density, degrading zero-shot transfer from 64×64 to 128×128 or 256×256 grids."
    )
    add(p_body(p1_1), p1_1)

    p1_2 = (
        "We test whether embedding non-negative monotonic fuel depletion and local ignition gating directly "
        "inside a compact 3×3 Neural Cellular Automaton (NCA) update rule eliminates physical violations, "
        "and we systematically separate architecture (compact NCA vs. 2D U-Net), normalization (GroupNorm "
        "vs. No-Norm), and constraint enforcement (unmasked vs. post-hoc vs. train-time geodesic "
        "reachability masking). Our three main findings and artifacts are:"
    )
    add(p_body(p1_2), p1_2)

    c_1 = (
        "**Hard local fuel-depletion layer and cross-architecture 2×2 verification.** FC-NCA embeds a "
        "three-step constraint layer inside a 3×3 NCA [3], guaranteeing zero negative fuel, zero fuel "
        "regrowth, and 100.0% containment across synthetic firebreaks (widths 1–3 at validation-selected "
        "*τ* = 10^{−2}) and clean 128×128 satellite firebreaks. Completing the 2×2 design with post-hoc and "
        "train-time geodesic reachability masking on No-Norm 2D U-Net shows that train-time gating transfers "
        "across architectures (lifting No-Norm U-Net to 0.897/0.897 synthetic IoU and 0.183/0.278 pooled "
        "128×128 WildfireSpreadTS PR-AUC/F1 with 0.00% firebreak breach), while within the compact NCA "
        "family train-time coupling outperforms post-hoc masking on both satellite benchmarks."
    )
    c_2 = (
        "**Controlled separation of normalization, compute, reach, and misspecification.** Removing "
        "GroupNorm cures U-Net's resolution drop on synthetic (0.637 → 0.846 IoU) and WildfireSpreadTS "
        "(0.147 → 0.183 PR-AUC); FC-NCA cuts parameter footprint 12.7×–17.7× and synthetic FLOPs 4.16×, "
        "whereas multi-substep satellite NCAs require 1.98×–2.35× more FLOPs and higher batched latency "
        "than daily U-Nets. On NDWS [4], imposing *K* = 8 reachability on No-Norm U-Net drops its pooled "
        "PR-AUC to 0.244 (matching FC-NCA's 0.244), isolating the *K*-step cone as the ceiling. Across two "
        "non-monotonic simulators, a simulator-agnostic Scar-Gated Hybrid (+131 params) ranks first across "
        "all initializations (0.666–0.671 and 0.813–0.818 IoU) with zero negative fuel or unburned ignition."
    )
    c_3 = (
        "**Burned-pixel weak fuel supervision and reproducible artifacts.** On WildfireSpreadTS [5], "
        "auxiliary fuel depletion over observed training fire history cuts 128×128 re-burn false positives "
        "from 40.3% to 28.1% (32.0% at matched baseline recall, lifting inside-scar PR-AUC 0.306 → 0.329; "
        "No-Norm U-Net retains lower re-burn FP at matched No-Norm recall) while lifting pooled PR-AUC "
        "0.171 → 0.177 (fire-level differences against strong baselines remain suggestive after Holm "
        "correction). Code, manifests, simulators, and an interactive workbench are publicly released."
    )
    add(p_hanging_item("(1)", c_1), c_1)
    add(p_hanging_item("(2)", c_2), c_2)
    add(p_hanging_item("(3)", c_3), c_3)

    # =========================================================================
    # 2. Related Work
    # =========================================================================
    add(p_heading(1, "2. Related Work"))
    p2_1 = (
        "Classical wildfire modeling rests on semi-empirical physics: Rothermel [1] formulated surface spread "
        "rate from fuel load, moisture, wind, and slope, and FARSITE [6] embedded it in a Huygens-principle "
        "simulator. Discrete cellular automata capture the same local dynamics (Alexandridis et al. [7]), "
        "and Hodges and Lattimer [8] trained CNNs as fast Rothermel surrogates. Satellite benchmarks recast "
        "spread as image-to-image forecasting: Huot et al. [4] introduced 1 km single-day NDWS, and Gerard "
        "et al. [5] released 375 m multi-day WildfireSpreadTS, evaluated with 2D U-Net [2], U-TAE [9], and "
        "ConvLSTM [10]. Existing satellite benchmarks score mask overlap without testing fuel consistency, "
        "counterfactual firebreaks, or zero-shot resolution transfer."
    )
    add(p_body(p2_1), p2_1)

    p2_2 = (
        "Neural Cellular Automata [3] apply one shared local network per cell, transferring across grid "
        "sizes; Richardson et al. [11] extended NCAs to spatiotemporal reaction-diffusion dynamics. In "
        "physics-guided learning, physics-informed neural networks (PINNs) [12], including wildfire "
        "parameter-learning variants [13], add soft PDE-residual penalties that do not guarantee constraint "
        "satisfaction out of distribution. Hard-constrained architectures address this directly via analytic "
        "projection (Beucler et al. [14]), differentiable completion and correction (DC3 [15]), "
        "divergence-free neural conservation laws (Richter-Powell et al. [16]), and distribution projection "
        "(ProbConserv [17]). FC-NCA embeds hard monotonic fuel-depletion and local ignition inequalities "
        "inside a 3×3 NCA update rule and benchmarks them against both post-hoc and train-time geodesic "
        "reachability masking on unnormalized CNNs."
    )
    add(p_body(p2_2), p2_2)

    # =========================================================================
    # 3. Methodology
    # =========================================================================
    add(p_heading(1, "3. Methodology"))
    add(p_heading(2, "3.1 State Representation and Local Perception"))
    p3_1 = (
        "Each cell (*i*, *j*) stores active fire *f*_{*t*} ∈ [0, 1], remaining fuel *u*_{*t*} ∈ [0, 1] "
        "(*u*_{0} ∈ [0, 1]), and six hidden channels *c*_{*t*} initialized at *c*_{0} = 0 and updated via "
        "the contractive rule *c*_{*t*+1} = 0.7*c*_{*t*} + 0.3 tanh(Δ*c*_{*t*}), keeping *c*_{*t*} ∈ (−1, 1) "
        "over arbitrary horizons. Immutable environmental forcing adds 4 static channels on synthetic "
        "(elevation, two wind components, moisture), 11 on NDWS (elevation, wind, specific humidity, ERC, "
        "PDSI, min/max temperature, precipitation, population, day-*t* valid mask), and 16 on "
        "WildfireSpreadTS (7 static terrain/landcover plus 9 daily meteorology/validity channels). Four fixed "
        "3×3 depthwise filters per channel (identity, Sobel-*x*/8, Sobel-*y*/8, Laplacian/8; *replicate* "
        "padding on static/fuel and zero padding on fire/hidden) produce a perception vector (*C*_{perc} = "
        "48, 76, or 96) fed to a shared 1×1 MLP (*C*_{perc} → 128 → 64 → 8, SiLU), totaling 15,048 "
        "(synthetic), 18,632 (NDWS), or 21,192 (WildfireSpreadTS) parameters."
    )
    add(p_body(p3_1), p3_1)

    add(p_heading(2, "3.2 Hard Physical Constraint Layer"))
    p3_3 = (
        "Let *z*_{0} and *z*_{1} be the first two MLP logits, yielding burn fraction *r*_{*t*} = σ(*z*_{0}) "
        "∈ (0, 1) and decay *δ*_{*t*} = σ(*z*_{1}) ∈ (0, 1). FC-NCA updates every cell (*i*, *j*) via:"
    )
    add(p_body(p3_3), p3_3)

    for eq_xml in make_core_equations():
        add(eq_xml)

    p3_4 = (
        "Here *τ* = 10^{−2} is our unified ignition gate selected on a disjoint validation firebreak suite "
        "(Section 4.1.2; sweep across [10^{−4}, 0.15] in Table B3), 𝒩_{3×3}(*i*, *j*) is the 3×3 Moore "
        "neighborhood, and 𝕀(·) is the indicator function. Because Eq. (1) is discontinuous, *m*_{*t*} acts "
        "as a detached binary gate (*stop-gradient*): gradients flow through *r*_{*t*}, *u*_{*t*}, "
        "*δ*_{*t*}, and *f*_{*t*} where *m*_{*t*} = 1 and vanish where *m*_{*t*} = 0. Eqs. (1)–(3) do not "
        "conserve *u*_{*t*} + *f*_{*t*} (fire decays via *δ*_{*t*}*f*_{*t*} and upper clipping); instead, "
        "they enforce three hard inequalities regardless of learned weights: (i) *u*_{*t*+1} ≥ 0, (ii) "
        "monotonicity *u*_{*t*+1} ≤ *u*_{*t*}, and (iii) zero spontaneous ignition where *m*_{*t*} = 0. "
        "Parameter-matched **Unconstrained NCA** removes only Eqs. (1)–(3), applying additive increments "
        "*f*_{*t*+1} = clamp(*f*_{*t*} + *δf*_{*t*}, 0, 1) and *u*_{*t*+1} = *u*_{*t*} + *δu*_{*t*}."
    )
    add(p_body(p3_4), p3_4)

    add(p_heading(2, "3.3 Unified Specification, 2×2 Controls, Training, and Availability"))
    p3_spec = (
        "**Unified FC-NCA (Final) specification.** Across all main tables, **FC-NCA (Final)** uses gate "
        "*τ* = 10^{−2} paired with each benchmark's task setup: *p*_{*t*0} = 0.25 initial-window oversampling "
        "on synthetic rollouts (15,048 params), *K* = 8 substeps on NDWS (18,632 params), and burned-pixel "
        "weak fuel depletion (*λ*_{dep} = 1.0) on WildfireSpreadTS (21,192 params). Component ablations "
        "(*τ* = 10^{−4}, *p*_{*t*0} = 0, *λ*_{dep} = 0, *K* ∈ {16, 32}) are labeled explicitly."
    )
    add(p_body(p3_spec), p3_spec)

    p3_6 = (
        "**Baselines and 2×2 reachability controls.** We compare against Persistence, validation-calibrated "
        "Rule-Based CA (synthetic), Soft-Penalty Unconstrained NCA (*λ*_{phys} = 1.0 on ReLU(−*u*) + "
        "ReLU(*u*_{*t*+1} − *u*_{*t*}), distinct from PDE-residual PINNs [12]), and a two-level 2D U-Net [2] "
        "(widths 24 → 48 → 96 → 48 → 24, double 3×3 convs, GroupNorm(8) [18], SiLU, bilinear upsampling; "
        "266,690 / 268,177 / 269,257 params; larger recurrent baselines U-TAE [9] and ConvLSTM [10] are left "
        "to future work under our 8 GB GPU budget). To isolate normalization and constraint coupling cleanly, "
        "we evaluate: (a) sliding-window Tiled 2D U-Net (64×64 tiles, stride 32, cosine blending); (b) "
        "Per-Pixel LayerNorm 2D U-Net (exactly invariant to (*H*, *W*)); (c) **No-Norm 2D U-Net** (identity "
        "normalization with conv biases: 266,210 synthetic, 267,697 NDWS, 268,777 WSTS params); (d) **Native "
        "128×128** GroupNorm and No-Norm U-Nets trained on all 632 full 128×128 WSTS crops (30 epochs); and "
        "(e) **Geodesic Fuel-Reachability Masking** (*R*_{*K*}, *τ* = 10^{−2}, exact *K*-step 3×3 Moore "
        "dilation over *u* > 10^{−6} from *f* > *τ*), applied both **post-hoc** (zero retraining) and "
        "**train-time** (detached binary gate inside the BPTT loop on No-Norm 2D U-Net) to complete the 2×2 "
        "architecture × constraint matrix. On synthetic rollouts, reachability masking pairs *R*_{1} with "
        "monotonic fuel clamping (yielding 0.00% fuel violations), whereas on single-day NDWS it applies a "
        "fire-only *R*_{*K*} cone mask (leaving Unconstrained NCA's unsupervised fuel channel unchanged)."
    )
    add(p_body(p3_6), p3_6)

    p3_7 = (
        "**Training and availability.** Synthetic models train with multi-step BPTT (horizon 4 → 8 → 16 at "
        "epochs 0, 20, 45) minimizing Focal-BCE [19], Soft Dice [20], and fuel MSE. Satellite models train "
        "with masked Focal-BCE and Soft Dice excluding clouds/missing pixels (−1 or NaN); on WildfireSpreadTS, "
        "weak fuel supervision adds *λ*_{dep} · mean(*u*_{*d*} | *x* ∈ ℋ_{*d*}) strictly over valid training "
        "pixels active on days 0 to *d* and inactive on day *d* + 1 (zero test leakage). All runs use one "
        "8 GB RTX 5060 Laptop GPU, AdamW (weight decay 10^{−4}), CosineAnnealingLR (*η*_{min} = 10^{−4}), "
        "grad clip 1.0, and bfloat16 (Table 1). Note that NCAs carry six continuous hidden channels across "
        "WSTS days 1–5 whereas autoregressive 2D U-Net is Markovian across days. The full PyTorch codebase, "
        "pinned 125-fire manifest (selection seed 2024), simulators, 66 unit tests, and interactive browser "
        "workbench (Appendix C) are publicly maintained at https://github.com/kaelvalen/NCAMGP."
    )
    add(p_body(p3_7), p3_7)

    # Table 1
    add(
        p_table_caption(
            "Table 1.",
            "Unified FC-NCA (Final) specification and training hyperparameters across all three benchmarks. "
            "All neural models use AdamW (weight decay 10^{−4}), CosineAnnealingLR (*η*_{min} = 10^{−4}), "
            "gradient clip 1.0, and bfloat16 mixed precision. Abbreviations: perc. = perception channels, "
            "GN(8) = 8-group GroupNorm, LR = initial learning rate, AR = autoregressive, *γ* = focal focusing "
            "parameter, *w*_{+} = positive class weight.",
        )
    )
    t1_headers = ["Setting", "Synthetic Simulator", "NDWS (1 km)", "WildfireSpreadTS (375 m)"]
    t1_rows = [
        ["FC-NCA (Final) spec", "*τ* = 10^{−2}, *p*_{*t*0} = 0.25", "*τ* = 10^{−2}, *K* = 8", "*τ* = 10^{−2}, *λ*_{dep} = 1.0"],
        ["Random seeds", "3 seeds (42, 43, 44)", "3 seeds (42, 43, 44)", "5 seeds (42–46)"],
        ["Params (FC / GN / No-Norm)", "15,048 / 266,690 / 266,210", "18,632 / 268,177 / 267,697", "21,192 / 269,257 / 268,777"],
        ["Perception / forcing", "48 perc. (4 static)", "76 perc. (11 static)", "96 perc. (7 static + 9 daily)"],
        ["MLP / U-Net widths", "48 → 128 → 64 → 8 (SiLU)\nU-Net: 24 → 48 → 96, GN(8)", "76 → 128 → 64 → 8 (SiLU)\nU-Net: 24 → 48 → 96, GN(8)", "96 → 128 → 64 → 8 (SiLU)\nU-Net: 24 → 48 → 96, GN(8)"],
        ["Epochs / Batch / LR", "90 / 16 / 3.0×10^{−3}", "18 / 64 / 2.5×10^{−3}", "30 / 32 (Nat. 128: 16) / 2.0×10^{−3}"],
        ["Horizon / Substeps", "BPTT 4 → 8 → 16; test 32 steps", "Single-day; *K* ∈ {8, 16, 32}", "5-day AR; NCA *K* = 6/day (30)"],
        ["Loss weights", "Focal-BCE(1, *γ* = 2, *w*_{+} = 3)\n+ Dice(1) + Fuel MSE(2)", "Masked Focal-BCE(1, *γ* = 2, *w*_{+} = 6)\n+ Masked Dice(1)", "Masked Focal-BCE(1, *γ* = 2, *w*_{+} = 5)\n+ Masked Dice(1) + *λ*_{dep} = 1.0"],
        ["Forcing protocol", "Static 4-channel fields", "Day-*t* channels held constant\nacross *K* internal substeps", "Observed daily gridMET (oracle);\nheld constant across *K* = 6/day"],
    ]
    add(make_table(t1_headers, t1_rows, [2160, 2360, 2360, 2418], ["left", "left", "left", "left"], font_sz=15))

    add(p_heading(2, "3.4 Datasets, Evaluation Protocol, and Metrics"))
    p3_metrics = (
        "Because active fire occupies < 10% of pixels, we omit pixel accuracy and report active-fire "
        "Intersection over Union (IoU), F1, Area Under the Precision-Recall Curve (PR-AUC), and "
        "precision/recall. Synthetic rollouts predict continuous intensity *f*_{*t*} ∈ [0, 1] evaluated at "
        "the fixed 0.15 cutoff matching the simulator front; satellite datasets tune *θ*_{val} per model and "
        "seed on validation to maximize F1. Fuel consistency tracks negative fuel (*u* < −10^{−3}) and fuel "
        "increase (*u*_{*t*+1} > *u*_{*t*} + 10^{−3}) at *ε* = 10^{−3}. Multi-day scar re-ignition is "
        "measured by the Re-burn false-positive rate (Re-burn FP):"
    )
    add(p_body(p3_metrics), p3_metrics)
    add(make_reburn_equation())
    p3_rb_def = (
        "where ℬ_{*d*} denotes valid pixels on day *d* ∈ {1, …, *T*} active in ground truth on an earlier "
        "day (0 to *d* − 1) and confirmed inactive on day *d*, and *p*_{*d*}(*x*) is predicted fire probability."
    )
    add(p_body(p3_rb_def), p3_rb_def)

    p3_8 = (
        "**Benchmarks.** (1) *Synthetic simulators:* Deterministic 2D Rothermel-inspired [1] dynamics "
        "(Appendix A, Eqs. A1–A5) with fixed pixel-space wavelengths so 64×64 (256 train / 40 val / 48 test "
        "episodes, 32 steps, pooled micro-IoU) and 256×256 (16 zero-shot episodes) share identical per-cell "
        "statistics, plus two non-monotonic misspecification regimes: Regime A (Eqs. A6–A7, 7.32% GT fuel "
        "increase, dry duff recovery + smoldering) and Regime B (Eqs. A8–A9, 12.72% GT fuel increase, moist "
        "canopy needle-drop + thermal rebound). (2) *NDWS (1 km, single-day)* [4]: 14,979 train / 1,877 val "
        "/ 1,689 test 64×64 chips with Normalized Difference Vegetation Index (NDVI) fuel proxy *u*_{0} and "
        "exact Chebyshev (*L*_{∞}) distance bands matching the *K*-step 3×3 causal cone (diagonal *L*_{2} "
        "reach *K*√2 km). (3) *WildfireSpreadTS (375 m, 5-day)* [5]: deterministic 125-fire manifest "
        "(selection seed 2024; ≥ 6 active days, grid ≥ 128×128; 2018 102/45, 2019 35/35, 2020 113/25, 2021 "
        "100/20) under a strict temporal year-based split (2018–2019 train 632 windows, 2021 val 129, 2020 "
        "test 25 fires / 107 windows), 16 calibrated channels (excluding uncalibrated Global Forecast System "
        "(GFS) wind direction and inconsistent GFS precipitation), and observed daily gridMET meteorology "
        "(oracle forcing). Compute audits measure exact PyTorch FLOPs (FlopCounterMode) and RTX 5060 "
        "bfloat16 inference latency at *b* = 1 and *b* = 16."
    )
    add(p_body(p3_8), p3_8)

    # =========================================================================
    # 4. Results and Discussion
    # =========================================================================
    add(p_heading(1, "4. Results and Discussion"))
    add(p_heading(2, "4.1 Synthetic Simulator and 2×2 Ablations"))
    add(p_heading(3, "4.1.1 Scaling, Normalization, Train-Time Masking, and Compute"))

    p4_1 = (
        "Table 2 and Figure 1a,c,f present the synthetic 64×64, zero-shot 256×256, and compute results. "
        "Removing GroupNorm resolves the root cause of U-Net's synthetic scaling collapse: GroupNorm 2D "
        "U-Net drops 16.5% from 64×64 to 256×256 (0.763 → 0.637 ± 0.155 IoU), whereas **No-Norm 2D U-Net** "
        "(266,210 params) reaches 0.872 ± 0.007 at 64×64 and retains 0.846 ± 0.010 at 256×256 (−3.0% drop; "
        "under fair *p*_{*t*0} = 0.25 training, 0.869 → 0.828 ± 0.039, Table B2). Neither sliding-window "
        "Cosine Tiling (0.655 IoU, 816.3 GFLOPs, 225.5 ms) nor Per-Pixel LayerNorm (0.654 → 0.566 IoU) "
        "matches simply removing GroupNorm. Unmasked No-Norm U-Net still violates fuel physics (7.95% "
        "negative fuel, 13.26% fuel increase; 7.61% / 11.24% at *p*_{*t*0} = 0.25) and breaches 37.5%–100% "
        "of firebreaks."
    )
    add(p_body(p4_1), p4_1)

    p4_2 = (
        "Completing the 2×2 design reveals that train-time reachability gating transfers strongly across "
        "architectures (Table 2, Table B5). Wrapping No-Norm U-Net post-hoc in *R*_{1} reachability plus "
        "monotonic fuel clamping zeroes violations and lifts 256×256 IoU from 0.846 to 0.867 ± 0.018; "
        "training **No-Norm 2D U-Net + Train-Time Reach. Mask** (*p*_{*t*0} = 0.25) raises both 64×64 and "
        "256×256 IoU to **0.897 ± 0.005** (PR-AUC 0.986, 0.0% scaling drop, 0.00% violations, 100.0% "
        "firebreaks). **FC-NCA (Final)** (*τ* = 10^{−2}, *p*_{*t*0} = 0.25; 15,048 params) reaches 0.855 "
        "(64×64) and 0.847 ± 0.009 (256×256, PR-AUC 0.969) with 0.00% violations: it beats fair-*p*_{*t*0} "
        "unmasked No-Norm U-Net on 256×256 (0.847 vs. 0.828) and beats post-hoc masked Unconstrained NCA "
        "(0.834), while trailing Train-Time Masked No-Norm U-Net (0.897) at **17.7× fewer parameters**, "
        "**4.16× fewer FLOPs** (64.1 vs. 266.6 GFLOPs/episode at 256×256), and **2.21× lower single-scene "
        "latency** (18.5 vs. 40.8 ms; 28.3 vs. 53.6 ms/ex at *b* = 16)."
    )
    add(p_body(p4_2), p4_2)

    # Table 2: Synthetic Core + Train-Time Masked No-Norm + Full FLOPs & Latency
    add(
        p_table_caption(
            "Table 2.",
            "Core synthetic 32-step test (64×64, 48 episodes) and zero-shot scaling (256×256, 16 episodes) "
            "results (3 seeds: 42–44, mean ± std; pooled micro-IoU; violation *ε* = 10^{−3}). Compute column "
            "reports exact episode GFLOPs (*b* = 1) / single-scene bfloat16 latency (ms) on RTX 5060. Best "
            "value per metric within each grid is bolded. Extended clamping, fair *p*_{*t*0} = 0.25, and 2×2 "
            "masking rows appear in Appendix B.",
        )
    )
    t2_headers = ["Grid", "Model", "Params", "IoU ↑", "PR-AUC ↑", "Neg. / Inc.\nFuel (%) ↓", "GFLOPs /\n*b* = 1 (ms)"]
    t2_rows = [
        ["64×64", "Rule-Based CA (cal.)", "0", "0.701", "0.856", "**0.00** / **0.00**", "–"],
        ["64×64", "2D U-Net (GN)", "266,690", "0.763 ± 0.011", "0.918 ± 0.015", "9.44 / 21.26", "16.66 / 23.5"],
        ["64×64", "2D U-Net (Per-Pixel LN)", "266,690", "0.654 ± 0.014", "0.838 ± 0.012", "9.18 / 7.75", "16.66 / –"],
        ["64×64", "2D U-Net (No-Norm, *p*_{*t*0} = 0)", "266,210", "0.872 ± 0.007", "0.975 ± 0.004", "7.95 / 13.26", "16.66 / 15.7"],
        ["64×64", "2D U-Net (No-Norm, *p*_{*t*0} = 0.25)", "266,210", "0.869 ± 0.018", "0.976 ± 0.003", "7.61 / 11.24", "16.66 / 15.7"],
        ["64×64", "2D U-Net (No-Norm) + TT Mask", "266,210", "**0.897 ± 0.005**", "**0.986 ± 0.002**", "**0.00** / **0.00**", "16.66 / 18.6"],
        ["64×64", "Unconstrained NCA", "15,048", "0.841 ± 0.009", "0.961 ± 0.006", "5.39 / 28.05", "**4.01** / **6.0**"],
        ["64×64", "Unc. NCA + Soft-Penalty (*λ*_{phys} = 1)", "15,048", "0.837 ± 0.005", "0.958 ± 0.004", "1.61 / 17.66", "**4.01** / **6.0**"],
        ["64×64", "FC-NCA (Ablation: *τ* = 10^{−4}, *p*_{*t*0} = 0)", "15,048", "0.841 ± 0.010", "0.965 ± 0.005", "**0.00** / **0.00**", "**4.01** / 8.0"],
        ["64×64", "FC-NCA (Final: *τ* = 10^{−2}, *p*_{*t*0} = 0.25)", "15,048", "0.855 ± 0.005", "0.971 ± 0.002", "**0.00** / **0.00**", "**4.01** / 8.0"],
        ["256×256", "Rule-Based CA (cal.)", "0", "0.651", "0.791", "**0.00** / **0.00**", "–"],
        ["256×256", "2D U-Net (GN, full grid)", "266,690", "0.637 ± 0.155", "0.791 ± 0.161", "1.59 / 19.69", "266.56 / 57.6"],
        ["256×256", "2D U-Net (Tiled Cosine)", "266,690", "0.655 ± 0.142", "0.770 ± 0.169", "1.69 / 18.10", "816.33 / 225.5"],
        ["256×256", "2D U-Net (Per-Pixel LN)", "266,690", "0.566 ± 0.019", "0.735 ± 0.023", "1.28 / 4.29", "266.56 / –"],
        ["256×256", "2D U-Net (No-Norm, *p*_{*t*0} = 0)", "266,210", "0.846 ± 0.010", "0.940 ± 0.031", "1.91 / 6.20", "266.56 / 39.9"],
        ["256×256", "2D U-Net (No-Norm, *p*_{*t*0} = 0.25)", "266,210", "0.828 ± 0.039", "0.925 ± 0.038", "1.94 / 5.79", "266.56 / 39.9"],
        ["256×256", "2D U-Net (No-Norm) + TT Mask", "266,210", "**0.897 ± 0.005**", "**0.986 ± 0.001**", "**0.00** / **0.00**", "266.56 / 40.8"],
        ["256×256", "Unconstrained NCA", "15,048", "0.809 ± 0.027", "0.924 ± 0.028", "0.91 / 27.45", "**64.09** / 18.7"],
        ["256×256", "Unc. NCA + Soft-Penalty (*λ*_{phys} = 1)", "15,048", "0.781 ± 0.033", "0.893 ± 0.040", "0.55 / 16.37", "**64.09** / 18.7"],
        ["256×256", "FC-NCA (Ablation: *τ* = 10^{−4}, *p*_{*t*0} = 0)", "15,048", "0.836 ± 0.007", "0.968 ± 0.005", "**0.00** / **0.00**", "**64.09** / **18.5**"],
        ["256×256", "FC-NCA (Final: *τ* = 10^{−2}, *p*_{*t*0} = 0.25)", "15,048", "0.847 ± 0.009", "0.969 ± 0.002", "**0.00** / **0.00**", "**64.09** / **18.5**"],
    ]
    add(
        make_table(
            t2_headers,
            t2_rows,
            [680, 2940, 680, 1200, 1200, 1240, 1358],
            ["left", "left", "right", "right", "right", "right", "right"],
            font_sz=12,
            section_breaks=(10,),
            cell_pad_lr=30,
        )
    )

    # Figure 1
    add(p_image("rId8", Path("paper/figures/fig1_clamp_ablation.png"), 1))
    add(
        p_figure_caption(
            "Figure 1.",
            "Synthetic ablation overview (3 seeds, mean ± std; lower error bars on non-negative percentages "
            "clipped at 0%). (a) Zero-shot 256×256 IoU: removing GroupNorm restores U-Net scaling (0.846 vs. "
            "0.637), post-hoc reachability masking (+ PH) reaches 0.867, and train-time reachability masking "
            "(+ TT) reaches 0.897, while FC-NCA (Final) achieves 0.847 at 17.7× fewer parameters and 4.16× "
            "fewer FLOPs. (b) Misspecification Regimes A and B: simulator-agnostic Scar-Gated Hybrid FC-NCA "
            "leads every baseline in both regimes (0.669 and 0.818 IoU). (c, f) 64×64 fuel violations. (d, e) "
            "Firebreak containment and strip regrowth across widths 1–3.",
        )
    )

    add(p_heading(3, "4.1.2 Firebreak Interventions, Validation Selection of *τ*, and First-Step Diagnosis"))
    p4_4 = (
        "At *t* = 8 of a 36-step rollout, a full-span zero-fuel strip (widths 1, 2, 3; 16 scenarios/width) "
        "is cut ahead of the front (ground truth: 100.0% containment, 0.0% regrowth). To select *τ* without "
        "touching test episodes, we applied a pre-specified rule on a disjoint validation firebreak suite "
        "(seed offset 50000) and the 40-episode validation split: select the largest *τ* ∈ {10^{−4}, "
        "10^{−3}, 10^{−2}, 5×10^{−2}, 0.10, 0.15} achieving 100.0% validation containment across widths 1–3 "
        "with validation IoU within 0.005 of the best validation IoU (0.8439 at *τ* = 10^{−3}; *τ* = 10^{−2} "
        "achieves 100.0% containment at 0.8397 val IoU, gap 0.0042 ≤ 0.005; *τ* ≥ 5×10^{−2} drops to "
        "0.8162 → 0.7363). Both **FC-NCA (Final)** and **No-Norm U-Net + TT Mask** contain 100.0% of test "
        "firebreaks across widths 1–3 with 0.0% regrowth (Table 3), whereas unmasked No-Norm U-Net leaks "
        "heavily (0.0% / 25.0% / 50.0% at *p*_{*t*0} = 0; 4.2% / 56.2% / 62.5% at *p*_{*t*0} = 0.25), "
        "Soft-Penalty regrows 64.6%–88.1% strip fuel, and monotonic clamping zeroes regrowth yet still "
        "breaches because fire creation remains decoupled from fuel consumption."
    )
    add(p_body(p4_4), p4_4)

    # Table 3
    add(
        p_table_caption(
            "Table 3.",
            "Mid-rollout synthetic firebreak intervention (*t* = 8, 16 scenarios/width, 3 seeds, mean ± std): "
            "containment (%) / strip fuel regrowth (%). Ground truth gives 100.0 / 0.0 at all widths. Best "
            "value per metric is bolded (including ties).",
        )
    )
    t3_headers = ["Model", "Width 1", "Width 2", "Width 3"]
    t3_rows = [
        ["FC-NCA (Final: *τ* = 10^{−2}, *p*_{*t*0} = 0.25)", "**100.0 ± 0.0** / **0.0 ± 0.0**", "**100.0 ± 0.0** / **0.0 ± 0.0**", "**100.0 ± 0.0** / **0.0 ± 0.0**"],
        ["FC-NCA (Ablation: *τ* = 10^{−4}, *p*_{*t*0} = 0)", "77.1 ± 3.6 / **0.0 ± 0.0**", "**100.0 ± 0.0** / **0.0 ± 0.0**", "**100.0 ± 0.0** / **0.0 ± 0.0**"],
        ["2D U-Net (No-Norm) + TT Mask (*p*_{*t*0} = 0.25)", "**100.0 ± 0.0** / **0.0 ± 0.0**", "**100.0 ± 0.0** / **0.0 ± 0.0**", "**100.0 ± 0.0** / **0.0 ± 0.0**"],
        ["Unconstrained NCA", "4.2 ± 3.6 / 72.1 ± 5.9", "58.3 ± 25.3 / 63.8 ± 7.2", "70.8 ± 19.1 / 71.8 ± 8.0"],
        ["Unconstrained NCA + mono. clamp", "6.3 ± 6.3 / **0.0 ± 0.0**", "37.5 ± 32.5 / **0.0 ± 0.0**", "64.6 ± 28.2 / **0.0 ± 0.0**"],
        ["Unc. NCA + Soft-Penalty (*λ*_{phys} = 1.0)", "2.1 ± 3.6 / 88.1 ± 4.8", "43.8 ± 22.5 / 64.6 ± 10.1", "66.7 ± 13.0 / 70.6 ± 8.5"],
        ["2D U-Net (GN)", "0.0 ± 0.0 / 56.4 ± 3.4", "75.0 ± 12.5 / 51.8 ± 22.1", "89.6 ± 13.0 / 60.3 ± 22.0"],
        ["2D U-Net (No-Norm, *p*_{*t*0} = 0)", "0.0 ± 0.0 / 37.9 ± 26.0", "25.0 ± 12.5 / 29.4 ± 15.8", "50.0 ± 34.8 / 30.9 ± 16.4"],
        ["2D U-Net (No-Norm, *p*_{*t*0} = 0.25)", "4.2 ± 3.6 / 47.0 ± 21.8", "56.2 ± 21.7 / 42.1 ± 20.5", "62.5 ± 31.2 / 44.3 ± 20.5"],
        ["2D U-Net (Per-Pixel LN)", "16.7 ± 9.5 / 41.5 ± 12.7", "85.4 ± 14.4 / 38.9 ± 16.7", "95.8 ± 3.6 / 44.4 ± 10.2"],
    ]
    add(
        make_table(
            t3_headers,
            t3_rows,
            [3550, 1916, 1916, 1916],
            ["left", "right", "right", "right"],
            font_sz=13,
            cell_pad_lr=36,
        )
    )

    p4_5 = (
        "At *t* = 1, baseline FC-NCA (*p*_{*t*0} = 0) under-predicts newly ignited cells (0.711 IoU, 0.998 "
        "precision, 0.712 recall) because uniform BPTT window sampling rarely visits *t*_{0} = 0 (Figure 2). "
        "Fair *p*_{*t*0} = 0.25 oversampling across architectures (Table B2) lifts FC-NCA to 0.809 "
        "(*τ* = 10^{−4}) and 0.788 (Final *τ* = 10^{−2}), while unmasked No-Norm U-Net (*p*_{*t*0} = 0.25) "
        "scores 0.945 at *t* = 1 yet drops to 0.828 on 256×256, and Train-Time Masked No-Norm U-Net reaches "
        "0.960 at *t* = 1. On a separate paired 20-episode ember-spotting suite (5–10 cell jumps, *p*_{spot} "
        "= 0.04; Table B4), all locally trained models fail similarly (FC-NCA 0.844 → 0.469, 99.65% miss)."
    )
    add(p_body(p4_5), p4_5)

    # Figure 2
    add(p_image("rId9", Path("paper/figures/fig2_step1_diagnosis.png"), 2))
    add(
        p_figure_caption(
            "Figure 2.",
            "Synthetic step-1 (*t* = 1) diagnosis and *p*_{*t*0} = 0.25 verification (3 seeds, mean ± std). "
            "(a) Per-step IoU over 32 steps. (b) Recall (thick) and precision (dotted, ×). (c) One-step IoU "
            "from ground-truth states at varying *t*_{0} with zeroed hidden state (*c*_{0} = 0).",
        )
    )

    add(p_heading(3, "4.1.3 Misspecification Regimes A & B and Simulator-Agnostic Hybrid FC-NCA"))
    p4_mis = (
        "Table 4 tests two non-monotonic simulators (Appendix A): Regime A (7.32% GT fuel increase, dry duff "
        "recovery + smoldering) and Regime B (12.72% GT fuel increase, moist canopy needle-drop + thermal "
        "rebound). Strict FC-NCA hits a ceiling of 0.506 IoU in Regime A (−0.150 vs. Unconstrained NCA) and "
        "0.796 in Regime B. To relax monotonicity strictly inside burned scars without hardcoding simulator "
        "constants, **Agnostic Scar-Gated Hybrid FC-NCA** (15,179 params, +131 over strict FC-NCA) maintains "
        "an internal cumulative burn tracker *b*_{*t*+1} = clamp(*b*_{*t*} + Δ*u*_{*t*}, 0, 1) (*b*_{0} = 0) "
        "and adds bounded scar recovery Δ*u*_{rec} = *g*_{scar} · *ρ*_{*t*} · ReLU(*u*_{th} − *u*_{after}) "
        "and smoldering *η*_{*t*}, gated strictly where *b*_{*t*} > *τ* and *u*_{*t*} > 10^{−6}. Because "
        "*u*_{th} = σ(*θ*_{*u*}) enters through piecewise-differentiable ReLU rather than a hard indicator, "
        "*θ*_{*u*} receives non-zero BPTT gradients (mean |∂*L*/∂*θ*_{*u*}| = 6.1×10^{−4} to 1.3×10^{−3}) and "
        "moves directionally during training. An initialization sweep across *u*_{th,init} ∈ {0.30, 0.50, "
        "0.70} (Table B6) confirms strong insensitivity: *u*_{th} adapts (0.30 → 0.355 and 0.70 → 0.606 in "
        "Regime A; 0.30 → 0.350 and 0.70 → 0.666 in Regime B) while IoU stays tightly clustered at "
        "0.666–0.671 (Regime A) and 0.813–0.818 (Regime B), beating every unconstrained baseline at every "
        "initialization with 0.00% negative fuel, 0.00% unburned spontaneous ignition, and 0.0% clean "
        "firebreak regrowth."
    )
    add(p_body(p4_mis), p4_mis)

    # Table 4
    add(
        p_table_caption(
            "Table 4.",
            "Model-misspecification tests across Regime A (7.32% GT fuel increase, Eqs. A6–A7) and Regime B "
            "(12.72% GT fuel increase, Eqs. A8–A9; 64×64, 48 test episodes, 32 steps, 3 seeds: 42–44, mean ± "
            "std). Agnostic Hybrid FC-NCA shown at neutral init *u*_{th,init} = 0.50 (sensitivity across "
            "{0.30, 0.50, 0.70} in Table B6: 0.666–0.671 in A, 0.813–0.818 in B). Best value per metric "
            "within each regime is bolded.",
        )
    )
    t4m_headers = ["Regime", "Model", "Params", "IoU ↑", "PR-AUC ↑", "Neg. Fuel\n(%) ↓", "Fuel Inc.\n(%)", "Unburn.\nSpont. (%)", "Clean FB\nW2/W3 (%)"]
    t4m_rows = [
        ["Regime A\n(GT 7.3%)", "FC-NCA (Strict)", "15,048", "0.506 ± 0.004", "0.822 ± 0.014", "**0.00**", "0.00", "**0.00**", "**0.0 / 0.0**"],
        ["Regime A\n(GT 7.3%)", "Agnostic Hybrid FC-NCA", "15,179", "**0.669 ± 0.009**", "**0.879 ± 0.010**", "**0.00**", "6.30", "**0.00**", "**0.0 / 0.0**"],
        ["Regime A\n(GT 7.3%)", "Unconstrained NCA", "15,048", "0.656 ± 0.011", "0.859 ± 0.009", "0.78", "22.99", "0.20", "75.4 / 83.9"],
        ["Regime A\n(GT 7.3%)", "Unc. NCA + Soft-Penalty", "15,048", "0.635 ± 0.017", "0.857 ± 0.012", "0.47", "26.90", "0.15", "70.4 / 80.9"],
        ["Regime A\n(GT 7.3%)", "2D U-Net (GN)", "266,690", "0.628 ± 0.004", "0.833 ± 0.005", "1.91", "20.53", "15.00", "41.3 / 35.7"],
        ["Regime B\n(GT 12.7%)", "FC-NCA (Strict)", "15,048", "0.796 ± 0.004", "0.921 ± 0.001", "**0.00**", "0.00", "**0.00**", "**0.0 / 0.0**"],
        ["Regime B\n(GT 12.7%)", "Agnostic Hybrid FC-NCA", "15,179", "**0.818 ± 0.003**", "**0.938 ± 0.005**", "**0.00**", "15.07", "**0.00**", "**0.0 / 0.0**"],
        ["Regime B\n(GT 12.7%)", "Unconstrained NCA", "15,048", "0.796 ± 0.009", "0.928 ± 0.002", "1.24", "28.71", "1.21", "80.9 / 86.4"],
        ["Regime B\n(GT 12.7%)", "Unc. NCA + Soft-Penalty", "15,048", "0.798 ± 0.001", "0.924 ± 0.003", "0.44", "17.72", "0.80", "84.2 / 91.0"],
        ["Regime B\n(GT 12.7%)", "2D U-Net (GN)", "266,690", "0.776 ± 0.007", "0.906 ± 0.007", "2.68", "32.03", "9.56", "43.1 / 53.7"],
    ]
    add(
        make_table(
            t4m_headers,
            t4m_rows,
            [920, 1980, 620, 1080, 1080, 740, 780, 880, 1218],
            ["left", "left", "right", "right", "right", "right", "right", "right", "right"],
            font_sz=12,
            section_breaks=(5,),
            cell_pad_lr=26,
        )
    )

    # =========================================================================
    # 4.2 NDWS
    # =========================================================================
    add(p_heading(2, "4.2 Real Satellite Data I: NDWS (1 km, Single-Day)"))
    p4_8 = (
        "Tables 5–6 and Figure 3 report 3-seed NDWS test results (*N* = 1,689 chips). Unmasked 2D U-Net "
        "leads full-split PR-AUC (0.269 ± 0.008 vs. 0.244 ± 0.001 for **FC-NCA (Final)** (*K* = 8)), F1 "
        "(0.354 vs. 0.334), and IoU (0.215 vs. 0.200). Exact Chebyshev (*L*_{∞}) partitioning explains why: "
        "727 chips (43.04%; 676 under *L*_{2}) spread locally (≤ 8 km), 760 chips (45.00%; 811 under *L*_{2}) "
        "jump > 8 km (259 in 8–16 km, 424 in 16–32 km, 77 beyond 32 km), 157 (9.30%) undergo clear-sky "
        "extinction, and 45 (2.66%) have clouded zero-fire targets; overlapping these, 99 chips (5.86%) have "
        "> 5% day-*t* cloud cover."
    )
    add(p_body(p4_8), p4_8)

    p4_9 = (
        "The 2×2 control isolates the mechanism cleanly: training **No-Norm 2D U-Net + Train-Time Reach. "
        "Mask** (*K* = 8; 267,697 params) drops its pooled PR-AUC to **0.244 ± 0.010** (macro 0.259, F1 "
        "0.339, haze 0.00000), matching **FC-NCA (Final)** (*K* = 8; 0.244 ± 0.001) at 14.4× more parameters. "
        "Thus, the *K* = 8 reachability cone itself, not NCA parameter count, explains the pooled PR-AUC gap "
        "to unmasked U-Net. Within the compact NCA family, train-time coupling outperforms fire-only post-hoc "
        "masking on Unconstrained NCA (0.244 vs. 0.230 at *K* = 8; 0.259 vs. 0.238 at *K* = 32; note NDWS "
        "post-hoc masking leaves Unconstrained NCA's unsupervised fuel at 96.51% negative). Compute inverts "
        "relative to synthetic rollouts: single-pass No-Norm U-Net uses 0.533 GFLOPs/day (0.12 ms/ex at "
        "*b* = 16), whereas *K* = 8 FC-NCA uses 1.253 GFLOPs (2.35×; 0.36 ms/ex) and *K* = 32 scales to "
        "5.011 GFLOPs (1.48 ms/ex; 3.97× batch latency at *b* = 128)."
    )
    add(p_body(p4_9), p4_9)

    p4_ndws_k = (
        "Expanding FC-NCA substeps to *K* = 16 and 32 raises pooled PR-AUC to 0.252 and 0.259 across "
        "reachable jump bands (Table 6), while *d* > 32 km stays near floor (0.035 vs. 0.040 for "
        "Unconstrained NCA *K* = 32 and 0.070 for U-Net), isolating 3×3 locality rather than *m*_{*t*} "
        "gating as the reach ceiling. On local chips (≤ 8 km), FC-NCA (*K* = 8) achieves 93.7% of U-Net's "
        "PR-AUC (0.340 vs. 0.363). At the chip level (two-sided paired Wilcoxon [21], *n* = 1,487 "
        "positive-target chips for PR-AUC, *n* = 1,689 for F1/IoU; Holm-adjusted [22] across *M* = 15 tests; "
        "chips from the same wildfire event are not strictly independent because NDWS lacks fire IDs), "
        "unmasked U-Net leads both NCAs (Holm *p* < 10^{−13}), FC-NCA (*K* = 32) improves chip PR-AUC over "
        "*K* = 8 (+0.0063, Holm *p* = 1.2×10^{−17}), and Unconstrained NCA edges FC-NCA on chip macro PR-AUC "
        "(−0.0077 at *K* = 8, Holm *p* = 7.2×10^{−9}) despite FC-NCA leading in pooled pixel-level PR-AUC."
    )
    add(p_body(p4_ndws_k), p4_ndws_k)

    # Table 5: NDWS Full Test (with TT-Masked No-Norm U-Net and complete FLOPs/latency)
    add(
        p_table_caption(
            "Table 5.",
            "NDWS (1 km, single-day) full test results (*N* = 1,689 chips, 3 seeds: 42–44, mean ± std). "
            "Compute reports exact GFLOPs/day (*b* = 1) and batched bfloat16 latency (ms/ex at *b* = 16). "
            "Single-pass U-Nets and Persistence carry no internal fuel state (N/A); NDWS post-hoc reachability "
            "masking on Unconstrained NCA masks fire only, leaving its fuel channel unchanged. Best value per "
            "metric is bolded.",
        )
    )
    t5n_headers = ["Model", "Params", "PR-AUC ↑", "F1 ↑", "IoU ↑", "Neg. / Inc.\nFuel (%) ↓", "GFLOPs /\n*b* = 16 (ms/ex)"]
    t5n_rows = [
        ["Persistence", "0", "0.107", "0.309", "0.183", "N/A", "–"],
        ["2D U-Net (GN, unmasked)", "268,177", "**0.269 ± 0.008**", "**0.354 ± 0.007**", "**0.215 ± 0.005**", "N/A", "**0.533** / 0.13"],
        ["2D U-Net (No-Norm) + TT Mask (*K* = 8)", "267,697", "0.244 ± 0.010", "0.339 ± 0.006", "0.204 ± 0.004", "N/A", "**0.533** / **0.12**"],
        ["Unconstrained NCA (*K* = 8)", "18,632", "0.235 ± 0.004", "0.335 ± 0.001", "0.201 ± 0.001", "96.51 / 7.63", "1.253 / 0.35"],
        ["Unc. NCA (*K* = 8) + PH Mask (fire-only)", "18,632", "0.230 ± 0.004", "0.336 ± 0.001", "0.202 ± 0.001", "96.51 / 7.63", "1.253 / 0.36"],
        ["Unconstrained NCA (*K* = 32)", "18,632", "0.238 ± 0.002", "0.340 ± 0.003", "0.205 ± 0.002", "92.63 / 0.29", "5.011 / 1.44"],
        ["FC-NCA (Final: *K* = 8, *τ* = 10^{−2})", "18,632", "0.244 ± 0.001", "0.334 ± 0.002", "0.200 ± 0.002", "**0.00** / **0.00**", "1.253 / 0.36"],
        ["FC-NCA (Ablation: *K* = 8, *τ* = 10^{−4})", "18,632", "0.246 ± 0.001", "0.334 ± 0.002", "0.200 ± 0.002", "**0.00** / **0.00**", "1.253 / 0.36"],
        ["FC-NCA (Ablation: *K* = 16)", "18,632", "0.252 ± 0.001", "0.331 ± 0.005", "0.199 ± 0.003", "**0.00** / **0.00**", "2.506 / 0.74"],
        ["FC-NCA (Ablation: *K* = 32)", "18,632", "0.259 ± 0.005", "0.332 ± 0.005", "0.199 ± 0.003", "**0.00** / **0.00**", "5.011 / 1.48"],
    ]
    add(
        make_table(
            t5n_headers,
            t5n_rows,
            [2740, 680, 1100, 1080, 1080, 1220, 1398],
            ["left", "right", "right", "right", "right", "right", "right"],
            font_sz=12,
            section_breaks=(6,),
            cell_pad_lr=30,
        )
    )

    # Table 6
    add(
        p_table_caption(
            "Table 6.",
            "NDWS diagnostic subset and Chebyshev (*L*_{∞}) distance-band breakdown (3 seeds: 42–44, mean; "
            "PR-AUC / F1 / IoU). FC-NCA (Final, *K* = 8, *τ* = 10^{−2}) gives 0.340 local PR-AUC and "
            "identical F1/IoU to *τ* = 10^{−4}; *K* = 16 and 32 are *τ* = 10^{−4} ablations. Best value per "
            "metric within each subset is bolded.",
        )
    )
    t6n_headers = ["Subset (*N*, *L*_{∞})", "FC-NCA (*K* = 8)", "FC-NCA (*K* = 16)", "FC-NCA (*K* = 32)", "Unc. NCA (*K* = 32)", "2D U-Net (GN)"]
    t6n_rows = [
        ["Local ≤ 8 km (727)", "0.340 / 0.375 / 0.231", "0.342 / 0.370 / 0.227", "0.350 / 0.368 / 0.226", "0.322 / 0.391 / 0.243", "**0.363** / **0.395** / **0.246**"],
        ["Jump > 8 km (760)", "0.167 / 0.271 / 0.157", "0.178 / 0.271 / 0.157", "0.185 / 0.276 / 0.160", "0.173 / 0.264 / 0.152", "**0.193** / **0.295** / **0.173**"],
        ["8 < *d* ≤ 16 km (259)", "0.230 / 0.320 / 0.190", "0.241 / 0.319 / 0.190", "0.244 / 0.324 / 0.193", "0.227 / 0.318 / 0.189", "**0.250** / **0.339** / **0.204**"],
        ["16 < *d* ≤ 32 km (424)", "0.128 / 0.227 / 0.128", "0.140 / 0.227 / 0.128", "0.149 / 0.232 / 0.131", "0.137 / 0.216 / 0.121", "**0.157** / **0.260** / **0.149**"],
        ["*d* > 32 km (77)", "0.031 / 0.108 / 0.057", "0.034 / 0.117 / 0.062", "0.035 / 0.115 / 0.061", "0.040 / 0.108 / 0.057", "**0.070** / **0.133** / **0.071**"],
        ["Cloudy day *t* (99)", "0.126 / 0.240 / 0.137", "0.125 / 0.239 / 0.136", "0.131 / 0.247 / 0.141", "0.123 / 0.242 / 0.137", "**0.162** / **0.257** / **0.147**"],
    ]
    add(
        make_table(
            t6n_headers,
            t6n_rows,
            [1640, 1520, 1520, 1520, 1550, 1548],
            ["left", "right", "right", "right", "right", "right"],
            font_sz=13,
            section_breaks=(2, 5),
            cell_pad_lr=32,
        )
    )

    # Figure 3
    add(p_image("rId10", Path("paper/figures/fig3_ndws_benchmark.png"), 3))
    add(
        p_figure_caption(
            "Figure 3.",
            "NDWS (1 km, single-day) satellite benchmark (3 seeds, mean ± std). (a) Overall test (*N* = "
            "1,689): imposing *K* = 8 reachability on No-Norm U-Net (+ TT Mask) yields 0.244 PR-AUC, matching "
            "FC-NCA (Final, 0.244) and isolating the *K* = 8 cone from parameter count. (b) *K*-substep "
            "progression across Chebyshev (*L*_{∞}) bands. (c) Internal *K* = 8 fuel violations (lower error "
            "bars clipped at 0%, y-axis capped at 100%; U-Net: N/A).",
        )
    )

    # =========================================================================
    # 4.3 WildfireSpreadTS (4.3.1, 4.3.2, 4.3.3)
    # =========================================================================
    add(p_heading(2, "4.3 Real Satellite Data II: WildfireSpreadTS (375 m, 5-Day)"))
    add(p_heading(3, "4.3.1 Scaling, Normalization, 2×2 Masking, and Compute"))
    p4_10 = (
        "Table 7 reports 5-day autoregressive test metrics pooled across 107 windows (5 seeds: 42–46) plus "
        "exact GFLOPs and batched latency (*b* = 16). For **FC-NCA (Final)**, *λ*_{dep} = 1.0 was selected on "
        "2021 validation for re-burn reduction (39.5% → 31.9%) subject to PR-AUC non-inferiority (0.2353 vs. "
        "0.2345). Comparing U-Net variants confirms that GroupNorm drove WSTS resolution collapse: "
        "64×64-trained GroupNorm U-Net drops 19.8% in F1 on 128×128 (0.258 → 0.207), and neither Cosine "
        "Tiling (0.130 PR-AUC) nor Per-Pixel LN (0.091) recovers it. Training natively on all 632 full "
        "128×128 crops (30 epochs) also lowers accuracy for both GroupNorm (0.145 PR-AUC, 0.242 F1) and "
        "No-Norm U-Net (0.151 PR-AUC, 0.252 F1; −0.0214 macro F1 vs. 64-trained No-Norm, *p* = 0.0015) "
        "because 128×128 crops dilute active-fire pixel density 4× per crop."
    )
    add(p_body(p4_10), p4_10)

    p4_11 = (
        "Removing GroupNorm on 64×64-trained U-Net (**2D U-Net No-Norm**) restores scaling (0.208 / 0.183 "
        "PR-AUC, 0.286 / 0.271 F1 on 64×64 / 128×128), and adding **Train-Time Reachability Masking** "
        "(daily *R*_{6}) improves pooled scores further to **0.210 / 0.183 PR-AUC** and **0.296 / 0.278 F1** "
        "(vs. post-hoc masking's 0.204 / 0.179 PR-AUC and 0.287 / 0.271 F1, Table B5; masking GroupNorm "
        "U-Net collapses 128×128 to 0.110 PR-AUC). **FC-NCA (Final)** (21,192 params) exceeds full-grid "
        "GroupNorm (+20.4% PR-AUC, +30.9% F1), Tiled (+36.2%), Native 128 GN (+22.1%), Native 128 No-Norm "
        "(+17.2% PR-AUC, +7.5% F1), and post-hoc masked Unconstrained NCA (0.152 vs. 0.177), while trailing "
        "Train-Time Masked No-Norm U-Net in pooled 128×128 PR-AUC (0.177 vs. 0.183) and F1 (0.271 vs. 0.278) "
        "with 12.7× fewer parameters and 3× tighter seed variance. Because FC-NCA runs 30 substeps versus "
        "U-Net's 5 daily passes, however, 128×128 No-Norm U-Net (+ TT Mask) uses 1.98× fewer FLOPs (10.83 "
        "vs. 21.49 GFLOPs) and runs 4.4× faster batched (1.88 vs. 8.28 ms/ex at *b* = 16)."
    )
    add(p_body(p4_11), p4_11)

    # Table 7: WSTS Pooled (with TT-Masked No-Norm U-Net + GFLOPs / ms!)
    add(
        p_table_caption(
            "Table 7.",
            "WildfireSpreadTS 5-day autoregressive (AR) test results (5 seeds: 42–46, mean ± std; pooled "
            "across 107 test windows). All models train on 632 64×64 crops (30 epochs) except Native 128 "
            "GN and No-Norm U-Nets (632 full 128×128 crops, 30 epochs). Compute column shows 5-day GFLOPs "
            "(*b* = 1) / batched bfloat16 latency (ms/ex at *b* = 16). Best value per metric within each grid "
            "is bolded.",
        )
    )
    t7_headers = ["Grid", "Model", "Params", "PR-AUC ↑", "F1 ↑", "IoU ↑", "Prec. / Rec.", "Re-burn FP\n(%) ↓", "GF / *b* = 16\n(ms/ex)"]
    t7_rows = [
        ["64×64", "Persistence", "0", "0.067", "0.214", "0.120", "0.179 / 0.267", "54.5", "–"],
        ["64×64", "2D U-Net (GN, AR)", "269,257", "0.184 ± 0.012", "0.258 ± 0.014", "0.148 ± 0.009", "0.221 / 0.313", "**24.1 ± 3.1**", "**2.71** / 0.60"],
        ["64×64", "2D U-Net (No-Norm)", "268,777", "0.208 ± 0.011", "0.286 ± 0.009", "0.167 ± 0.006", "0.233 / 0.375", "32.1 ± 2.9", "**2.71** / **0.52**"],
        ["64×64", "2D U-Net (No-Norm) + TT Mask", "268,777", "**0.210 ± 0.007**", "**0.296 ± 0.010**", "**0.173 ± 0.007**", "0.242 / 0.382", "31.5 ± 4.8", "**2.71** / 0.55"],
        ["64×64", "2D U-Net (Per-Pixel LN)", "269,257", "0.109 ± 0.016", "0.201 ± 0.026", "0.112 ± 0.016", "0.131 / **0.473**", "58.9 ± 11.7", "**2.71** / –"],
        ["64×64", "Unconstrained NCA (38.4% neg. fuel)", "21,192", "0.167 ± 0.005", "0.257 ± 0.003", "0.147 ± 0.002", "0.204 / 0.346", "42.6 ± 4.5", "5.37 / 1.57"],
        ["64×64", "FC-NCA (Ablation: *λ*_{dep} = 0)", "21,192", "0.194 ± 0.009", "0.273 ± 0.007", "0.158 ± 0.005", "0.224 / 0.351", "41.3 ± 1.9", "5.37 / 1.60"],
        ["64×64", "FC-NCA (Final: *λ*_{dep} = 1.0, 0% neg.)", "21,192", "0.200 ± 0.003", "0.283 ± 0.002", "0.165 ± 0.002", "**0.257** / 0.316", "30.3 ± 2.4", "5.37 / 1.60"],
        ["128×128", "Persistence", "0", "0.054", "0.209", "0.117", "0.176 / 0.257", "53.9", "–"],
        ["128×128", "2D U-Net (GN, full grid)", "269,257", "0.147 ± 0.011", "0.207 ± 0.009", "0.115 ± 0.005", "0.147 / 0.353", "30.6 ± 3.9", "**10.83** / 2.39"],
        ["128×128", "2D U-Net (GN, Native 128)", "269,257", "0.145 ± 0.004", "0.242 ± 0.007", "0.138 ± 0.004", "0.199 / 0.308", "26.1 ± 3.3", "**10.83** / 2.39"],
        ["128×128", "2D U-Net (No-Norm, Native 128)", "268,777", "0.151 ± 0.013", "0.252 ± 0.014", "0.144 ± 0.009", "0.203 / 0.334", "26.2 ± 3.5", "**10.83** / **1.83**"],
        ["128×128", "2D U-Net (No-Norm, 64-trained)", "268,777", "**0.183 ± 0.009**", "0.271 ± 0.007", "0.157 ± 0.005", "0.227 / 0.341", "30.3 ± 3.9", "**10.83** / **1.83**"],
        ["128×128", "2D U-Net (No-Norm) + TT Mask", "268,777", "**0.183 ± 0.003**", "**0.278 ± 0.010**", "**0.161 ± 0.007**", "0.235 / 0.342", "29.7 ± 5.1", "**10.83** / 1.88"],
        ["128×128", "2D U-Net (Tiled Cosine)", "269,257", "0.130 ± 0.014", "0.203 ± 0.022", "0.113 ± 0.013", "0.170 / 0.256", "**19.2 ± 4.6**", "24.37 / 8.22"],
        ["128×128", "2D U-Net (Per-Pixel LN)", "269,257", "0.091 ± 0.013", "0.185 ± 0.026", "0.102 ± 0.015", "0.120 / **0.437**", "57.5 ± 11.7", "**10.83** / –"],
        ["128×128", "Unconstrained NCA (38.7% neg. fuel)", "21,192", "0.148 ± 0.006", "0.249 ± 0.003", "0.142 ± 0.002", "0.198 / 0.335", "43.4 ± 4.4", "21.49 / 8.20"],
        ["128×128", "FC-NCA (Ablation: *λ*_{dep} = 0)", "21,192", "0.171 ± 0.007", "0.260 ± 0.005", "0.149 ± 0.003", "0.218 / 0.321", "40.3 ± 1.9", "21.49 / 8.28"],
        ["128×128", "FC-NCA (Final: *λ*_{dep} = 1.0, 0% neg.)", "21,192", "0.177 ± 0.002", "0.271 ± 0.002", "0.157 ± 0.002", "**0.257** / 0.288", "28.1 ± 2.5", "21.49 / 8.28"],
    ]
    add(
        make_table(
            t7_headers,
            t7_rows,
            [590, 2240, 560, 960, 960, 960, 980, 920, 1128],
            ["left", "left", "right", "right", "right", "right", "right", "right", "right"],
            font_sz=11,
            section_breaks=(8,),
            cell_pad_lr=22,
        )
    )

    add(p_heading(3, "4.3.2 Matched-Recall Re-burn and Counterfactual Firebreaks"))
    p4_12 = (
        "At exact per-seed matched baseline FC-NCA recall (0.351 at 64×64, 0.321 at 128×128), **FC-NCA "
        "(Final)** cuts Re-burn FP by −7.5 pp (41.3% → 33.8 ± 1.5%) at 64×64 and −8.3 pp (40.3% → "
        "32.0 ± 1.6%) at 128×128 while raising inside-scar PR-AUC (0.313 → 0.331; 0.306 → 0.329; roughly "
        "two-thirds of the raw −12.2 pp drop reflects scar discrimination and one-third the higher 0.550 vs. "
        "0.510 cutoff). Matched to **No-Norm U-Net** recall (0.375 / 0.341), however, FC-NCA (Final) has "
        "higher Re-burn FP (36.1% vs. 32.1% at 64×64; 34.2% vs. 30.3% at 128×128) and slightly lower "
        "inside-scar PR-AUC (0.331 vs. 0.345; 0.329 vs. 0.334)."
    )
    add(p_body(p4_12), p4_12)

    p4_12b = (
        "On 128×128 downwind counterfactual zero-fuel strips (92 windows at width 2, 91 at width 3; width 1 "
        "omitted at 375 m because diagonal Moore adjacency bridges single-cell diagonal cuts; 5 seeds), "
        "unmasked baselines breach sharply: Unconstrained NCA breaches 86.0% / 96.0% of active windows "
        "(61.6%–63.6% strip regrowth) and GroupNorm U-Net breaches 74.5% / 69.0% (141.4 / 137.9 bleed cells) "
        "despite receiving zero fuel and non-burnable landcover on the strip. Both **FC-NCA (Final)** (*n* = "
        "11 and *n* = 9 active windows) and **No-Norm U-Net + Train-Time Mask** achieve 0.00% breach across "
        "all windows by construction. A substep-level diagnostic comparing day-level *R*_{6} masking against "
        "substep 6× *R*_{1} masking with a depleting fuel ledger reveals that 1/92 (W2) and 1/91 (W3) windows "
        "already contained a pre-existing day-0 active spot inside the protected zone before the cut: on all "
        "91/92 and 90/91 clean windows without a pre-existing spot behind the strip, **every** "
        "reachability-masked model (day-level *R*_{6}, substep 6× *R*_{1}, and Unconstrained NCA + *R*_{1}) "
        "achieves exact 0.00% breach, showing that the 0.22%–1.09% all-window numbers in Table B5 stemmed "
        "solely from that single pre-existing spot rather than barrier leakage."
    )
    add(p_body(p4_12b), p4_12b)

    add(p_heading(3, "4.3.3 Fire-Level Statistical Analysis"))
    p4_13 = (
        "Table 8 pools predictions per independent fire (*N* = 25), averages across 5 seeds, and reports "
        "two-sided paired Wilcoxon tests [21] and 10,000-sample paired bootstrap 95% CIs across *M* = 42 "
        "tests (14 rows × 3 metrics). Within the original *M* = 12 core family (rows 1, 2, 6, 7), exact "
        "unrounded Holm adjustment [22] yields minimum *p*_{adj} = 0.0670 (none < 0.05). Across all *M* = 42 "
        "tests, only one entry against degraded Per-Pixel LN U-Net survives (*p*_{adj} = 0.0068); all "
        "comparisons against GroupNorm, Tiled, Native 128 GN, Native 128 No-Norm, 64-trained No-Norm, "
        "Train-Time Masked No-Norm U-Nets, and Unconstrained NCA remain suggestive (*p*_{adj} ≥ 0.1366). "
        "For the 2×2 comparison, **FC-NCA (Final)** matches or slightly edges **Train-Time Masked "
        "No-Norm U-Net** on fire-level macro averages at both 64×64 (ΔPR-AUC = +0.002, *p* = 1.0000; ΔF1 = "
        "+0.005, *p* = 0.3392) and 128×128 (ΔPR-AUC = +0.002, *p* = 0.5677; ΔF1 = +0.009, *p* = 0.6926), "
        "even though Train-Time Masked No-Norm U-Net leads in pixel-pooled micro-averages (Table 7) due to "
        "large multi-window fires. Independent verification confirmed that *p* = 0.9544 for both FC-NCA "
        "(Final) vs. Native 128 No-Norm (*W* = 148.0, *n*_{nz} = 24, 10/25 wins) and FC-NCA (Final) vs. "
        "baseline FC-NCA (*W* = 148.0, *n*_{nz} = 24, 11/25 wins; ΔPR-AUC = +0.0005, ΔF1 = +0.0053, *p* = "
        "0.4291) arises from the same exact discrete Wilcoxon rank sum *W* = 148.0 out of 300."
    )
    add(p_body(p4_13), p4_13)

    # Table 8 (M=42 tests across 14 rows, exact unrounded Holm)
    add(
        p_table_caption(
            "Table 8.",
            "WildfireSpreadTS fire-level paired comparisons (*N* = 25 fires; 5-seed averaged; model minus "
            "competitor macro difference, two-sided Wilcoxon *p* [21], and 10,000-sample paired bootstrap "
            "95% CI). Exact unrounded Holm correction [22] gives minimum *p*_{adj} = 0.0670 across the "
            "*M* = 12 core family (rows 1, 2, 6, 7). Across all *M* = 42 tests, only Per-Pixel LN PR-AUC "
            "(†) survives (*p*_{adj} = 0.0068); all strong-baseline comparisons remain suggestive "
            "(*p*_{adj} ≥ 0.1366). Row 12's *p* = 0.9544 is exact (*W* = 148.0, *n*_{nz} = 24).",
        )
    )
    t8_headers = ["Grid", "Comparison", "Δ PR-AUC", "Δ F1", "Δ IoU"]
    t8_rows = [
        ["64×64", "FC-NCA (Base) vs. U-Net (GN)", "+0.005 (*p* = 0.6071)\n[−0.0061, +0.0194]", "+0.013 (*p* = 0.0918)\n[−0.0016, +0.0286]", "+0.008 (*p* = 0.1060)\n[−0.0010, +0.0171]"],
        ["64×64", "FC-NCA (Base) vs. Unc. NCA", "+0.013 (*p* = 0.0056)\n[+0.0026, +0.0257]", "+0.002 (*p* = 0.9308)\n[−0.0084, +0.0135]", "+0.001 (*p* = 0.9584)\n[−0.0056, +0.0077]"],
        ["64×64", "FC-NCA (Base) vs. U-Net (No-Norm)", "−0.032 (*p* = 0.0136)\n[−0.0845, +0.0010]", "−0.030 (*p* = 0.1886)\n[−0.0834, +0.0029]", "−0.028 (*p* = 0.1677)\n[−0.0797, +0.0011]"],
        ["64×64", "FC-NCA (Final) vs. U-Net (No-Norm)", "+0.012 (*p* = 0.4261)\n[−0.0118, +0.0490]", "+0.017 (*p* = 0.6612)\n[−0.0067, +0.0529]", "+0.016 (*p* = 0.7089)\n[−0.0041, +0.0510]"],
        ["64×64", "FC-NCA (Final) vs. No-Norm + TT Mask", "+0.002 (*p* = 1.0000)\n[−0.0072, +0.0117]", "+0.005 (*p* = 0.3392)\n[−0.0043, +0.0148]", "+0.003 (*p* = 0.3945)\n[−0.0032, +0.0084]"],
        ["128×128", "FC-NCA (Base) vs. U-Net (GN)", "+0.010 (*p* = 0.1034)\n[+0.0004, +0.0215]", "+0.026 (*p* = 0.0370)\n[+0.0032, +0.0492]", "+0.017 (*p* = 0.0397)\n[+0.0031, +0.0307]"],
        ["128×128", "FC-NCA (Base) vs. Unc. NCA", "+0.016 (*p* = 0.0240)\n[+0.0041, +0.0288]", "−0.006 (*p* = 0.7971)\n[−0.0247, +0.0117]", "−0.003 (*p* = 0.7751)\n[−0.0138, +0.0067]"],
        ["128×128", "FC-NCA (Base) vs. U-Net (Tiled)", "+0.022 (*p* = 0.0223)\n[+0.0064, +0.0395]", "+0.029 (*p* = 0.0086)\n[+0.0082, +0.0498]", "+0.018 (*p* = 0.0066)\n[+0.0058, +0.0304]"],
        ["128×128", "FC-NCA (Base) vs. U-Net (LN)", "+0.059 (*p* = 0.0002)†\n[+0.0295, +0.0934]", "+0.046 (*p* = 0.0019)\n[+0.0245, +0.0681]", "+0.028 (*p* = 0.0016)\n[+0.0145, +0.0413]"],
        ["128×128", "FC-NCA (Base) vs. U-Net (Nat. 128 GN)", "+0.014 (*p* = 0.3458)\n[−0.0035, +0.0383]", "+0.033 (*p* = 0.0047)\n[+0.0141, +0.0521]", "+0.018 (*p* = 0.0051)\n[+0.0077, +0.0291]"],
        ["128×128", "FC-NCA (Final) vs. U-Net (Nat. 128 GN)", "+0.015 (*p* = 0.3914)\n[−0.0020, +0.0370]", "+0.038 (*p* = 0.0035)\n[+0.0164, +0.0604]", "+0.022 (*p* = 0.0042)\n[+0.0092, +0.0360]"],
        ["128×128", "FC-NCA (Final) vs. U-Net (Nat. 128 NN)", "+0.013 (*p* = 0.9544)\n[−0.0037, +0.0351]", "+0.023 (*p* = 0.0126)\n[+0.0074, +0.0394]", "+0.014 (*p* = 0.0126)\n[+0.0046, +0.0237]"],
        ["128×128", "FC-NCA (Final) vs. U-Net (No-Norm, 64)", "−0.004 (*p* = 0.1615)\n[−0.0142, +0.0081]", "+0.001 (*p* = 0.7103)\n[−0.0134, +0.0171]", "+0.001 (*p* = 0.7103)\n[−0.0074, +0.0100]"],
        ["128×128", "FC-NCA (Final) vs. No-Norm + TT Mask", "+0.002 (*p* = 0.5677)\n[−0.0076, +0.0129]", "+0.009 (*p* = 0.6926)\n[−0.0053, +0.0249]", "+0.005 (*p* = 0.7610)\n[−0.0031, +0.0142]"],
    ]
    add(
        make_table(
            t8_headers,
            t8_rows,
            [720, 2560, 2000, 2000, 2018],
            ["left", "left", "center", "center", "center"],
            font_sz=10,
            section_breaks=(5, 10),
            cell_pad_lr=22,
        )
    )

    # Figure 4
    add(p_image("rId11", Path("paper/figures/fig4_wsts_benchmark.png"), 4))
    add(
        p_figure_caption(
            "Figure 4.",
            "WildfireSpreadTS (375 m VIIRS, 5 days) benchmark (5 seeds, mean ± std). (a, b) Daily PR-AUC "
            "on 64×64 and 128×128 splits. (c) Multi-day re-burn false-positive rate at validation cutoffs: "
            "weak fuel supervision lowers FC-NCA's 128×128 re-burn FP from 40.3% to 28.1% (32.0% at matched "
            "baseline recall; 34.2% at matched No-Norm recall vs. No-Norm's 30.3%).",
        )
    )

    # =========================================================================
    # 4.4 Discussion and Limitations
    # =========================================================================
    add(p_heading(2, "4.4 Discussion and Limitations"))
    p4_disc1 = (
        "**Synthesizing the 2×2 design and compute tradeoffs.** Separating architecture from constraint "
        "enforcement yields three practical lessons. First, spatial GroupNorm caused U-Net's zero-shot "
        "scaling collapse on both synthetic and WildfireSpreadTS grids; removing GroupNorm and embedding "
        "train-time geodesic reachability masking gives the highest raw pooled accuracy on synthetic (0.897 "
        "IoU) and WildfireSpreadTS (0.183 PR-AUC, 0.278 F1) with 0.00% clean-window firebreak breach. "
        "Second, within the compact NCA family, train-time fuel coupling outperforms post-hoc masking on "
        "both satellite benchmarks (NDWS 0.244 vs. 0.230; WSTS 128×128 0.177 vs. 0.152), suppresses global "
        "off-front probability haze (0.00000 vs. 0.00175 NDWS / 0.11118 WSTS for Unconstrained NCA), and "
        "maintains an explicit depleting fuel state at 12.7×–17.7× fewer parameters than U-Net. Third, "
        "parameter compactness does not equate to universal speed: FC-NCA uses 4.16× fewer FLOPs and runs "
        "1.9×–2.2× faster than No-Norm U-Net on synthetic 1-step rollouts, yet multi-substep satellite NCAs "
        "(*K* = 6–32/day) require 1.98×–9.40× more FLOPs and run 3.0×–4.5× slower batched than single-pass "
        "or daily U-Nets. Meanwhile, our misspecification tests (Regimes A and B) show that strict "
        "monotonicity should be paired with a bounded burn-history-gated recovery head (+131 params) when "
        "post-burn recovery or smoldering occurs. Four main limitations bound our findings:"
    )
    add(p_body(p4_disc1), p4_disc1)

    lim1 = (
        "**Local reach and non-local ignitions.** Even at *K* = 32 (5.01 GFLOPs/day), 3×3 rules cannot "
        "bridge disconnected ignitions or long-range spotting (99.65% synthetic miss; 0.035 vs. 0.070 PR-AUC "
        "on NDWS *d* > 32 km, where removing *m*_{*t*} yields only 0.040)."
    )
    lim2 = (
        "**NDVI fuel proxy and scar re-burning.** Weak fuel supervision cuts FC-NCA's 128×128 re-burn FP "
        "from 40.3% to 28.1% (32.0% at matched baseline recall), yet initial fuel *u*_{0} remains an NDVI "
        "proxy and No-Norm U-Net retains lower re-burn FP at matched recall (30.3% vs. 34.2%)."
    )
    lim3 = (
        "**Sample size, oracle forcing, and recurrent baselines.** WildfireSpreadTS test has 25 fires "
        "(leaving strong-baseline differences suggestive after Holm), NDWS lacks fire IDs for clustered "
        "tests, WSTS uses observed daily gridMET forcing, and autoregressive U-Net lacks inter-day hidden "
        "state; 4-fold cross-year evaluation, forecast weather, and recurrent baselines (U-TAE [9], "
        "ConvLSTM [10]) remain future work."
    )
    lim4 = (
        "**Synthetic step-1 cold start.** Fair *p*_{*t*0} = 0.25 oversampling lifts FC-NCA's step-1 IoU "
        "from 0.711 to 0.788–0.809, yet a gap to No-Norm U-Net (0.945–0.960) remains due to *c*_{0} = 0 "
        "cold starts and single-step consumption bounds."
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
        "Across a physical simulator and two satellite archives, our 2×2 experiments separate three distinct "
        "design factors for neural wildfire forecasting. First, removing GroupNorm eliminates 2D U-Net's "
        "zero-shot grid-size collapse on both synthetic and WildfireSpreadTS domains. Second, coupling fire "
        "predictions to fuel-reachable neighborhoods during training enforces zero fuel violations and "
        "0.00% clean-window counterfactual firebreak breach across architectures: Train-Time Masked No-Norm "
        "2D U-Net achieves the highest pooled synthetic (0.897 IoU) and 128×128 WildfireSpreadTS (0.183 "
        "PR-AUC, 0.278 F1) accuracy and runs faster per day on satellite imagery, whereas **FC-NCA (Final)** "
        "delivers a 12.7×–17.7× smaller parameter footprint, 4.16× fewer synthetic FLOPs, an explicit "
        "depleting fuel state, superior pooled PR-AUC over post-hoc masked Unconstrained NCA on both "
        "satellite benchmarks, and statistically indistinguishable fire-level WildfireSpreadTS accuracy "
        "against Train-Time Masked No-Norm U-Net (*p* ≥ 0.57). Third, local reachability imposes an explicit "
        "ceiling on disconnected NDWS jumps (0.244 PR-AUC at *K* = 8 for both FC-NCA and Train-Time Masked "
        "No-Norm U-Net vs. 0.269 unmasked), and strict monotonicity caps accuracy under non-monotonic "
        "physics unless relaxed via a simulator-agnostic scar-gated recovery head (+131 params), which leads "
        "all baselines across two misspecification regimes (0.669 and 0.818 IoU). Coupling local "
        "fuel-constrained rules with a sparse long-range spotting module upstream of the constraint layer is "
        "the natural next step."
    )
    add(p_body(p5_1), p5_1)

    # =========================================================================
    # References ([1]-[22])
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
        'V. S. F. Garnot and L. Landrieu, “Panoptic segmentation of satellite image time series with convolutional temporal attention networks,” in *Proc. IEEE/CVF Int. Conf. Comput. Vis. (ICCV)*, 2021, pp. 4852–4861, doi: 10.1109/ICCV48922.2021.00483.',
        'X. Shi, Z. Chen, H. Wang, D.-Y. Yeung, W.-K. Wong, and W.-C. Woo, “Convolutional LSTM network: A machine learning approach for precipitation nowcasting,” in *Proc. Adv. Neural Inf. Process. Syst. (NeurIPS)*, vol. 28, 2015, pp. 802–810.',
        'A. D. Richardson, T. Antal, R. A. Blythe, and L. J. Schumacher, “Learning spatio-temporal patterns with neural cellular automata,” *PLOS Comput. Biol.*, vol. 20, no. 4, Art. no. e1011589, 2024, doi: 10.1371/journal.pcbi.1011589.',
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
    # Appendix A: Exact Synthetic Simulator Formulations
    # =========================================================================
    add(p_heading(1, "Appendix A. Exact Synthetic Simulator Formulations"))
    pa_1 = (
        "**Main Rothermel-inspired simulator.** Given (*z*, *w*_{*x*}, *w*_{*y*}, *h*) ∈ "
        "[0, 1] × [−1, 1]^{2} × [0.05, 0.85], *f*_{*t*} ∈ [0, 1], and *u*_{*t*} ∈ [0, 1], let 𝒩_{8} = "
        "{(Δ*y*, Δ*x*) ∈ {−1, 0, 1}^{2} \\ {(0, 0)}}, *d*_{*ij*} = √(Δ*y*^{2} + Δ*x*^{2}), (*û*_{*x*}, "
        "*û*_{*y*}) = (Δ*x* / *d*_{*ij*}, Δ*y* / *d*_{*ij*}), and *Z*_{*d*} = 4 + 2√2 (*replicate* padding on "
        "elevation, zero on fire; *c*_{*w*} = 0.90, *c*_{*s*} = 1.40, *r*_{0} = 1.25, *c*_{*h*} = 1.40, "
        "*τ*_{sim} = 10^{−4}, *α*_{heat} = 0.25, *θ*_{ign} = 0.015, *k*_{*b*} = 0.60, *δ*_{sim} = 0.32):"
    )
    add(p_body(pa_1), pa_1)
    main_eqs, mis_a_eqs, mis_b_eqs = make_appendix_a_equations()
    for eq_xml in main_eqs:
        add(eq_xml)

    pa_2 = (
        "**Misspecification Regime A (dry duff recovery and smoldering).** After Eqs. (A1)–(A5), Regime A "
        "perturbs burned non-rock scars (*u* > *ε*_{rock} = 10^{−6}; unburned forest *u*_{0} ≥ 0.253) using "
        "*u*_{rec} = *u*_{cap}(1 − 0.3*h*), *M*_{*t*}^{scar} = 𝕀(*u*_{*t*} > *ε*_{rock}) · "
        "𝕀(*u*_{*t*+1}^{base} < *u*_{rec}) · 𝕀(*f*_{*t*} < *f*_{rec}), and 𝒵_{*t*} = 𝕀(*u*_{min} < "
        "*u*_{*t*+1} < *u*_{max}) · 𝕀(*f*_{*t*} < *f*_{smold}) (*u*_{cap} = 0.24, *ρ*_{rec} = 0.20, "
        "*f*_{rec} = 0.22, *ρ*_{smold} = 4.50, *u*_{min} = 0.08, *u*_{max} = 0.24, *f*_{smold} = 0.18, "
        "*w*_{min} = 0.15):"
    )
    add(p_body(pa_2), pa_2)
    for eq_xml in mis_a_eqs:
        add(eq_xml)

    pa_3 = (
        "**Misspecification Regime B (moist canopy needle-drop and thermal rebound).** Regime B tracks "
        "*B*_{*t*} = *B*_{*t*−1} ∨ ((*f*_{*t*} > 0.05) ∧ (*u*_{*t*} > *ε*_{rock})) with moisture-scaled "
        "ceiling *u*_{rec,B} = 0.42(0.4 + 0.6*h*), *M*_{*t*}^{B} = *B*_{*t*} · 𝕀(*u*_{*t*} > *ε*_{rock}) · "
        "𝕀(*u*_{*t*+1}^{base} < *u*_{rec,B}) · 𝕀(*f*_{*t*} < 0.28), and 𝒵_{*t*}^{B} = *B*_{*t*} · "
        "𝕀(*u*_{*t*} > *ε*_{rock}) · 𝕀(0.16 < *u*_{*t*+1} < 0.40) · 𝕀(*f*_{*t*} < 0.22) (*ρ*_{rec,B} = 0.22, "
        "*ρ*_{reb} = 2.40, 12.72% GT fuel increase, 0.00% unburned ignition):"
    )
    add(p_body(pa_3), pa_3)
    for eq_xml in mis_b_eqs:
        add(eq_xml)

    # =========================================================================
    # Appendix B: Extended Ablation Tables (B1-B6)
    # =========================================================================
    add(p_heading(1, "Appendix B. Extended Ablation and Control Tables"))

    # Table B1
    add(
        p_table_caption(
            "Table B1.",
            "Post-hoc range clamping (clamp(0, 1)) and monotonic clamping (clamp(0, *u*_{*t*})) ablation "
            "(3 seeds: 42–44, mean ± std). Firebreak columns report containment (%) / strip regrowth (%).",
        )
    )
    tb1_headers = ["Model", "64×64 IoU", "256×256 IoU", "64×64\nNeg. / Inc. (%)", "FB W1", "FB W2", "FB W3"]
    tb1_rows = [
        ["FC-NCA (Final)", "0.855 ± 0.005", "0.847 ± 0.009", "0.00 / 0.00", "100.0 / 0.0", "100.0 / 0.0", "100.0 / 0.0"],
        ["Unc. NCA (unclamped)", "0.841 ± 0.009", "0.809 ± 0.027", "5.39 / 28.05", "4.2 / 72.1", "58.3 / 63.8", "70.8 / 71.8"],
        ["Unc. NCA + clamp(0, 1)", "0.833 ± 0.009", "0.802 ± 0.017", "0.00 / 25.97", "4.2 / 80.2", "31.3 / 70.9", "66.7 / 75.7"],
        ["Unc. NCA + mono. clamp", "0.829 ± 0.005", "0.798 ± 0.020", "0.00 / 0.00", "6.3 / 0.0", "37.5 / 0.0", "64.6 / 0.0"],
        ["2D U-Net (GN, unclamped)", "0.763 ± 0.011", "0.637 ± 0.155", "9.44 / 21.26", "0.0 / 56.4", "75.0 / 51.8", "89.6 / 60.3"],
        ["2D U-Net (GN) + clamp(0, 1)", "0.755 ± 0.025", "0.679 ± 0.113", "0.00 / 18.84", "0.0 / 62.2", "68.8 / 57.0", "87.5 / 65.0"],
        ["2D U-Net (GN) + mono. clamp", "0.756 ± 0.025", "0.659 ± 0.143", "0.00 / 0.00", "0.0 / 0.0", "72.9 / 0.0", "87.5 / 0.0"],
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

    # Table B2 (Now includes fair p_t0 = 0.25 for No-Norm U-Net and TT-Masked No-Norm U-Net!)
    add(
        p_table_caption(
            "Table B2.",
            "Fair *p*_{*t*0} = 0.25 oversampling applied across all synthetic architectures (3 seeds: 42–44, "
            "mean ± std). Firebreak column lists containment (%) across widths 1 / 2 / 3.",
        )
    )
    tb2_headers = ["Model", "*p*_{*t*0}", "*t* = 1 IoU", "64×64 IoU", "256×256 IoU", "64×64 Neg. / Inc. (%)", "FB W1 / W2 / W3 (%)"]
    tb2_rows = [
        ["FC-NCA (*τ* = 10^{−4})", "0.00", "0.711 ± 0.005", "0.841 ± 0.010", "0.836 ± 0.007", "**0.00 / 0.00**", "77.1 / 100.0 / 100.0"],
        ["FC-NCA (*τ* = 10^{−4})", "0.25", "0.809 ± 0.052", "0.844 ± 0.008", "0.844 ± 0.004", "**0.00 / 0.00**", "77.1 / 100.0 / 100.0"],
        ["FC-NCA (Final, *τ* = 10^{−2})", "0.25", "0.788 ± 0.042", "0.855 ± 0.005", "0.847 ± 0.009", "**0.00 / 0.00**", "**100.0 / 100.0 / 100.0**"],
        ["Unc. NCA", "0.00", "0.937 ± 0.019", "0.841 ± 0.009", "0.809 ± 0.027", "5.39 / 28.05", "4.2 / 58.3 / 70.8"],
        ["Unc. NCA", "0.25", "0.919 ± 0.020", "0.838 ± 0.002", "0.796 ± 0.017", "5.63 / 29.64", "4.2 / 47.9 / 62.5"],
        ["2D U-Net (GN)", "0.00", "0.950 ± 0.010", "0.763 ± 0.011", "0.637 ± 0.155", "9.44 / 21.26", "0.0 / 75.0 / 89.6"],
        ["2D U-Net (GN)", "0.25", "0.955 ± 0.007", "0.776 ± 0.006", "0.723 ± 0.024", "7.03 / 31.90", "4.2 / 70.8 / 89.6"],
        ["2D U-Net (No-Norm)", "0.00", "0.942 ± 0.017", "0.872 ± 0.007", "0.846 ± 0.010", "7.95 / 13.26", "0.0 / 25.0 / 50.0"],
        ["2D U-Net (No-Norm)", "0.25", "0.945 ± 0.005", "0.869 ± 0.018", "0.828 ± 0.039", "7.61 / 11.24", "4.2 / 56.2 / 62.5"],
        ["2D U-Net (No-Norm) + TT Mask", "0.25", "**0.960 ± 0.018**", "**0.897 ± 0.005**", "**0.897 ± 0.005**", "**0.00 / 0.00**", "**100.0 / 100.0 / 100.0**"],
    ]
    add(
        make_table(
            tb2_headers,
            tb2_rows,
            [2160, 480, 1140, 1140, 1140, 1340, 1898],
            ["left", "right", "right", "right", "right", "right", "right"],
            font_sz=12,
            section_breaks=(3, 5, 7),
            cell_pad_lr=28,
        )
    )

    # Table B3
    add(
        p_table_caption(
            "Table B3.",
            "Ignition gate threshold *τ* ablation on FC-NCA (3 seeds: 42–44, mean ± std): test inference sweep "
            "plus 3-seed retrained verification at *τ* = 10^{−2}. All rows maintain 0.00% fuel violations and "
            "0.0% strip regrowth.",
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
        ["Retrained (*p*_{*t*0} = 0)", "10^{−2}", "0.712 ± 0.002", "0.847 ± 0.004", "0.839 ± 0.001", "**100.0 ± 0.0**", "**0.0 ± 0.0**", "**100.0 / 100.0**"],
        ["FC-NCA (Final, *p*_{*t*0} = 0.25)", "10^{−2}", "**0.788 ± 0.042**", "**0.855 ± 0.005**", "**0.847 ± 0.009**", "**100.0 ± 0.0**", "**0.0 ± 0.0**", "**100.0 / 100.0**"],
    ]
    add(
        make_table(
            tb3_headers,
            tb3_rows,
            [1840, 680, 1080, 1100, 1100, 1120, 1160, 1218],
            ["left", "right", "right", "right", "right", "right", "right", "right"],
            font_sz=12,
            section_breaks=(6,),
            cell_pad_lr=30,
        )
    )

    # Table B4
    add(
        p_table_caption(
            "Table B4.",
            "Paired 20-episode long-range ember spotting failure suite (64×64, 32 steps, seed offset 40000, "
            "*p*_{spot} = 0.04, 5–10 cell downwind jumps; 3 seeds: 42–44, mean ± std). No model was trained "
            "on spotting trajectories.",
        )
    )
    tb4_headers = ["Model", "Clean Suite IoU", "Spotting IoU", "IoU Drop", "Spot-Fire Miss Rate (%)"]
    tb4_rows = [
        ["FC-NCA (Gate *τ* = 10^{−4})", "0.844 ± 0.004", "0.469 ± 0.001", "0.375 ± 0.005", "99.65 ± 0.19"],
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

    # Table B5: Complete 2x2 Post-Hoc & Train-Time Geodesic Reachability Masking Table
    add(
        p_table_caption(
            "Table B5.",
            "Post-hoc (PH, zero retraining) and train-time (TT) geodesic fuel-reachability masking controls "
            "(*τ* = 10^{−2}) across all three benchmarks (mean ± std). Synthetic rows pair *R*_{1} masking with "
            "monotonic fuel clamping (0.00% violations, 100.0% W1–W3 containment). NDWS rows apply a fire-only "
            "*R*_{*K*} cone mask (outside-cone mean *p* = 0.00000; Unconstrained NCA's internal fuel channel "
            "remains unchanged). On WSTS 128×128 counterfactual firebreaks, all-window breach (92 / 91 "
            "windows) includes 1 window with a pre-existing day-0 active spot already behind the strip; on all "
            "clean windows (91 / 90), every reachability-masked model (day-level *R*_{6}, substep 6× *R*_{1}, "
            "and TT Mask) achieves exact 0.00% breach.",
        )
    )
    tb5_headers = ["Benchmark", "Wrapped Model", "Primary Metric 1", "Primary Metric 2", "Primary Metric 3", "FB / Haze"]
    tb5_rows = [
        ["Synthetic", "Unc. NCA + PH Mask", "64 IoU: 0.836 ± 0.002", "256 IoU: 0.834 ± 0.004", "Neg/Inc: 0.00 / 0.00%", "W1–3: 100.0%"],
        ["Synthetic", "2D U-Net (GN) + PH Mask", "64 IoU: 0.757 ± 0.024", "256 IoU: 0.688 ± 0.120", "Neg/Inc: 0.00 / 0.00%", "W1–3: 100.0%"],
        ["Synthetic", "2D U-Net (No-Norm) + PH Mask", "64 IoU: 0.870 ± 0.015", "256 IoU: 0.867 ± 0.018", "Neg/Inc: 0.00 / 0.00%", "W1–3: 100.0%"],
        ["Synthetic", "2D U-Net (No-Norm) + TT Mask", "64 IoU: 0.897 ± 0.005", "256 IoU: 0.897 ± 0.005", "Neg/Inc: 0.00 / 0.00%", "W1–3: 100.0%"],
        ["NDWS", "Unc. NCA (*K* = 8) + PH Mask", "PR-AUC: 0.230 ± 0.004", "Macro: 0.254 ± 0.001", "F1: 0.336 ± 0.001", "Haze: 0.00000"],
        ["NDWS", "Unc. NCA (*K* = 32) + PH Mask", "PR-AUC: 0.238 ± 0.002", "Macro: 0.260 ± 0.004", "F1: 0.340 ± 0.003", "Haze: 0.00000"],
        ["NDWS", "2D U-Net (GN) + PH Mask (*K* = 8 / 32)", "PR-AUC: 0.257 / 0.270", "Macro: 0.274 / 0.291", "F1: 0.356 / 0.354", "Haze: 0.00000"],
        ["NDWS", "2D U-Net (No-Norm) + TT Mask (*K* = 8)", "PR-AUC: 0.244 ± 0.010", "Macro: 0.259 ± 0.002", "F1: 0.339 ± 0.006", "Haze: 0.00000"],
        ["WSTS 64/128", "Unc. NCA + PH Mask", "PR-AUC: 0.168 / 0.152", "F1: 0.259 / 0.253", "Re-burn: 38.1 / 38.8%", "All: 1.1/0.9% (0% clean)"],
        ["WSTS 64/128", "2D U-Net (GN) + PH Mask", "PR-AUC: 0.159 / 0.110", "F1: 0.239 / 0.157", "Re-burn: 23.3 / 36.8%", "All: 0.4/0.4%"],
        ["WSTS 64/128", "2D U-Net (No-Norm) + PH Mask", "PR-AUC: 0.204 / 0.179", "F1: 0.287 / 0.271", "Re-burn: 32.4 / 30.7%", "All: 0.2/0.0% (0% clean)"],
        ["WSTS 64/128", "2D U-Net (No-Norm) + TT Mask", "PR-AUC: 0.210 / 0.183", "F1: 0.296 / 0.278", "Re-burn: 31.5 / 29.7%", "All: 0.0 / 0.0%"],
    ]
    add(
        make_table(
            tb5_headers,
            tb5_rows,
            [920, 2360, 1480, 1480, 1480, 1578],
            ["left", "left", "right", "right", "right", "right"],
            font_sz=11,
            section_breaks=(4, 8),
            cell_pad_lr=24,
        )
    )

    # Table B6: AgnosticScarGatedHybridNCA theta_u Sensitivity Sweep
    add(
        p_table_caption(
            "Table B6.",
            "Initialization sensitivity and gradient-flow audit for Agnostic Scar-Gated Hybrid FC-NCA "
            "(*u*_{th,init} ∈ {0.30, 0.50, 0.70}, 3 seeds: 42–44, mean ± std). Every run maintains 0.00% "
            "negative fuel, 0.00% unburned spontaneous ignition, and 0.0% clean firebreak strip regrowth.",
        )
    )
    tb6_headers = ["Regime", "*u*_{th,init}", "Final *u*_{th}", "Mean |∂*L*/∂*θ*_{*u*}|", "64×64 IoU ↑", "64×64 PR-AUC ↑", "Fuel Inc. (%)"]
    tb6_rows = [
        ["Regime A (GT 7.3%)", "0.30", "0.355 ± 0.015", "9.7×10^{−4}", "0.666 ± 0.012", "0.874 ± 0.012", "5.96"],
        ["Regime A (GT 7.3%)", "0.50", "0.505 ± 0.001", "– (reused)", "0.669 ± 0.009", "0.879 ± 0.010", "6.30"],
        ["Regime A (GT 7.3%)", "0.70", "0.606 ± 0.027", "7.4×10^{−4}", "0.671 ± 0.012", "0.872 ± 0.014", "9.33"],
        ["Regime B (GT 12.7%)", "0.30", "0.350 ± 0.027", "1.1×10^{−3}", "0.813 ± 0.005", "0.928 ± 0.007", "14.10"],
        ["Regime B (GT 12.7%)", "0.50", "0.470 ± 0.027", "– (reused)", "0.818 ± 0.003", "0.938 ± 0.005", "15.07"],
        ["Regime B (GT 12.7%)", "0.70", "0.666 ± 0.009", "8.9×10^{−4}", "0.814 ± 0.002", "0.934 ± 0.004", "16.59"],
    ]
    add(
        make_table(
            tb6_headers,
            tb6_rows,
            [1760, 880, 1340, 1460, 1380, 1380, 1098],
            ["left", "right", "right", "right", "right", "right", "right"],
            font_sz=12,
            section_breaks=(3,),
            cell_pad_lr=32,
        )
    )

    # =========================================================================
    # Appendix C: Interactive Browser Workbench
    # =========================================================================
    add(p_heading(1, "Appendix C. Interactive Browser Workbench"))
    pc_1 = (
        "To inspect spatial errors and mid-rollout firebreak interventions across all three benchmarks, we "
        "built a browser-based inspection workbench (Figure 5). A FastAPI backend steps each model on GPU "
        "and streams fire and fuel grids over WebSocket to a canvas switching across the synthetic "
        "simulator, NDWS (1 km), and WildfireSpreadTS (375 m, 64×64 and 128×128). Predictions are colored "
        "against ground truth (red true positives, blue false positives, orange missed active cells) with "
        "elevation contours and 4-step front outlines; users can rewind, paint firebreaks or ignitions, and "
        "resume. Beneath the map, the *Fuel below zero* timeline plots negative-fuel cells per step and "
        "doubles as an interactive scrubber, with FC-NCA remaining at zero throughout."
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
    abs_words = len(re.sub(r"[*{}^_]", "", texts[0]).split())
    assert 185 <= abs_words <= 220, f"Abstract word count out of range [185, 220]: {abs_words}"
    total_words = len(re.sub(r"[*{}^_]", "", joined).split())
    for m in re.finditer(r"significan\w*", low):
        ctx = joined[max(0, m.start() - 100) : min(len(joined), m.end() + 100)]
        raise AssertionError(f"Unexpected significance wording: {ctx!r}")
    seen: List[int] = []
    for m in re.finditer(r"\[(\d+)\]", joined):
        num = int(m.group(1))
        assert 1 <= num <= n_refs, f"Out-of-range citation [{num}]"
        if num not in seen:
            seen.append(num)
    expected = list(range(1, n_refs + 1))
    assert seen == expected, f"Citation first-appearance order mismatch: got {seen}, expected {expected}"
    print(
        f"Verified Abstract ({abs_words} words), body prose ({total_words} words), "
        f"sequential citations [1]..[{n_refs}], zero em-dashes, zero banned words, zero significance overclaims.",
        flush=True,
    )


def verify_arithmetic(texts: Sequence[str]) -> None:
    checks = [
        ("Synthetic No-Norm U-Net drop -3.0%", round((0.846 - 0.872) / 0.872 * 100, 1), -3.0),
        ("Synthetic GN U-Net drop -16.5%", round((0.637 - 0.763) / 0.763 * 100, 1), -16.5),
        ("Synthetic FLOPs ratio 4.16x", round(266.556 / 64.089, 2), 4.16),
        ("NDWS FLOPs ratio 2.35x", round(1.253 / 0.533, 2), 2.35),
        ("WSTS 128 FLOPs ratio 1.98x", round(21.485 / 10.833, 2), 1.98),
        ("NDWS local Final PR-AUC 93.7%", round(0.340 / 0.363 * 100, 1), 93.7),
        ("WSTS 64->128 GN U-Net F1 -19.8%", round((0.207 - 0.258) / 0.258 * 100, 1), -19.8),
        ("WSTS 128 Final vs GN PR-AUC +20.4%", round((0.177 - 0.147) / 0.147 * 100, 1), 20.4),
        ("WSTS 128 Final vs GN F1 +30.9%", round((0.271 - 0.207) / 0.207 * 100, 1), 30.9),
        ("WSTS 128 Final vs Tiled PR-AUC +36.2%", round((0.177 - 0.130) / 0.130 * 100, 1), 36.2),
        ("WSTS 128 Final vs Nat128 GN PR-AUC +22.1%", round((0.177 - 0.145) / 0.145 * 100, 1), 22.1),
        ("WSTS 128 Final vs Nat128 NN PR-AUC +17.2%", round((0.177 - 0.151) / 0.151 * 100, 1), 17.2),
        ("WSTS 128 Final vs Nat128 NN F1 +7.5%", round((0.271 - 0.252) / 0.252 * 100, 1), 7.5),
        ("Exact unrounded Holm M=12 min adj p 0.0670", round(0.0055810915679556945 * 12, 4), 0.0670),
        ("Exact unrounded Holm M=42 LN PR-AUC p 0.0068", round(0.0001615285873413086 * 42, 4), 0.0068),
    ]
    for name, got, want in checks:
        assert got == want, f"Arithmetic mismatch for {name}: got {got}, expected {want}"
    joined = "\n".join(texts)
    for stale in ("16.8%", "+29.4%", "94.1%", "13.4%", "19.7%", "5.0% F1", "0.0672", "Pajouheshgar", "leave-one-year-out", "15,178"):
        assert stale not in joined, f"Found stale string in prose: {stale!r}"
    print(f"Verified {len(checks)} display-number arithmetic checks and zero stale strings.", flush=True)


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
    for ph in ("[YOUR_ACADEMIC_EMAIL]", "[REPO_URL]"):
        assert ph not in all_text, f"Found unreplaced placeholder {ph!r}!"
    assert "𝒮" not in doc_xml, "Found overloaded symbol 𝒮 in document XML!"
    assert "*" not in all_text, f"Found stray literal asterisk in XML: {all_text[all_text.find('*')-20:all_text.find('*')+20]!r}"
    cleaned = re.sub(r"doi:\s*\S+", "", all_text)
    assert "_" not in cleaned, f"Found raw underscore outside DOI: {cleaned[cleaned.find('_')-20:cleaned.find('_')+20]!r}"
    total_all_words = len(all_text.split())
    print(
        f"Verified full document XML ({total_all_words} total words incl. tables/captions/refs): "
        "zero em-dashes, zero stray asterisks, zero placeholders, zero overloaded 𝒮, zero banned words, zero raw underscores.",
        flush=True,
    )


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
    verify_prose(plain_texts, n_refs=22)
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
