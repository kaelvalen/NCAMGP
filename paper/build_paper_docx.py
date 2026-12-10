"""Build the publication-grade English manuscript paper/fc_nca_paper.docx (v4)
integrating all Phase A and Round 1-4 verified experimental results,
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
    'xmlns:wne="http://schemas.microsoft.com/office/2006/wordml" '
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
    "<cp:revision>5</cp:revision>"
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
    # Main simulator equations (A1)-(A5)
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

    # Misspecified Regime A perturbation equations (A6)-(A7)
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

    # Misspecified Regime B perturbation equations (A8)-(A9)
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
    mis_a_eqs = [
        p_omml_eq(a6, "A6", keep_next=True),
        p_omml_eq(a7, "A7"),
    ]
    mis_b_eqs = [
        p_omml_eq(a8, "A8", keep_next=True),
        p_omml_eq(a9, "A9"),
    ]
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
    add(p_center("23291164@ogrenci.ankara.edu.tr", sz=19, before=20, after=40))
    add(p_center("December 2026 (Preview Draft)", sz=20, before=40, after=240))

    add(p_center("Abstract", sz=22, bold=True, after=100))
    abs_txt = (
        "Autoregressive neural wildfire models achieve strong short-horizon accuracy but carry no physical "
        "guarantees: remaining fuel can drop below zero or regrow without source, and spatial normalization "
        "(GroupNorm) causes sharp accuracy collapse on larger grids. We propose a Fuel-Constrained Neural "
        "Cellular Automaton (FC-NCA, 15,048–21,192 parameters) that embeds non-negative, monotonically "
        "non-increasing fuel depletion and local ignition gating into a 3×3 update rule. Across a physical "
        "simulator and two satellite benchmarks (NDWS and WildfireSpreadTS), FC-NCA guarantees zero fuel "
        "violations and contains synthetic and real-satellite counterfactual firebreaks by construction, "
        "whereas unmasked 2D U-Nets, soft penalties, and monotonic clamping leak. Removing GroupNorm cures "
        "U-Net's resolution drop on both synthetic and WildfireSpreadTS grids; FC-NCA matches this "
        "12.7×–17.7× larger unnormalized U-Net on zero-shot 256×256 synthetic IoU (0.847 vs. 0.846) and "
        "128×128 WildfireSpreadTS F1/IoU (0.271/0.157) while surpassing post-hoc geodesic "
        "reachability-masked Unconstrained NCA on both satellite benchmarks. On single-day NDWS, "
        "multi-scale 2D U-Net leads across subsets due to non-local jumps and cloud occlusion. Under two "
        "synthetic misspecification regimes, strict monotonicity caps accuracy unless extended with a "
        "simulator-agnostic scar-gated recovery head (+131 parameters), and WildfireSpreadTS fire-level "
        "differences (*N* = 25) against strong baselines remain suggestive after Holm correction (*p* > 0.05)."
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
        "neighbors, and spread rate depends nonlinearly on wind direction, terrain slope, fuel load, and "
        "fuel moisture [1]: a front advancing downwind and upslope travels several times faster than one "
        "burning against the wind across identical fuel. Error accumulation over multi-step rollouts is the "
        "primary modeling obstacle. To forecast hours or days ahead, a model feeds its own prediction back "
        "as input, so small single-step errors compound into the initial condition of every subsequent step "
        "and can grow over 30 steps into spurious burning across large portions of the map."
    )
    add(p_body(p1_1), p1_1)

    p1_2 = (
        "Convolutional architectures widely used in this domain, such as 2D U-Net [2], exhibit two structural "
        "vulnerabilities. First, their outputs obey no physical constraints: while minimizing pixel-wise loss, "
        "a network regressing fire intensity and remaining fuel can drive fuel below zero or regenerate fuel "
        "inside cleared firebreaks regardless of parameter count (over 266,000 in 2D U-Net). Second, spatial "
        "normalization layers such as GroupNorm implicitly tie internal activations to training-chip fire "
        "density and grid dimensions, causing severe collapse when 64×64-trained networks transfer zero-shot "
        "to 128×128 or 256×256 domains; even when GroupNorm is removed to restore resolution transfer, "
        "unconstrained U-Nets still violate fuel physics and breach counterfactual firebreaks."
    )
    add(p_body(p1_2), p1_2)

    p1_3 = (
        "We test whether embedding non-negative monotonic fuel depletion and local ignition gating directly "
        "inside a compact 3×3 Neural Cellular Automaton (NCA) update rule eliminates physical violations, "
        "preserves accuracy across unseen grid sizes, and separates train-time constraint coupling from "
        "post-hoc masking. Our main findings and artifacts are threefold:"
    )
    add(p_body(p1_3), p1_3)

    c_1 = (
        "**Hard local fuel-depletion architecture and train-time coupling.** FC-NCA pairs the 3×3 local "
        "perception of Neural Cellular Automata [3] with a three-step constraint layer enforcing zero negative "
        "fuel, zero fuel regrowth, and zero spontaneous ignition regardless of learned weights. With a "
        "single unified specification (validation-selected gate *τ* = 10^{−2}), FC-NCA contains 100.0% of "
        "synthetic firebreaks (widths 1–3) and 100.0% of 128×128 satellite counterfactual firebreaks by "
        "construction where monotonic clamping, Soft-Penalty, and unmasked U-Nets leak. Compared against "
        "post-hoc geodesic fuel-reachability masking, train-time coupling outperforms masked Unconstrained "
        "NCA on both satellite benchmarks and avoids GroupNorm collapse."
    )
    c_2 = (
        "**Controlled separation of normalization, locality, and misspecification.** Removing GroupNorm "
        "(No-Norm 2D U-Net) cures U-Net's resolution-transfer drop on both synthetic (0.637 → 0.846 IoU) "
        "and WildfireSpreadTS (0.147 → 0.183 PR-AUC); FC-NCA matches this 12.7×–17.7× larger "
        "unnormalized U-Net on zero-shot 256×256 synthetic IoU (0.847 vs. 0.846, leading PR-AUC 0.969 vs. "
        "0.940) and 128×128 WildfireSpreadTS F1/IoU (0.271/0.157). Across NDWS [4] and WildfireSpreadTS [5], "
        "expanding NDWS substeps to *K* = 32 isolates 3×3 locality rather than *m*_{*t*} gating as the reach "
        "ceiling. Across two "
        "distinct misspecification regimes, strict monotonicity caps accuracy unless extended with a "
        "simulator-agnostic Scar-Gated Hybrid (+131 params), which ranks first in both regimes (0.669 and "
        "0.818 IoU) with zero negative fuel or unburned ignition."
    )
    c_3 = (
        "**Burned-pixel weak fuel supervision and open evaluation artifacts.** On WildfireSpreadTS, an "
        "auxiliary fuel-depletion penalty over observed training fire history cuts 128×128 re-burn false "
        "positives from 40.3% to 28.1% (32.0% at matched baseline recall, lifting inside-scar PR-AUC "
        "0.306 → 0.329; No-Norm U-Net retains lower re-burn FP at matched No-Norm recall) while lifting "
        "pooled PR-AUC from 0.171 to 0.177 (fire-level differences remain suggestive after Holm correction). "
        "All code, pinned manifests, simulators, and an interactive workbench are publicly released."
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
        "Lattimer [8] trained convolutional neural networks as fast surrogates of Rothermel-based wildland "
        "fire spread. Classical and surrogate approaches either require manual calibration of local "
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
        "extends NCAs to physical spatiotemporal dynamics, such as Richardson et al. [11], who learned "
        "reaction-diffusion and spatiotemporal biological patterns with NCAs. In physics-guided machine "
        "learning, physics-informed neural networks (PINNs) [12] penalize partial differential equation "
        "(PDE) residuals in the training loss, including recent wildfire parameter-learning formulations "
        "[13]; because penalties are soft, they reduce violations without guaranteeing adherence after "
        "training or under out-of-distribution interventions. Hard-constrained neural architectures address "
        "this gap directly: Beucler et al. [14] projected outputs onto exact mass and energy constraints, "
        "Donti et al. [15] enforced hard equality and inequality constraints via differentiable completion "
        "and correction (DC3), Richter-Powell et al. [16] parameterized divergence-free neural conservation "
        "laws, and Hansen et al. [17] projected predictive distributions onto conservation laws via "
        "ProbConserv. FC-NCA embeds hard inequality and monotonicity constraints into a compact 3×3 NCA "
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
        "Here *τ* = 10^{−2} is our unified ignition-gate threshold selected on a disjoint validation "
        "firebreak split (Section 4.1.2; full sensitivity across *τ* ∈ [10^{−4}, 0.15] in Table B3), "
        "𝒩_{3×3}(*i*, *j*) is the 3×3 Moore neighborhood including cell (*i*, *j*), and 𝕀(·) is the "
        "indicator function; all variables in Eqs. (2) and (3) are indexed cell-wise at (*i*, *j*). Because "
        "Eq. (1) is discontinuous, *m*_{*t*} acts as a detached binary gate (*stop-gradient*): gradients flow "
        "through *r*_{*t*}, *u*_{*t*}, *δ*_{*t*}, and *f*_{*t*} wherever *m*_{*t*} = 1 and are zeroed where "
        "*m*_{*t*} = 0. Eqs. (1)–(3) do not conserve *u*_{*t*} + *f*_{*t*} (fire dissipates via "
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
        "from burned fuel Δ*u*_{*t*} in Eq. (2)."
    )
    add(p_body(p3_5), p3_5)

    add(p_heading(2, "3.3 Unified Proposed Specification, Baselines, and Code Availability"))
    p3_spec = (
        "**Unified FC-NCA (Final) specification.** To present one unambiguous primary model across every "
        "main table, **FC-NCA (Final)** uses ignition gate *τ* = 10^{−2} across all three benchmarks, "
        "together with each domain's task-matched training setup: *p*_{*t*0} = 0.25 initial-window "
        "oversampling on synthetic multi-step rollouts (15,048 params), *K* = 8 internal substeps on "
        "single-day NDWS (18,632 params), and burned-pixel weak fuel depletion (*λ*_{dep} = 1.0) on 5-day "
        "WildfireSpreadTS (21,192 params). Individual component ablations (*τ* = 10^{−4}, *p*_{*t*0} = 0, "
        "*λ*_{dep} = 0, and *K* ∈ {16, 32}) are reported alongside and labeled explicitly as ablations."
    )
    add(p_body(p3_spec), p3_spec)

    p3_6 = (
        "**Baselines and controls.** Persistence repeats the initial fire mask unchanged. Rule-Based CA "
        "(synthetic only) tunes six parameters of a local heuristic via validation grid plus coordinate "
        "search. Soft-Penalty adds *λ*_{phys} · (mean(ReLU(−*u*)) + mean(ReLU(*u*_{*t*+1} − *u*_{*t*}))) "
        "with *λ*_{phys} = 1.0 to Unconstrained NCA's synthetic loss (distinct from PDE-residual PINNs [12]). "
        "The 2D U-Net [2] is a two-level encoder-decoder (widths 24 → 48 → 96 → 48 → 24), double 3×3 "
        "convolutions (padding = 1), GroupNorm(8) [18], SiLU activations, and bilinear upsampling, totaling "
        "266,690 (synthetic), 268,177 (NDWS), or 269,257 (WildfireSpreadTS) parameters. This compact U-Net "
        "fits 5-day autoregressive BPTT inside our 8 GB GPU budget; larger spatiotemporal models (U-TAE [9], "
        "ConvLSTM [10]) are left to future work. To isolate scaling and constraint mechanisms cleanly, we "
        "evaluate five additional controls: (a) sliding-window Tiled 2D U-Net running the 64×64-trained "
        "GroupNorm U-Net on overlapping 64×64 tiles (stride 32) with Hann (cosine) blending; (b) "
        "parameter-matched Per-Pixel LayerNorm 2D U-Net normalizing across *C* independently at each "
        "(*h*, *w*) so normalization is exactly invariant to (*H*, *W*); (c) **No-Norm 2D U-Net** replacing "
        "GroupNorm with identity and enabling convolution biases across both synthetic (266,210 params) and "
        "WildfireSpreadTS (268,777 params); (d) **Native 128×128-trained** GroupNorm and No-Norm 2D U-Nets "
        "trained directly on all 632 full 128×128 WildfireSpreadTS training crops (30 epochs); and (e) "
        "**Post-Hoc Geodesic Reachability Masking** (zero retraining), which applies at every step/day the "
        "exact *K*-step 3×3 Moore geodesic dilation mask over remaining-fuel cells (*u* > 0) starting from "
        "*f* > *τ* (coupled with monotonic fuel clamping on synthetic rollouts) to zero out any unreachable "
        "fire prediction."
    )
    add(p_body(p3_6), p3_6)

    p3_7 = (
        "**Training details.** Synthetic models train with multi-step BPTT (rollout horizon 4 → 8 → 16 at "
        "epochs 0, 20, and 45) minimizing Focal-BCE [19], Soft Dice [20], and remaining-fuel MSE. Satellite "
        "models lack ground-truth fuel labels and train with masked Focal-BCE [19] and Soft Dice [20], "
        "excluding cloudy or missing (NaN or −1) pixels from loss and metrics. On WildfireSpreadTS, "
        "burned-pixel weak fuel supervision adds *λ*_{dep} · mean(*u*_{*d*} | *x* ∈ ℋ_{*d*}), where "
        "ℋ_{*d*} contains training pixels confirmed active on days 0 to *d* and confirmed inactive on day "
        "*d* + 1 (valid mask only; zero test targets accessed during rollout). All runs use one 8 GB RTX "
        "5060 Laptop GPU with AdamW (weight decay 10^{−4}), CosineAnnealingLR (*η*_{min} = 10^{−4}), "
        "gradient clipping at 1.0, and bfloat16 mixed precision (Table 1). Note a temporal-memory asymmetry "
        "on WildfireSpreadTS: both NCAs propagate six hidden channels *c*_{*t*} across all 5 days, whereas "
        "autoregressive 2D U-Net is Markovian across days; recurrent encoder-decoders remain future work."
    )
    add(p_body(p3_7), p3_7)

    p3_avail = (
        "**Code and data availability.** The full PyTorch codebase, pinned 125-fire WildfireSpreadTS manifest "
        "(selection seed 2024), deterministic clean and misspecified simulator scripts, unit tests (63 offline "
        "and GPU tests), and reproducible evaluation pipelines are publicly maintained at "
        "https://github.com/kaelvalen/NCAMGP. An interactive FastAPI and WebSocket browser workbench is "
        "documented in Appendix C."
    )
    add(p_body(p3_avail), p3_avail)

    # Table 1: Reproducibility & Hyperparameter Summary
    add(
        p_table_caption(
            "Table 1.",
            "Architecture, unified FC-NCA (Final) specification, and training hyperparameters across all "
            "three benchmarks. All neural models use AdamW (weight decay 10^{−4}), CosineAnnealingLR "
            "(*η*_{min} = 10^{−4}), gradient clip 1.0, and bfloat16 mixed precision. Abbreviations: perc. = "
            "perception channels, GN(8) = 8-group GroupNorm, LR = initial learning rate, AR = autoregressive, "
            "*γ* = focal focusing parameter, *w*_{+} = positive class weight.",
        )
    )
    t1_headers = ["Setting", "Synthetic Simulator", "NDWS (1 km)", "WildfireSpreadTS (375 m)"]
    t1_rows = [
        ["FC-NCA (Final) spec", "*τ* = 10^{−2}, *p*_{*t*0} = 0.25", "*τ* = 10^{−2}, *K* = 8", "*τ* = 10^{−2}, *λ*_{dep} = 1.0"],
        ["Random seeds", "3 seeds (42, 43, 44)", "3 seeds (42, 43, 44)", "5 seeds (42–46)"],
        ["Params (FC / GN / No-Norm)", "15,048 / 266,690 / 266,210", "18,632 / 268,177 / –", "21,192 / 269,257 / 268,777"],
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
        "Active fire pixels typically occupy less than 10% of a grid, so a trivial all-zero predictor exceeds "
        "90% pixel accuracy. We omit pixel accuracy and report active-fire Intersection over Union (IoU), "
        "F1, threshold-independent Area Under the Precision-Recall Curve (PR-AUC), and precision/recall. "
        "Synthetic rollouts predict continuous fire intensity *f*_{*t*} ∈ [0, 1] and are evaluated at the "
        "fixed 0.15 active-fire cutoff matching the simulator's active-front regime, whereas satellite "
        "datasets provide binary detections and tune the decision threshold *θ*_{val} per model and seed "
        "strictly on the validation split to maximize F1. Fuel consistency is measured by negative fuel rate "
        "(*u* < −10^{−3}) and fuel increase rate (*u*_{*t*+1} > *u*_{*t*} + 10^{−3}), using *ε* = 10^{−3} to "
        "exclude sub-10^{−3} rounding. On multi-day WildfireSpreadTS rollouts, false re-ignition on burned "
        "scars is measured by the Re-burn false-positive rate (Re-burn FP):"
    )
    add(p_body(p3_metrics), p3_metrics)
    add(make_reburn_equation())
    p3_rb_def = (
        "where ℬ_{*d*} is the set of valid pixels on forecast day *d* ∈ {1, …, *T*} that were active in "
        "ground truth on at least one earlier day (0 to *d* − 1) and are confirmed inactive on day *d*, and "
        "*p*_{*d*}(*x*) is the predicted fire probability."
    )
    add(p_body(p3_rb_def), p3_rb_def)

    p3_8 = (
        "**Synthetic simulators.** We implemented a vectorized, deterministic 2D Rothermel-inspired [1] "
        "simulator (Appendix A, Eqs. A1–A5) in which wind- and slope-weighted heat flux converts burned fuel "
        "into fire intensity. Elevation, wind, moisture, and fuel fields use fixed pixel-space wavelengths so "
        "64×64 and 256×256 maps share identical per-cell statistics. Models train on 256 episodes (64×64), "
        "validate on 40, and test on 48 (seed offset 9000) over 32 steps; zero-shot scaling uses 16 episodes "
        "at 256×256. Synthetic IoU is pooled micro-IoU across episodes, steps, and pixels. To test model "
        "misspecification honestly, we also build two distinct non-monotonic simulators (Appendix A): Regime "
        "A (Eqs. A6–A7, dry-driven post-burn litter recovery with 7.32% ground-truth fuel-increase cell-steps "
        "and dry-wind smoldering flare-ups) and Regime B (Eqs. A8–A9, moisture-driven high-cap canopy "
        "needle-drop replenishment with 12.72% ground-truth fuel increase and upslope/wind thermal rebound). "
        "All synthetic models train across 3 seeds (42, 43, 44) and report mean ± std."
    )
    add(p_body(p3_8), p3_8)

    p3_9 = (
        "**NDWS (1 km, single-day).** NDWS [4] provides 1 km 64×64 satellite chips across the official split "
        "(14,979 train, 1,877 validation, 1,689 test), with cloud/missing pixels (−1) excluded from loss and "
        "metrics and initial fuel *u*_{0} set to scaled Normalized Difference Vegetation Index (NDVI). "
        "Because a 3×3 Moore rule advances at most 1 cell per step in Chebyshev (*L*_{∞}) distance, *K* "
        "internal substeps yield an exact causal cone of max(|Δ*y*|, |Δ*x*|) ≤ *K* km (diagonal Euclidean "
        "*L*_{2} reach *K*√2 km: 11.31, 22.63, and 45.25 km for *K* = 8, 16, 32). All NDWS distance bands "
        "use this exact *L*_{∞} metric. NCAs hold day-*t* forcing constant across *K* substeps and supervise "
        "step *K*; 2D U-Net predicts day *t* + 1 in one pass across 3 seeds (42, 43, 44)."
    )
    add(p_body(p3_9), p3_9)

    p3_10 = (
        "**WildfireSpreadTS (375 m, 5-day).** WildfireSpreadTS [5] provides 375 m VIIRS daily sequences "
        "across 2018, 2019, 2020, and 2021. We pinned a deterministic 125-fire manifest (selection seed 2024) "
        "by uniform sampling without replacement from eligible fires (≥ 6 consecutive active days and grid "
        "≥ 128×128; eligible/selected: 2018 102/45, 2019 35/35, 2020 113/25, 2021 100/20). A strict temporal "
        "year-based split assigns 2018–2019 to training (632 windows), 2021 to validation (129 windows), and "
        "2020 to testing (25 fires, 107 windows). Inputs comprise 16 calibrated channels, excluding "
        "uncalibrated Global Forecast System (GFS) wind direction and cross-year inconsistent GFS "
        "precipitation forecasts. Rollouts supply observed daily gridMET meteorology (oracle daily weather "
        "forcing), held constant across each day's *K* = 6 NCA substeps (30 steps total). Models train on "
        "64×64 crops (plus native 128×128 U-Net controls trained on all 632 full 128×128 crops) across 5 "
        "seeds (42–46) and evaluate on 64×64 and 128×128 test chips."
    )
    add(p_body(p3_10), p3_10)

    # =========================================================================
    # 4. Results and Discussion
    # =========================================================================
    add(p_heading(1, "4. Results and Discussion"))
    add(p_heading(2, "4.1 Synthetic Simulator and Ablations"))
    add(p_heading(3, "4.1.1 Main Benchmark, Zero-Shot Scaling, Normalization, and Reachability Controls"))

    p4_1 = (
        "Table 2 and Figure 1a,c,f summarize synthetic 64×64 test accuracy, 256×256 zero-shot scaling, and "
        "inference latency across core models and normalization controls (extended clamping and reachability "
        "tables appear in Appendix B). Comparing GroupNorm versus No-Norm 2D U-Net resolves the root cause "
        "of U-Net's synthetic scaling collapse: GroupNorm 2D U-Net reaches 0.763 ± 0.011 IoU at 64×64 and "
        "drops 16.5% to 0.637 ± 0.155 on 256×256, whereas removing GroupNorm (No-Norm 2D U-Net, 266,210 "
        "parameters) lifts 64×64 IoU to 0.872 ± 0.007 and preserves 0.846 ± 0.010 IoU on 256×256 (only a "
        "3.0% drop). Spatial normalization, not the encoder-decoder itself, therefore caused U-Net's "
        "resolution-transfer collapse. Even without GroupNorm, however, unmasked No-Norm 2D U-Net violates "
        "fuel physics (7.95 ± 0.32% negative fuel and 13.26 ± 3.74% fuel increase at 64×64) and leaks across "
        "firebreaks (Section 4.1.2). Meanwhile, **FC-NCA (Final)** (*τ* = 10^{−2}, *p*_{*t*0} = 0.25; 15,048 "
        "parameters) reaches 0.855 ± 0.005 IoU at 64×64, matches No-Norm U-Net on 256×256 IoU (0.847 ± 0.009 "
        "vs. 0.846 ± 0.010), exceeds No-Norm U-Net on 256×256 PR-AUC (0.969 ± 0.002 vs. 0.940 ± 0.031) with "
        "17.7× fewer parameters, and maintains exact 0.00% fuel violations."
    )
    add(p_body(p4_1), p4_1)

    p4_2 = (
        "Other engineering workarounds perform worse than removing GroupNorm (Table 2). Sliding-window cosine "
        "tiling (64×64 tiles, stride 32) moves GroupNorm U-Net only from 0.637 to 0.655 ± 0.142 IoU (PR-AUC "
        "0.791 → 0.770) while multiplying latency to 12.1× FC-NCA (254.7 vs. 21.1 ms/episode) because sparse "
        "peripheral tiles fall outside fire-centered training statistics. Per-Pixel LayerNorm lowers "
        "cross-seed standard deviation across *n* = 3 seeds (±0.155 → ±0.019) yet degrades 64×64 IoU to "
        "0.654 and drops 13.5% to 0.566 on 256×256. Soft-Penalty regularization (*λ*_{phys} = 1.0) on "
        "Unconstrained NCA cuts negative fuel (5.39% → 1.61%) and fuel increase (28.05% → 17.66%) without "
        "eliminating them. By contrast, wrapping unmasked baselines in post-hoc geodesic fuel-reachability "
        "masking plus monotonic fuel clamping (Table B5, zero retraining) forces 0.00% violations and 100.0% "
        "synthetic containment for every architecture, recovering 0.867 ± 0.018 256×256 IoU for No-Norm "
        "U-Net + Reach. Mask and 0.834 ± 0.004 for Unconstrained NCA + Reach. Mask (still below FC-NCA "
        "(Final)'s 0.847). On synthetic data where fuel is supervised, post-hoc geodesic masking is therefore "
        "a strong alternative for unnormalized U-Nets; Sections 4.2 and 4.3 show where train-time constraint "
        "coupling separates cleanly from post-hoc masking on real satellite data."
    )
    add(p_body(p4_2), p4_2)

    # Table 2: Core Synthetic Table (with No-Norm U-Net and unified FC-NCA Final)
    add(
        p_table_caption(
            "Table 2.",
            "Core synthetic 32-step test (64×64, 48 episodes) and zero-shot scaling (256×256, 16 episodes) "
            "results (3 seeds: 42–44, mean ± std; pooled micro-IoU; violation threshold *ε* = 10^{−3}). "
            "256×256 latency ratios report single-scene (*b* = 1) rollout time relative to FC-NCA (21.1 ms). "
            "Best value per metric within each scenario is shown in bold (including ties). Extended clamping, "
            "fair *p*_{*t*0} = 0.25, and geodesic reachability-mask tables appear in Appendix B. "
            "Abbreviations: cal. = validation-calibrated, GN = GroupNorm, LN = per-pixel LayerNorm.",
        )
    )
    t2_headers = ["Scenario", "Model", "Params", "IoU ↑", "PR-AUC ↑", "Neg. Fuel\n(%) ↓", "Fuel Inc.\n(%) ↓", "Lat.\nRatio"]
    t2_rows = [
        ["64×64", "Rule-Based CA", "0 (cal.)", "0.701", "0.856", "**0.00**", "**0.00**", "–"],
        ["64×64", "2D U-Net (GN)", "266,690", "0.763 ± 0.011", "0.918 ± 0.015", "9.44 ± 0.45", "21.26 ± 5.90", "–"],
        ["64×64", "2D U-Net (Per-Pixel LN)", "266,690", "0.654 ± 0.014", "0.838 ± 0.012", "9.18 ± 0.36", "7.75 ± 2.24", "–"],
        ["64×64", "2D U-Net (No-Norm)", "266,210", "**0.872 ± 0.007**", "**0.975 ± 0.004**", "7.95 ± 0.32", "13.26 ± 3.74", "–"],
        ["64×64", "Unconstrained NCA", "15,048", "0.841 ± 0.009", "0.961 ± 0.006", "5.39 ± 0.50", "28.05 ± 4.59", "–"],
        ["64×64", "Unc. NCA + Soft-Penalty (*λ*_{phys} = 1.0)", "15,048", "0.837 ± 0.005", "0.958 ± 0.004", "1.61 ± 0.41", "17.66 ± 2.80", "–"],
        ["64×64", "FC-NCA (Ablation: *τ* = 10^{−4}, *p*_{*t*0} = 0)", "15,048", "0.841 ± 0.010", "0.965 ± 0.005", "**0.00 ± 0.00**", "**0.00 ± 0.00**", "–"],
        ["64×64", "FC-NCA (Final: *τ* = 10^{−2}, *p*_{*t*0} = 0.25)", "15,048", "0.855 ± 0.005", "0.971 ± 0.002", "**0.00 ± 0.00**", "**0.00 ± 0.00**", "–"],
        ["256×256", "Rule-Based CA", "0 (cal.)", "0.651", "0.791", "**0.00**", "**0.00**", "–"],
        ["256×256", "2D U-Net (GN, full grid)", "266,690", "0.637 ± 0.155", "0.791 ± 0.161", "1.59 ± 0.54", "19.69 ± 23.55", "2.9×"],
        ["256×256", "2D U-Net (Tiled Cosine)", "266,690", "0.655 ± 0.142", "0.770 ± 0.169", "1.69 ± 0.65", "18.10 ± 18.13", "12.1×"],
        ["256×256", "2D U-Net (Per-Pixel LN)", "266,690", "0.566 ± 0.019", "0.735 ± 0.023", "1.28 ± 0.46", "4.29 ± 5.00", "–"],
        ["256×256", "2D U-Net (No-Norm)", "266,210", "0.846 ± 0.010", "0.940 ± 0.031", "1.91 ± 0.40", "6.20 ± 3.49", "–"],
        ["256×256", "Unconstrained NCA", "15,048", "0.809 ± 0.027", "0.924 ± 0.028", "0.91 ± 0.42", "27.45 ± 9.42", "1.0×"],
        ["256×256", "Unc. NCA + Soft-Penalty (*λ*_{phys} = 1.0)", "15,048", "0.781 ± 0.033", "0.893 ± 0.040", "0.55 ± 0.14", "16.37 ± 1.11", "1.0×"],
        ["256×256", "FC-NCA (Ablation: *τ* = 10^{−4}, *p*_{*t*0} = 0)", "15,048", "0.836 ± 0.007", "0.968 ± 0.005", "**0.00 ± 0.00**", "**0.00 ± 0.00**", "**1.0×**"],
        ["256×256", "FC-NCA (Final: *τ* = 10^{−2}, *p*_{*t*0} = 0.25)", "15,048", "**0.847 ± 0.009**", "**0.969 ± 0.002**", "**0.00 ± 0.00**", "**0.00 ± 0.00**", "**1.0×**"],
    ]
    add(
        make_table(
            t2_headers,
            t2_rows,
            [700, 2860, 720, 1080, 1080, 1080, 1080, 698],
            ["left", "left", "right", "right", "right", "right", "right", "right"],
            font_sz=13,
            section_breaks=(8,),
            cell_pad_lr=36,
        )
    )

    # Figure 1
    add(p_image("rId8", Path("paper/figures/fig1_clamp_ablation.png"), 1))
    add(
        p_figure_caption(
            "Figure 1.",
            "Synthetic ablation overview (3 seeds, mean ± std; lower error bars on non-negative percentages "
            "clipped at 0%). (a) Zero-shot 256×256 IoU: removing GroupNorm (No-Norm) cures U-Net's scaling "
            "drop (0.846 vs. 0.637), matching FC-NCA (Final) (0.847); adding post-hoc reachability masking "
            "reaches 0.867. (b) Model misspecification across Regime A (7.3% GT fuel increase) and Regime B "
            "(12.7% GT fuel increase): simulator-agnostic Scar-Gated Hybrid FC-NCA (+131 params) leads every "
            "baseline in both regimes (0.669 and 0.818 IoU). (c, f) 64×64 fuel increase and negative fuel: "
            "unmasked No-Norm U-Net retains 13.26% fuel increase and 7.95% negative fuel. (d, e) Firebreak "
            "containment and strip regrowth across widths 1–3: FC-NCA (Final) and No-Norm + Reach. Mask "
            "reach 100.0% / 0.0% by construction, whereas unmasked No-Norm U-Net leaks on 50%–100% of "
            "scenarios and monotonic clamping still breaches empty strips.",
        )
    )

    add(p_heading(3, "4.1.2 Firebreak Interventions and Validation Selection of Ignition Gate (*τ*)"))
    p4_3 = (
        "At step *t* = 8 of a 36-step rollout, a full-span zero-fuel strip is cut downwind ahead of the front "
        "across widths 1, 2, and 3 cells (16 scenarios/width). A scenario is contained if no cell behind the "
        "strip reaches 0.15 fire intensity through step 36; the ground-truth simulator achieves 100.0% "
        "containment and 0.0% strip regrowth at every width (Table 3)."
    )
    add(p_body(p4_3), p4_3)

    p4_4 = (
        "At *τ* = 10^{−4}, FC-NCA contains 100.0% of fires at widths 2 and 3 (0.0% regrowth), dropping to "
        "77.1 ± 3.6% (62.3 bleed cells) at width 1 due to a sub-threshold leading halo (10^{−4} < *f* < "
        "10^{−2}) crossing before step 8. To select *τ* without touching test episodes, we applied a "
        "pre-specified rule on a disjoint validation firebreak suite (seed offset 50000, 16 scenarios/width) "
        "and the 40-episode validation split: select the largest gate threshold *τ* ∈ {10^{−4}, 10^{−3}, "
        "10^{−2}, 5×10^{−2}, 0.10, 0.15} achieving 100.0% validation firebreak containment across widths 1–3 "
        "whose validation 64×64 IoU remains within 0.005 of the best validation IoU. On validation, "
        "*τ* = 10^{−4} gave 75.0% width-1 containment (0.8426 val IoU); *τ* = 10^{−3} reached 100.0% "
        "containment and best val IoU (0.8439); *τ* = 10^{−2} achieved 100.0% containment across widths 1–3 "
        "at 0.8397 val IoU (gap 0.0042 ≤ 0.005); and *τ* ≥ 5×10^{−2} fell outside the tolerance (0.8162 → "
        "0.7363). This rule selects *τ* = 10^{−2} cleanly. Retraining **FC-NCA (Final)** (*τ* = 10^{−2}, "
        "*p*_{*t*0} = 0.25) achieves 100.0 ± 0.0% containment and 0.0 bleed cells across widths 1–3 on test "
        "firebreaks (full test sweep in Table B3), and cross-benchmark checks confirm *τ* = 10^{−2} leaves "
        "WildfireSpreadTS identical within 0.0002 PR-AUC and NDWS *K* = 8 F1/IoU unchanged (0.334 / 0.200; "
        "PR-AUC 0.244 vs. 0.246). By contrast, unmasked No-Norm 2D U-Net leaks severely across firebreaks "
        "(0.0% / 25.0% / 50.0% containment, 29.4%–37.9% strip regrowth, 91.5–422.1 bleed cells), alongside "
        "GroupNorm U-Net, Per-Pixel LN U-Net, Unconstrained NCA, and Soft-Penalty (38.9%–88.1% regrowth). "
        "Step-wise monotonic clamping zeroes regrowth (0.0%) yet still leaks because *δf*_{*t*} remains "
        "decoupled from Δ*u*_{*t*}; only coupling fire to reachable fuel (train-time in FC-NCA or post-hoc "
        "geodesic masking in Table B5) blocks empty-strip crossing."
    )
    add(p_body(p4_4), p4_4)

    # Table 3: Firebreak (with No-Norm U-Net and FC-NCA Final)
    add(
        p_table_caption(
            "Table 3.",
            "Mid-rollout synthetic firebreak intervention (inserted at *t* = 8, 16 scenarios/width, 3 seeds, "
            "mean ± std): containment (%) / strip fuel regrowth (%). Ground-truth simulator gives 100.0 / 0.0 "
            "at all widths. Best value per metric is shown in bold (including ties). Post-hoc geodesic "
            "reachability masking recovers 100.0 / 0.0 for all baselines by construction (Table B5).",
        )
    )
    t3_headers = ["Model", "Width 1", "Width 2", "Width 3"]
    t3_rows = [
        ["FC-NCA (Final: *τ* = 10^{−2}, *p*_{*t*0} = 0.25)", "**100.0 ± 0.0** / **0.0 ± 0.0**", "**100.0 ± 0.0** / **0.0 ± 0.0**", "**100.0 ± 0.0** / **0.0 ± 0.0**"],
        ["FC-NCA (Ablation: *τ* = 10^{−4}, *p*_{*t*0} = 0)", "77.1 ± 3.6 / **0.0 ± 0.0**", "**100.0 ± 0.0** / **0.0 ± 0.0**", "**100.0 ± 0.0** / **0.0 ± 0.0**"],
        ["Unconstrained NCA", "4.2 ± 3.6 / 72.1 ± 5.9", "58.3 ± 25.3 / 63.8 ± 7.2", "70.8 ± 19.1 / 71.8 ± 8.0"],
        ["Unconstrained NCA + mono. clamp", "6.3 ± 6.3 / **0.0 ± 0.0**", "37.5 ± 32.5 / **0.0 ± 0.0**", "64.6 ± 28.2 / **0.0 ± 0.0**"],
        ["Unc. NCA + Soft-Penalty (*λ*_{phys} = 1.0)", "2.1 ± 3.6 / 88.1 ± 4.8", "43.8 ± 22.5 / 64.6 ± 10.1", "66.7 ± 13.0 / 70.6 ± 8.5"],
        ["2D U-Net (GN)", "0.0 ± 0.0 / 56.4 ± 3.4", "75.0 ± 12.5 / 51.8 ± 22.1", "89.6 ± 13.0 / 60.3 ± 22.0"],
        ["2D U-Net (No-Norm)", "0.0 ± 0.0 / 37.9 ± 26.0", "25.0 ± 12.5 / 29.4 ± 15.8", "50.0 ± 34.8 / 30.9 ± 16.4"],
        ["2D U-Net (GN) + mono. clamp", "0.0 ± 0.0 / **0.0 ± 0.0**", "72.9 ± 3.6 / **0.0 ± 0.0**", "87.5 ± 12.5 / **0.0 ± 0.0**"],
        ["2D U-Net (Per-Pixel LN)", "16.7 ± 9.5 / 41.5 ± 12.7", "85.4 ± 14.4 / 38.9 ± 16.7", "95.8 ± 3.6 / 44.4 ± 10.2"],
    ]
    add(
        make_table(
            t3_headers,
            t3_rows,
            [3350, 1982, 1982, 1984],
            ["left", "right", "right", "right"],
            font_sz=14,
        )
    )

    add(p_heading(3, "4.1.3 First-Step (*t* = 1) Diagnosis, Fair *p*_{*t*0} = 0.25 Verification, and Spotting Limit"))
    p4_5 = (
        "At *t* = 1, baseline FC-NCA (*p*_{*t*0} = 0) scores 0.711 ± 0.005 IoU versus 0.937 for Unconstrained "
        "NCA, 0.950 for GroupNorm U-Net, and 0.942 for No-Norm U-Net, with 0.998 precision and 0.712 recall "
        "(96% of missed front cells fall in [0.075, 0.15) just below the 0.15 cutoff; zero ignitions are "
        "blocked by *m*_{*t*}). Because BPTT samples start times *t*_{0} uniformly over 40-step episodes, "
        "*t*_{0} = 0 (unburned *u* ≈ 0.76 under hot spots *f* ≈ 0.49 vs. mid-rollout *u* ≈ 0.15, *f* ≈ 0.31) "
        "appears in only 1/25 to 1/37 of windows. Starting from ground truth at *t*_{0} = 8 (*c*_{0} = 0) "
        "restores one-step IoU to 0.938 (Figure 2). Applying *p*_{*t*0} = 0.25 oversampling fairly across "
        "architectures (Table B2) lifts FC-NCA (*τ* = 10^{−4}) step-1 IoU to 0.809 ± 0.052 (and **FC-NCA "
        "(Final)** with *τ* = 10^{−2}, *p*_{*t*0} = 0.25 achieves 0.788 ± 0.042 at *t* = 1 alongside 0.855 "
        "64×64 IoU and 0.847 256×256 IoU) while preserving model rankings against Unconstrained NCA and "
        "GroupNorm U-Net. On a separate paired 20-episode downwind ember-spotting suite (5–10 cell jumps, "
        "*p*_{spot} = 0.04; Table B4), all locally trained models fail similarly (FC-NCA 0.844 → 0.469 IoU, "
        "99.65% ember miss rate; Unconstrained NCA 0.848 → 0.479; GroupNorm U-Net 0.775 → 0.455), confirming "
        "zero-shot failure of local rules under non-local ignitions."
    )
    add(p_body(p4_5), p4_5)

    # Figure 2
    add(p_image("rId9", Path("paper/figures/fig2_step1_diagnosis.png"), 2))
    add(
        p_figure_caption(
            "Figure 2.",
            "Synthetic step-1 (*t* = 1) diagnosis and *p*_{*t*0} = 0.25 verification (3 seeds, mean ± std). "
            "(a) Per-step IoU over the 32-step rollout; *p*_{*t*0} = 0.25 oversampling lifts FC-NCA step-1 "
            "IoU from 0.711 to 0.809. (b) Recall (thick) and precision (dotted, ×), confirming the step-1 "
            "deficit is purely low recall. (c) One-step IoU from ground-truth states at varying *t*_{0} with "
            "zeroed hidden state (*c*_{0} = 0), isolating the drop to *t*_{0} = 0.",
        )
    )

    add(p_heading(3, "4.1.4 Two Misspecification Regimes and Simulator-Agnostic Hybrid FC-NCA"))
    p4_mis = (
        "Because the clean simulator shares FC-NCA's monotonic inductive bias, Table 4 tests two distinct "
        "non-monotonic simulators (Appendix A): Regime A (7.32% ground-truth fuel increase from dry-driven "
        "duff recovery plus dry-wind smoldering flare-ups) and Regime B (12.72% ground-truth fuel increase "
        "from moisture-driven high-cap canopy needle-drop replenishment plus upslope/wind thermal rebound). "
        "Clean-trained models follow Table 2 trajectories and reflect only ground-truth drift. When retrained "
        "on Regime A, strict FC-NCA hits a ceiling of 0.506 ± 0.004 IoU, trailing Unconstrained NCA (0.656, "
        "−0.150), Soft-Penalty (0.635), and GroupNorm U-Net (0.628); on Regime B, strict FC-NCA reaches "
        "0.796 ± 0.004 IoU, tying Unconstrained NCA (0.796). To test whether hard constraints can relax "
        "selectively without hardcoding simulator constants, we evaluate a **simulator-agnostic Scar-Gated "
        "Hybrid FC-NCA** (15,179 parameters, +131 over strict FC-NCA) that tracks internal cumulative burned "
        "fuel *b*_{*t*+1} = clamp(*b*_{*t*} + Δ*u*_{*t*}, 0, 1) (*b*_{0} = 0) and gates bounded learned "
        "recovery *ρ*_{*t*} = σ(*z*_{2}) and scar smoldering *η*_{*t*} = σ(*z*_{3}) strictly to previously "
        "burned non-rock cells (*b*_{*t*} > *τ*, *u*_{*t*} > 0) below a learned scalar ceiling "
        "*u*_{th} = σ(*θ*_{*u*}) (initialized neutrally at 0.50). Across both regimes (Table 4 and Figure "
        "1b), Agnostic Hybrid FC-NCA ranks first over every unconstrained baseline: 0.669 ± 0.009 IoU and "
        "0.879 PR-AUC in Regime A (learned *u*_{th} = 0.505 ± 0.001) and 0.818 ± 0.003 IoU and 0.938 PR-AUC "
        "in Regime B (learned *u*_{th} = 0.470 ± 0.027), while preserving 0.00% negative fuel, 0.00% unburned "
        "spontaneous ignition (vs. 0.15%–15.00% for baselines), and 0.0% clean firebreak regrowth (vs. "
        "35.7%–91.0% for unconstrained baselines)."
    )
    add(p_body(p4_mis), p4_mis)

    # Table 4: Misspecification Regimes A & B (Agnostic Hybrid FC-NCA)
    add(
        p_table_caption(
            "Table 4.",
            "Model-misspecification tests across Regime A (7.32% GT fuel increase, Eqs. A6–A7) and Regime B "
            "(12.72% GT fuel increase, Eqs. A8–A9; 64×64, 48 test episodes, 32 steps, 3 seeds: 42–44, mean ± "
            "std; all models trained directly on each regime). Agnostic Hybrid FC-NCA uses zero hardcoded "
            "simulator thresholds (learned *u*_{th} = 0.505 in A, 0.470 in B). Unburn. Spont. reports "
            "spontaneous ignition (%) on unburned maps; Clean FB W2/W3 reports strip fuel regrowth (%) on "
            "clean firebreaks. Best value per metric within each regime is shown in bold.",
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
        "Tables 5–6 and Figure 3 report 3-seed NDWS test results (*N* = 1,689 chips). On the full split "
        "(Table 5), 2D U-Net leads in PR-AUC (0.269 ± 0.008 vs. 0.244 ± 0.001 for **FC-NCA (Final)** (*K* = 8) "
        "and 0.235 ± 0.004 for Unconstrained NCA), F1 (0.354 vs. 0.334), and IoU (0.215 vs. 0.200). "
        "Partitioning the 1,689 chips by exact Chebyshev (*L*_{∞}) spread distance explains this gap: 727 "
        "chips (43.04%; 676 under *L*_{2}) spread locally within 8 km, 760 chips (45.00%; 811 under *L*_{2}) "
        "jump beyond 8 km (259 in 8 < *d* ≤ 16 km, 424 in 16 < *d* ≤ 32 km, 77 beyond 32 km), 157 chips "
        "(9.30%) undergo clear-sky overnight extinction (zero next-day fire, ≥ 80% valid), and 45 chips "
        "(2.66%) have heavily clouded day-(*t* + 1) targets (< 80% valid, zero visible fire); overlapping "
        "these four disjoint subsets, 99 chips (5.86%) have > 5% cloud cover on day *t*."
    )
    add(p_body(p4_8), p4_8)

    p4_9 = (
        "On local chips (≤ 8 km, 727 chips), FC-NCA (Final, *K* = 8) attains 93.7% of U-Net's PR-AUC "
        "(0.340 vs. 0.363; 0.341 at *τ* = 10^{−4}) with 14.4× fewer parameters (18,632 vs. 268,177). "
        "Persistence scores highest in fixed-threshold F1 (0.403) and IoU (0.252) on this slow-moving local "
        "subset while trailing learned models by roughly 2× in PR-AUC (0.170 vs. 0.324–0.363). On clear-sky "
        "extinction chips, false-positive pixel rates stay below 0.13% (FC-NCA 0.084%, U-Net 0.075%, "
        "Unconstrained NCA 0.131%). Applying post-hoc geodesic reachability masking to "
        "Unconstrained NCA (*K* = 8, Table 5 and Table B5) yields 0.230 ± 0.004 pooled PR-AUC (and 0.238 at "
        "*K* = 32), still below trained FC-NCA (0.244 at *K* = 8, 0.259 at *K* = 32), confirming that "
        "train-time constraint coupling improves pooled ranking beyond post-hoc cone masking alone. In the "
        "unsupervised fuel channel, Unconstrained NCA drives fuel negative in 96.51% of cells (*K* = 8) and "
        "92.63% (*K* = 32), whereas FC-NCA stays at 0.00% across all *K* (single-pass U-Net: N/A)."
    )
    add(p_body(p4_9), p4_9)

    p4_ndws_k = (
        "Expanding FC-NCA substeps from *K* = 8 to 16 and 32 (Tables 5–6, Figure 3b) lifts overall pooled "
        "PR-AUC from 0.246 (ablation *τ* = 10^{−4}) to 0.252 and 0.259, tracking the exact *L*_{∞} cone "
        "(8–16 km: 0.230 → 0.244 vs. U-Net 0.250; 16–32 km: 0.128 → 0.149 vs. 0.157; > 32 km: 0.035 vs. "
        "0.070). Training Unconstrained NCA at *K* = 32 yields only 0.040 on *d* > 32 km (and 0.238 overall), "
        "isolating 3×3 locality rather than *m*_{*t*} gating as the primary ceiling, while F1 stays flat "
        "(0.334 → 0.332) and batch latency scales 3.97× (74.1 → 294.3 ms). At the chip level (paired "
        "two-sided Wilcoxon signed-rank tests [21], *n* = 1,487 positive-target chips for PR-AUC, "
        "*n* = 1,689 for F1/IoU; Holm-adjusted [22] across *M* = 15 tests; note that chips sampled from the "
        "same wildfire event are not strictly independent because NDWS metadata omits fire identifiers), "
        "2D U-Net leads both NCAs across all metrics (overall ΔPR-AUC = −0.043 and −0.037, Holm *p* < "
        "10^{−13}), FC-NCA (*K* = 32) improves chip PR-AUC over *K* = 8 "
        "(+0.0063, Holm *p* = 1.2×10^{−17}), and Unconstrained NCA edges FC-NCA on chip-level macro PR-AUC "
        "(−0.0077 at *K* = 8, Holm *p* = 7.2×10^{−9}; −0.0066 at *K* = 32, Holm *p* = 1.2×10^{−8}) despite "
        "FC-NCA leading in pooled pixel-level PR-AUC."
    )
    add(p_body(p4_ndws_k), p4_ndws_k)

    # Table 5: NDWS Full Test (with FC-NCA Final, Unc + Reach. Mask, and K ablations)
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
        ["Unc. NCA (*K* = 8) + Reach. Mask", "18,632", "0.230 ± 0.004", "0.336 ± 0.001", "0.202 ± 0.001", "96.51 ± 0.29", "7.63 ± 10.45", "–"],
        ["Unconstrained NCA (*K* = 32)", "18,632", "0.238 ± 0.002", "0.340 ± 0.003", "0.205 ± 0.002", "92.63 ± 0.70", "0.29 ± 0.30", "–"],
        ["FC-NCA (Final: *K* = 8, *τ* = 10^{−2})", "18,632", "0.244 ± 0.001", "0.334 ± 0.002", "0.200 ± 0.002", "**0.00 ± 0.00**", "**0.00 ± 0.00**", "**74.1 ± 0.2**"],
        ["FC-NCA (Ablation: *K* = 8, *τ* = 10^{−4})", "18,632", "0.246 ± 0.001", "0.334 ± 0.002", "0.200 ± 0.002", "**0.00 ± 0.00**", "**0.00 ± 0.00**", "**74.1 ± 0.2**"],
        ["FC-NCA (Ablation: *K* = 16)", "18,632", "0.252 ± 0.001", "0.331 ± 0.005", "0.199 ± 0.003", "**0.00 ± 0.00**", "**0.00 ± 0.00**", "147.9 ± 0.0"],
        ["FC-NCA (Ablation: *K* = 32)", "18,632", "0.259 ± 0.005", "0.332 ± 0.005", "0.199 ± 0.003", "**0.00 ± 0.00**", "**0.00 ± 0.00**", "294.3 ± 0.1"],
    ]
    add(
        make_table(
            t5n_headers,
            t5n_rows,
            [2500, 680, 1040, 1010, 1010, 1040, 1000, 1018],
            ["left", "right", "right", "right", "right", "right", "right", "right"],
            font_sz=13,
            section_breaks=(5,),
            cell_pad_lr=30,
        )
    )

    # Table 6: NDWS Subsets & K-Substep Reach Bands
    add(
        p_table_caption(
            "Table 6.",
            "NDWS diagnostic subset and Chebyshev (*L*_{∞}) distance-band breakdown (3 seeds: 42–44, mean; "
            "PR-AUC / F1 / IoU). FC-NCA (Final, *K* = 8, *τ* = 10^{−2}) gives 0.340 local PR-AUC and "
            "identical F1/IoU to *τ* = 10^{−4}; *K* = 16 and 32 are *τ* = 10^{−4} ablations. Best value per "
            "metric within each subset is shown in bold.",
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
            "NDWS (1 km, single-day) satellite benchmark (3 seeds, mean ± std). (a) Overall PR-AUC, F1, and "
            "IoU across all 1,689 test chips, showing that post-hoc reachability-masked Unconstrained NCA "
            "(0.230 PR-AUC) still trails trained FC-NCA (Final, 0.244). (b) *K*-substep PR-AUC progression "
            "across Chebyshev (*L*_{∞}) distance bands: expanding *K* from 8 to 32 closes over half the "
            "reachable jump gap while > 32 km chips stay near floor even without *m*_{*t*}. (c) Internal "
            "*K* = 8 fuel violation rates (lower error bars clipped at 0%, y-axis capped at 100%; U-Net: N/A).",
        )
    )

    # =========================================================================
    # 4.3 WildfireSpreadTS (Split into 4.3.1, 4.3.2, 4.3.3)
    # =========================================================================
    add(p_heading(2, "4.3 Real Satellite Data II: WildfireSpreadTS (375 m, 5-Day)"))
    add(p_heading(3, "4.3.1 Scaling, Normalization, and Native-128 Training"))
    p4_10 = (
        "Table 7 presents 5-day autoregressive test results pooled across all 107 test windows (5 seeds: "
        "42–46) on 64×64 and 128×128 chips. For **FC-NCA (Final)** (*λ*_{dep} = 1.0, *τ* = 10^{−2}), "
        "*λ*_{dep} = 1.0 was selected on 2021 validation from {0.1, 0.25, 0.5, 1.0} for re-burn reduction "
        "(39.5% → 31.9%) subject to PR-AUC non-inferiority (0.2353 vs. 0.2345). Comparing all six U-Net "
        "variants isolates why GroupNorm fails on 128×128 zero-shot chips: 64×64-trained GroupNorm U-Net "
        "drops 19.8% in pooled F1 (0.258 → 0.207, matching Persistence at 0.209) as precision collapses from "
        "0.221 to 0.147. Neither Cosine Tiling (0.130 PR-AUC; 0.203 F1, where peripheral tiles fall outside "
        "fire-centered 64×64 training crops and erase U-Net's speed advantage at 7.96 vs. 8.07 ms/window for "
        "FC-NCA) nor Per-Pixel LayerNorm (0.091 PR-AUC) resolves the drop. Training natively on all 632 full "
        "128×128 training crops (30 epochs) also lowers accuracy for both GroupNorm (0.145 PR-AUC, 0.242 F1) "
        "and No-Norm U-Net (0.151 PR-AUC, 0.252 F1; −0.0214 macro F1 vs. 64×64-trained No-Norm, *p* = "
        "0.0015, 5/25 wins) because 128×128 crops dilute active-fire pixel density 4× per crop relative to "
        "fire-centered 64×64 crops."
    )
    add(p_body(p4_10), p4_10)

    p4_11 = (
        "Removing GroupNorm on 64×64-trained U-Net (**2D U-Net No-Norm**, 268,777 parameters) cures U-Net's "
        "WSTS scaling collapse: it leads 64×64 accuracy (0.208 PR-AUC, 0.286 F1, 0.167 IoU) and preserves "
        "0.183 PR-AUC, 0.271 F1, and 0.157 IoU on zero-shot 128×128. **FC-NCA (Final)** (21,192 parameters) "
        "matches this 12.7×-larger unnormalized U-Net on 128×128 F1 (0.271 vs. 0.271) and IoU (0.157 vs. "
        "0.157), trails by 0.006 in PR-AUC (0.177 vs. 0.183), and exceeds full-grid GroupNorm (+20.4% "
        "PR-AUC, +30.9% F1), Tiled (+36.2% PR-AUC), Native 128 GroupNorm (+22.1% PR-AUC, +12.0% F1), and "
        "Native 128 No-Norm (+17.2% PR-AUC, +7.5% F1) U-Nets with 3× tighter cross-seed std and 0.00% fuel "
        "violations (vs. 38.65 ± 23.78% negative fuel for Unconstrained NCA). Post-hoc geodesic reachability "
        "masking (Table B5) separates train-time coupling cleanly: masked Unconstrained NCA still trails "
        "trained FC-NCA (Final) at 64×64 (0.168 vs. 0.200 PR-AUC) and 128×128 (0.152 vs. 0.177), and masking "
        "GroupNorm U-Net shifts normalization statistics and collapses 128×128 performance to 0.110 PR-AUC "
        "and 0.157 F1, whereas masked No-Norm U-Net retains 0.204 / 0.179 PR-AUC and 0.287 / 0.271 F1."
    )
    add(p_body(p4_11), p4_11)

    # Table 7: WSTS Pooled (with Native 128 No-Norm, unified FC-NCA Final, fixed 64x64 bolding!)
    add(
        p_table_caption(
            "Table 7.",
            "WildfireSpreadTS 5-day autoregressive (AR) test results (5 seeds: 42–46, mean ± std; pooled "
            "across all 107 test windows). All models train on 632 64×64 crops (30 epochs) except Native 128 "
            "GN and No-Norm U-Nets (632 full 128×128 crops, 30 epochs). 2D U-Net variants and Persistence "
            "carry no fuel state (N/A). Best value per metric within each grid size is shown in bold "
            "(including ties).",
        )
    )
    t7_headers = ["Grid", "Model", "Params", "PR-AUC ↑", "F1 ↑", "IoU ↑", "Prec. ↑", "Rec. ↑", "Re-burn FP\n(%) ↓", "Neg. Fuel\n(%) ↓"]
    t7_rows = [
        ["64×64", "Persistence", "0", "0.067", "0.214", "0.120", "0.179", "0.267", "54.5", "N/A"],
        ["64×64", "2D U-Net (GN, AR)", "269,257", "0.184 ± 0.012", "0.258 ± 0.014", "0.148 ± 0.009", "0.221 ± 0.011", "0.313 ± 0.041", "**24.1 ± 3.1**", "N/A"],
        ["64×64", "2D U-Net (No-Norm)", "268,777", "**0.208 ± 0.011**", "**0.286 ± 0.009**", "**0.167 ± 0.006**", "0.233 ± 0.009", "0.375 ± 0.034", "32.1 ± 2.9", "N/A"],
        ["64×64", "2D U-Net (Per-Pixel LN)", "269,257", "0.109 ± 0.016", "0.201 ± 0.026", "0.112 ± 0.016", "0.131 ± 0.025", "**0.473 ± 0.095**", "58.9 ± 11.7", "N/A"],
        ["64×64", "Unconstrained NCA", "21,192", "0.167 ± 0.005", "0.257 ± 0.003", "0.147 ± 0.002", "0.204 ± 0.007", "0.346 ± 0.013", "42.6 ± 4.5", "38.40 ± 23.18"],
        ["64×64", "FC-NCA (Ablation: *λ*_{dep} = 0)", "21,192", "0.194 ± 0.009", "0.273 ± 0.007", "0.158 ± 0.005", "0.224 ± 0.005", "0.351 ± 0.018", "41.3 ± 1.9", "**0.00 ± 0.00**"],
        ["64×64", "FC-NCA (Final: *λ*_{dep} = 1.0)", "21,192", "0.200 ± 0.003", "0.283 ± 0.002", "0.165 ± 0.002", "**0.257 ± 0.010**", "0.316 ± 0.016", "30.3 ± 2.4", "**0.00 ± 0.00**"],
        ["128×128", "Persistence", "0", "0.054", "0.209", "0.117", "0.176", "0.257", "53.9", "N/A"],
        ["128×128", "2D U-Net (GN, full grid)", "269,257", "0.147 ± 0.011", "0.207 ± 0.009", "0.115 ± 0.005", "0.147 ± 0.009", "0.353 ± 0.037", "30.6 ± 3.9", "N/A"],
        ["128×128", "2D U-Net (GN, Native 128)", "269,257", "0.145 ± 0.004", "0.242 ± 0.007", "0.138 ± 0.004", "0.199 ± 0.009", "0.308 ± 0.012", "26.1 ± 3.3", "N/A"],
        ["128×128", "2D U-Net (No-Norm, Native 128)", "268,777", "0.151 ± 0.013", "0.252 ± 0.014", "0.144 ± 0.009", "0.203 ± 0.016", "0.334 ± 0.023", "26.2 ± 3.5", "N/A"],
        ["128×128", "2D U-Net (No-Norm, 64-trained)", "268,777", "**0.183 ± 0.009**", "**0.271 ± 0.007**", "**0.157 ± 0.005**", "0.227 ± 0.011", "0.341 ± 0.034", "30.3 ± 3.9", "N/A"],
        ["128×128", "2D U-Net (Tiled Cosine)", "269,257", "0.130 ± 0.014", "0.203 ± 0.022", "0.113 ± 0.013", "0.170 ± 0.017", "0.256 ± 0.044", "**19.2 ± 4.6**", "N/A"],
        ["128×128", "2D U-Net (Per-Pixel LN)", "269,257", "0.091 ± 0.013", "0.185 ± 0.026", "0.102 ± 0.015", "0.120 ± 0.023", "**0.437 ± 0.090**", "57.5 ± 11.7", "N/A"],
        ["128×128", "Unconstrained NCA", "21,192", "0.148 ± 0.006", "0.249 ± 0.003", "0.142 ± 0.002", "0.198 ± 0.007", "0.335 ± 0.014", "43.4 ± 4.4", "38.65 ± 23.78"],
        ["128×128", "FC-NCA (Ablation: *λ*_{dep} = 0)", "21,192", "0.171 ± 0.007", "0.260 ± 0.005", "0.149 ± 0.003", "0.218 ± 0.005", "0.321 ± 0.015", "40.3 ± 1.9", "**0.00 ± 0.00**"],
        ["128×128", "FC-NCA (Final: *λ*_{dep} = 1.0)", "21,192", "0.177 ± 0.002", "**0.271 ± 0.002**", "**0.157 ± 0.002**", "**0.257 ± 0.012**", "0.288 ± 0.014", "28.1 ± 2.5", "**0.00 ± 0.00**"],
    ]
    add(
        make_table(
            t7_headers,
            t7_rows,
            [580, 1790, 570, 900, 900, 900, 900, 900, 890, 968],
            ["left", "left", "right", "right", "right", "right", "right", "right", "right", "right"],
            font_sz=11,
            section_breaks=(7,),
            cell_pad_lr=24,
        )
    )

    add(p_heading(3, "4.3.2 Matched-Recall Re-burn and Counterfactual Firebreaks"))
    p4_12 = (
        "Because **FC-NCA (Final)** tunes to a higher validation threshold than baseline FC-NCA (0.550 vs. "
        "0.510, lowering recall from 0.321 to 0.288 on 128×128), we evaluated Re-burn FP at exact per-seed "
        "matched recall alongside threshold-free PR-AUC restricted strictly to previously burned pixels "
        "(base rate 0.189 at 64×64, 0.184 at 128×128). Matched to baseline FC-NCA recall (0.351 at 64×64, "
        "0.321 at 128×128), FC-NCA (Final) cuts Re-burn FP by −7.5 percentage points (41.3% → 33.8 ± 1.5%) "
        "at 64×64 and −8.3 percentage points (40.3% → 32.0 ± 1.6%) at 128×128 while lifting inside-scar "
        "PR-AUC from 0.313 to 0.331 ± 0.006 (64×64) and from 0.306 to 0.329 ± 0.005 (128×128): roughly "
        "two-thirds of the raw −12.2 pp reduction reflects improved scar discrimination and one-third "
        "reflects the higher validation cutoff. Matched against **2D U-Net (No-Norm)** recall (0.375 at "
        "64×64, 0.341 at 128×128), however, FC-NCA (Final) shows higher Re-burn FP (36.1 ± 3.1% vs. "
        "32.1 ± 2.9% at 64×64; 34.2 ± 3.8% vs. 30.3 ± 3.9% at 128×128) and slightly lower inside-scar PR-AUC "
        "(0.331 vs. 0.345 at 64×64; 0.329 vs. 0.334 at 128×128). Weak fuel supervision therefore closes much "
        "of FC-NCA's scar re-burning deficit relative to baseline FC-NCA without surpassing No-Norm U-Net at "
        "equal recall."
    )
    add(p_body(p4_12), p4_12)

    p4_12b = (
        "To evaluate operational firebreak interventions on real satellite imagery, we inserted downwind "
        "zero-fuel, non-burnable landcover strips ahead of day-0 active fire across valid 128×128 test "
        "windows (92 windows at width 2, 91 at width 3; width 1 is omitted at 375 m rasterization because "
        "diagonal Moore adjacency bridges single-cell diagonal cuts; 5 seeds). Because day-0 fire is zeroed "
        "on the strip and no sub-threshold halo crosses before day 0, FC-NCA enforces 0.0 ± 0.0% barrier "
        "breach (0.0 bleed cells, 0.00% strip regrowth) **by construction** across all windows including "
        "every active window whose unblocked rollout reaches the protected zone (*n* = 11 at width 2 and "
        "*n* = 9 at width 3 for FC-NCA Final). By contrast, unmasked baselines fail sharply: Unconstrained "
        "NCA breached 86.0% (width 2) and 96.0% (width 3) of active windows with 61.6%–63.6% strip fuel "
        "regrowth, and GroupNorm 2D U-Net breached 74.5% (width 2, 141.4 bleed cells) and 69.0% (width 3, "
        "137.9 bleed cells) despite receiving zero fuel and non-burnable landcover on the cleared strip. "
        "Post-hoc day-level *R*_{6} reachability masking (Table B5) removes most leakage yet leaves 0.2%–1.1% "
        "residual breach across all windows when multi-step fire routes around strip endpoints or leaks via "
        "fuel-free rollouts, whereas FC-NCA maintains 0.0% breach with an explicit depleting fuel field."
    )
    add(p_body(p4_12b), p4_12b)

    add(p_heading(3, "4.3.3 Fire-Level Statistical Analysis"))
    p4_13 = (
        "Because overlapping windows from the same fire violate independence, we pooled predictions per "
        "fire, averaged scores over 5 seeds, and ran two-sided paired Wilcoxon signed-rank tests [21] with "
        "10,000-sample paired bootstrap 95% confidence intervals over the *N* = 25 independent test fires "
        "(Table 8). Within the original *M* = 12 core family (rows 1, 2, 5, and 6), exact unrounded Holm "
        "correction [22] yields minimum adjusted *p* = 0.0670 (from unrounded *p* = 0.005581; none < 0.05). "
        "Across all *M* = 36 tests in Table 8 (12 rows × 3 metrics), only one entry against the degraded "
        "Per-Pixel LN U-Net survives Holm adjustment (128×128 PR-AUC *p*_{adj} = 0.0058); all comparisons "
        "against GroupNorm, Tiled, Native 128 GN, Native 128 No-Norm, 64-trained No-Norm U-Nets, and "
        "Unconstrained NCA remain suggestive (*p*_{adj} ≥ 0.1156), including FC-NCA (Final) vs. Native 128 "
        "GN (18/25 wins, raw *p* = 0.0035 F1, 0.0042 IoU) and vs. Native 128 No-Norm (17/25 wins, raw "
        "*p* = 0.0126 F1/IoU). On 64×64, FC-NCA (Final) is statistically indistinguishable from 64-trained "
        "No-Norm U-Net (ΔPR-AUC = +0.012, *p* = 0.4261; ΔF1 = +0.017, *p* = 0.6612), whereas baseline FC-NCA "
        "trails No-Norm U-Net (ΔPR-AUC = −0.032, raw *p* = 0.0136). Direct fire-level differences between "
        "FC-NCA (Final) and baseline FC-NCA on 128×128 are small (ΔPR-AUC = +0.0005, *p* = 0.9544; ΔF1 = "
        "+0.0053, *p* = 0.4291), confirming that pooled gains concentrate on large multi-day fires where scar "
        "re-burning was severest."
    )
    add(p_body(p4_13), p4_13)

    p4_14 = (
        "Table 7 and Table 8 differ in magnitude because Table 7 computes pixel-pooled micro-averages over "
        "107 windows whereas Table 8 computes macro-averages over 25 fires. For 128×128 PR-AUC against "
        "GroupNorm U-Net, the pooled gap is +0.024 while the macro gap is +0.010, whose bootstrap 95% CI "
        "([+0.0004, +0.0215]) excludes zero despite Wilcoxon *p* = 0.1034 because right-skew from a few large "
        "multi-window fires lifts the mean over rank differences. Against Unconstrained NCA on 128×128, "
        "pooled F1 (+0.011) and IoU (+0.007) are positive while fire-level macro differences flip sign "
        "(ΔF1 = −0.006, *p* = 0.7971; ΔIoU = −0.003, *p* = 0.7751), confining FC-NCA's consistent edge over "
        "Unconstrained NCA to threshold-free ranking (ΔPR-AUC = +0.016, raw *p* = 0.0240) and zero violations."
    )
    add(p_body(p4_14), p4_14)

    # Table 8: WSTS Paired Significance (M=36 tests across 12 rows, exact unrounded Holm)
    add(
        p_table_caption(
            "Table 8.",
            "WildfireSpreadTS fire-level paired comparisons (*N* = 25 independent fires; 5-seed averaged). "
            "Each cell reports model minus competitor macro difference, uncorrected two-sided Wilcoxon "
            "*p*-value [21] (4 decimals), and 10,000-sample paired bootstrap 95% CI. Exact unrounded Holm "
            "correction [22] yields minimum adjusted *p* = 0.0670 across the *M* = 12 original core tests "
            "(rows 1, 2, 5, 6; none < 0.05). Across all *M* = 36 tests here, only one entry against degraded "
            "Per-Pixel LN U-Net (marked †) survives at *p*_{adj} < 0.05 (*p*_{adj} = 0.0058); all comparisons "
            "against GroupNorm, Tiled, Native 128 GN, Native 128 No-Norm, 64-trained No-Norm U-Nets, and "
            "Unconstrained NCA remain suggestive (*p*_{adj} ≥ 0.1156).",
        )
    )
    t8_headers = ["Grid", "Comparison", "Δ PR-AUC", "Δ F1", "Δ IoU"]
    t8_rows = [
        ["64×64", "FC-NCA (Base) vs. U-Net (GN)", "+0.005 (*p* = 0.6071)\n[−0.0061, +0.0194]", "+0.013 (*p* = 0.0918)\n[−0.0016, +0.0286]", "+0.008 (*p* = 0.1060)\n[−0.0010, +0.0171]"],
        ["64×64", "FC-NCA (Base) vs. Unc. NCA", "+0.013 (*p* = 0.0056)\n[+0.0026, +0.0257]", "+0.002 (*p* = 0.9308)\n[−0.0084, +0.0135]", "+0.001 (*p* = 0.9584)\n[−0.0056, +0.0077]"],
        ["64×64", "FC-NCA (Base) vs. U-Net (No-Norm)", "−0.032 (*p* = 0.0136)\n[−0.0845, +0.0010]", "−0.030 (*p* = 0.1886)\n[−0.0834, +0.0029]", "−0.028 (*p* = 0.1677)\n[−0.0797, +0.0011]"],
        ["64×64", "FC-NCA (Final) vs. U-Net (No-Norm)", "+0.012 (*p* = 0.4261)\n[−0.0118, +0.0490]", "+0.017 (*p* = 0.6612)\n[−0.0067, +0.0529]", "+0.016 (*p* = 0.7089)\n[−0.0041, +0.0510]"],
        ["128×128", "FC-NCA (Base) vs. U-Net (GN)", "+0.010 (*p* = 0.1034)\n[+0.0004, +0.0215]", "+0.026 (*p* = 0.0370)\n[+0.0032, +0.0492]", "+0.017 (*p* = 0.0397)\n[+0.0031, +0.0307]"],
        ["128×128", "FC-NCA (Base) vs. Unc. NCA", "+0.016 (*p* = 0.0240)\n[+0.0041, +0.0288]", "−0.006 (*p* = 0.7971)\n[−0.0247, +0.0117]", "−0.003 (*p* = 0.7751)\n[−0.0138, +0.0067]"],
        ["128×128", "FC-NCA (Base) vs. U-Net (Tiled)", "+0.022 (*p* = 0.0223)\n[+0.0064, +0.0395]", "+0.029 (*p* = 0.0086)\n[+0.0082, +0.0498]", "+0.018 (*p* = 0.0066)\n[+0.0058, +0.0304]"],
        ["128×128", "FC-NCA (Base) vs. U-Net (LN)", "+0.059 (*p* = 0.0002)†\n[+0.0295, +0.0934]", "+0.046 (*p* = 0.0019)\n[+0.0245, +0.0681]", "+0.028 (*p* = 0.0016)\n[+0.0145, +0.0413]"],
        ["128×128", "FC-NCA (Base) vs. U-Net (Nat. 128 GN)", "+0.014 (*p* = 0.3458)\n[−0.0035, +0.0383]", "+0.033 (*p* = 0.0047)\n[+0.0141, +0.0521]", "+0.018 (*p* = 0.0051)\n[+0.0077, +0.0291]"],
        ["128×128", "FC-NCA (Final) vs. U-Net (Nat. 128 GN)", "+0.015 (*p* = 0.3914)\n[−0.0020, +0.0370]", "+0.038 (*p* = 0.0035)\n[+0.0164, +0.0604]", "+0.022 (*p* = 0.0042)\n[+0.0092, +0.0360]"],
        ["128×128", "FC-NCA (Final) vs. U-Net (Nat. 128 NN)", "+0.013 (*p* = 0.9544)\n[−0.0037, +0.0351]", "+0.023 (*p* = 0.0126)\n[+0.0074, +0.0394]", "+0.014 (*p* = 0.0126)\n[+0.0046, +0.0237]"],
        ["128×128", "FC-NCA (Final) vs. U-Net (No-Norm, 64)", "−0.004 (*p* = 0.1615)\n[−0.0142, +0.0081]", "+0.001 (*p* = 0.7103)\n[−0.0134, +0.0171]", "+0.001 (*p* = 0.7103)\n[−0.0074, +0.0100]"],
    ]
    add(
        make_table(
            t8_headers,
            t8_rows,
            [740, 2480, 2020, 2020, 2038],
            ["left", "left", "center", "center", "center"],
            font_sz=11,
            section_breaks=(4, 9),
            cell_pad_lr=24,
        )
    )

    # Figure 4
    add(p_image("rId11", Path("paper/figures/fig4_wsts_benchmark.png"), 4))
    add(
        p_figure_caption(
            "Figure 4.",
            "WildfireSpreadTS (375 m VIIRS, 5 days) benchmark (5 seeds, mean ± std). (a, b) Daily PR-AUC "
            "on 64×64 and 128×128 test splits, including FC-NCA (Final, *λ*_{dep} = 1.0), 2D U-Net (No-Norm), "
            "and Native 128×128-trained 2D U-Net (GN). (c) Multi-day re-burn false-positive rate at "
            "validation cutoffs: weak fuel supervision reduces FC-NCA's 128×128 re-burn rate from 40.3% to "
            "28.1% (32.0% at matched baseline recall; 34.2% at matched No-Norm recall vs. No-Norm's 30.3%).",
        )
    )

    # =========================================================================
    # 4.4 Discussion and Limitations
    # =========================================================================
    add(p_heading(2, "4.4 Discussion and Limitations"))
    p4_disc1 = (
        "**Train-time constraint coupling versus post-hoc geodesic masking.** Across both satellite "
        "benchmarks, FC-NCA outperforms Unconstrained NCA in pooled pixel-level PR-AUC (NDWS 0.244 vs. 0.235 "
        "at *K* = 8; 0.259 vs. 0.238 at *K* = 32; WildfireSpreadTS 64×64 0.200 vs. 0.167; 128×128 0.177 vs. "
        "0.148) even when chip-level NDWS macro PR-AUC reverses sign (Holm *p* = 7.2×10^{−9}, noting "
        "non-independence of same-event chips). Direct measurements confirm that Unconstrained NCA and "
        "GroupNorm U-Net emit persistent off-front probability haze outside the causal cone (NDWS *K* = 8: "
        "0.00175 and 0.00092 mean probability; WildfireSpreadTS 128×128: 0.11118 and 0.09403, or 6,388 and "
        "5,403 FP probability mass/window), whereas FC-NCA zeroes outside-cone haze by construction. "
        "However, post-hoc geodesic reachability masking (Table B5) also zeroes outside-cone haze "
        "and enforces 100% synthetic firebreak containment by construction without retraining; therefore, "
        "haze zeroing and firebreak blocking are structural properties rather than training discoveries. "
        "What train-time coupling uniquely provides is verified by three controls: (1) post-hoc masked "
        "Unconstrained NCA still trails trained FC-NCA on NDWS (0.230 vs. 0.244 at *K* = 8; 0.238 vs. 0.259 "
        "at *K* = 32) and WildfireSpreadTS 128×128 (0.152 vs. 0.177); (2) masking GroupNorm U-Net perturbs "
        "spatial statistics and collapses WSTS 128×128 (0.110 PR-AUC); and (3) day-level *R*_{6} masking "
        "still leaves 0.2%–1.1% WSTS firebreak breach while FC-NCA maintains 0.0% breach with an explicit "
        "depleting fuel state in a 12.7× smaller model than No-Norm U-Net."
    )
    add(p_body(p4_disc1), p4_disc1)

    p4_disc2 = (
        "**Role of normalization, zero fuel violations, and misspecification.** Removing GroupNorm proves "
        "that spatial normalization, not convolutional receptive field, caused U-Net's zero-shot scaling "
        "collapse on both synthetic and WildfireSpreadTS grids. Because satellite datasets lack ground-truth "
        "biomass labels, exact 0.00% fuel violations act as a structural sanity check and operational "
        "counterfactual guarantee rather than an accuracy proxy. Meanwhile, the clean synthetic benchmark "
        "(0.855 / 0.847 IoU), the strict misspecification ceiling (0.506 in Regime A), and the "
        "simulator-agnostic Scar-Gated Hybrid recovery across Regimes A and B (0.669 and 0.818 IoU with "
        "0.00% negative fuel and unburned ignition) define when hard constraints help: enforce strict "
        "monotonicity where physical invariants hold, and expose bounded burn-history-gated source terms "
        "where post-burn recovery or smoldering occurs. Four main limitations bound these results:"
    )
    add(p_body(p4_disc2), p4_disc2)

    lim1 = (
        "**Local receptive field and non-local ignitions.** Even at *K* = 32 substeps (3.97× compute), a 3×3 "
        "local rule cannot bridge disconnected ignitions across unburned gaps or long-range spotting (99.65% "
        "synthetic ember miss rate; 0.035 vs. 0.070 PR-AUC on NDWS *d* > 32 km jumps, where removing "
        "*m*_{*t*} yields only 0.040)."
    )
    lim2 = (
        "**Indirect fuel initialization and scar re-burning.** Weak fuel supervision cuts FC-NCA's 128×128 "
        "re-burn FP from 40.3% to 28.1% (32.0% at matched baseline recall) without external labels, yet "
        "initial fuel *u*_{0} remains an NDVI proxy and No-Norm U-Net still attains lower re-burn FP at "
        "matched recall (30.3% vs. 34.2%)."
    )
    lim3 = (
        "**Statistical power, oracle weather forcing, and baseline scope.** The 2020 WildfireSpreadTS test "
        "split contains 25 independent fires, leaving comparisons against strong U-Net variants and "
        "Unconstrained NCA suggestive after Holm correction, and NDWS lacks fire IDs for clustered testing. "
        "Five-day rollouts also use observed daily gridMET meteorology (oracle forcing), and autoregressive "
        "2D U-Net carries no hidden state across days; 4-fold cross-year evaluation, forecast meteorology, "
        "and recurrent baselines (U-TAE [9], ConvLSTM [10]) remain future work."
    )
    lim4 = (
        "**Synthetic step-1 cold start.** Oversampling *p*_{*t*0} = 0.25 lifts FC-NCA's step-1 IoU from "
        "0.711 to 0.788–0.809 without hurting rollout accuracy, yet a gap to Unconstrained NCA (0.919) and "
        "No-Norm U-Net (0.942) remains due to cold hidden-state initialization (*c*_{0} = 0) and single-step "
        "consumption bounds."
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
        "Embedding non-negative monotonic fuel depletion and local ignition gating inside a compact 3×3 "
        "Neural Cellular Automaton enforces hard physical invariants that post-hoc range clamping, monotonic "
        "clamping, Soft-Penalty regularization, and unmasked 2D U-Nets fail to preserve under counterfactual "
        "firebreaks on synthetic and real 128×128 satellite imagery. Controlled normalization ablations show "
        "that spatial GroupNorm caused U-Net's resolution-transfer collapse on both synthetic and "
        "WildfireSpreadTS grids; once GroupNorm is removed, **FC-NCA (Final)** matches a 12.7×–17.7× larger "
        "unnormalized 2D U-Net on zero-shot 256×256 synthetic IoU (0.847 vs. 0.846, leading PR-AUC 0.969 vs. "
        "0.940) and 128×128 WildfireSpreadTS F1/IoU (0.271 / 0.157) with tighter seed stability. While "
        "post-hoc geodesic reachability masking can restore synthetic firebreak containment for unnormalized "
        "U-Nets by construction, train-time constraint coupling outperforms masked Unconstrained NCA across "
        "both satellite benchmarks, avoids GroupNorm collapse, and cuts 128×128 re-burn false positives from "
        "40.3% to 28.1% (32.0% at matched baseline recall) when paired with burned-pixel weak fuel "
        "supervision. Equally, our stress tests map clear boundaries: 3×3 locality trails multi-scale CNNs on "
        "disconnected NDWS jumps even at *K* = 32, and strict monotonicity caps accuracy under non-monotonic "
        "physics unless extended with a simulator-agnostic scar-gated recovery head (+131 parameters), which "
        "outperforms all unconstrained baselines across two distinct misspecification regimes (0.669 and "
        "0.818 IoU). Coupling local FC-NCA rules with a sparse long-range spotting module upstream of the "
        "constraint layer is the natural next step."
    )
    add(p_body(p5_1), p5_1)

    # =========================================================================
    # References ([1]-[22], verified primary sources, strict sequential order)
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
    # Appendix A: Exact Synthetic Simulator Equations (Main + Regime A + Regime B)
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

    main_eqs, mis_a_eqs, mis_b_eqs = make_appendix_a_equations()
    for eq_xml in main_eqs:
        add(eq_xml)

    pa_2 = (
        "**Misspecification Regime A (dry duff recovery and smoldering flare-ups).** After Eqs. (A1)–(A5), "
        "Regime A adds two strictly Markovian perturbations inside burned non-rock scars (*u* > *ε*_{rock} = "
        "10^{−6}; unburned forest satisfies *u*_{0} ≥ 0.253 > *u*_{cap}). With *u*_{rec} = *u*_{cap}(1 − 0.3*h*), "
        "scar mask *M*_{*t*}^{scar} = 𝕀(*u*_{*t*} > *ε*_{rock}) · 𝕀(*u*_{*t*+1}^{base} < *u*_{rec}) · "
        "𝕀(*f*_{*t*} < *f*_{rec}), and smoldering zone 𝒵_{*t*} = 𝕀(*u*_{min} < *u*_{*t*+1} < *u*_{max}) · "
        "𝕀(*f*_{*t*} < *f*_{smold}) using *u*_{cap} = 0.24, *ρ*_{rec} = 0.20, *f*_{rec} = 0.22, *ρ*_{smold} = "
        "4.50, *u*_{min} = 0.08, *u*_{max} = 0.24, *f*_{smold} = 0.18, and *w*_{min} = 0.15:"
    )
    add(p_body(pa_2), pa_2)
    for eq_xml in mis_a_eqs:
        add(eq_xml)

    pa_3 = (
        "**Misspecification Regime B (moist canopy needle-drop replenishment and thermal scorch rebound).** "
        "To test generalization to a physically distinct violation with opposite moisture dependence and a "
        "higher fuel ceiling, Regime B tracks burned history *B*_{*t*} = *B*_{*t*−1} ∨ ((*f*_{*t*} > 0.05) ∧ "
        "(*u*_{*t*} > *ε*_{rock})) and defines a moisture-scaled ceiling *u*_{rec,B} = 0.42(0.4 + 0.6*h*), "
        "scar mask *M*_{*t*}^{B} = *B*_{*t*} · 𝕀(*u*_{*t*} > *ε*_{rock}) · 𝕀(*u*_{*t*+1}^{base} < *u*_{rec,B}) "
        "· 𝕀(*f*_{*t*} < 0.28), and thermal-rebound zone 𝒵_{*t*}^{B} = *B*_{*t*} · 𝕀(*u*_{*t*} > *ε*_{rock}) "
        "· 𝕀(0.16 < *u*_{*t*+1} < 0.40) · 𝕀(*f*_{*t*} < 0.22), where ‖∇*z*‖ is the central-difference terrain "
        "slope magnitude, *ρ*_{rec,B} = 0.22, and *ρ*_{reb} = 2.40 (yielding 12.72% ground-truth fuel-increase "
        "cell-steps and exact 0.00% unburned spontaneous ignition):"
    )
    add(p_body(pa_3), pa_3)
    for eq_xml in mis_b_eqs:
        add(eq_xml)

    # =========================================================================
    # Appendix B: Extended Ablation Tables (B1-B5)
    # =========================================================================
    add(p_heading(1, "Appendix B. Extended Ablation and Control Tables"))

    # Table B1: Post-hoc clamping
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

    # Table B2: Fair p_t0 = 0.25 across all 3 synthetic models
    add(
        p_table_caption(
            "Table B2.",
            "Fair *p*_{*t*0} = 0.25 oversampling applied across three synthetic architectures (3 seeds: 42–44, "
            "mean ± std; FC-NCA rows shown at *τ* = 10^{−4} to isolate *p*_{*t*0} independently of *τ*). "
            "Firebreak column lists containment (%) across widths 1 / 2 / 3.",
        )
    )
    tb2_headers = ["Model", "*p*_{*t*0}", "*t* = 1 IoU (P / R)", "64×64 IoU", "256×256 IoU", "64×64 Neg. / Inc. (%)", "FB W1 / W2 / W3 (%)"]
    tb2_rows = [
        ["FC-NCA (*τ* = 10^{−4})", "0.00", "0.711 ± 0.005 (0.998 / 0.712)", "0.841 ± 0.010", "0.836 ± 0.007", "0.00 / 0.00", "77.1 / 100.0 / 100.0"],
        ["FC-NCA (*τ* = 10^{−4})", "0.25", "0.809 ± 0.052 (0.984 / 0.820)", "**0.844 ± 0.008**", "**0.844 ± 0.004**", "**0.00 / 0.00**", "**77.1 / 100.0 / 100.0**"],
        ["Unc. NCA", "0.00", "0.937 ± 0.019 (0.943 / 0.993)", "0.841 ± 0.009", "0.809 ± 0.027", "5.39 / 28.05", "4.2 / 58.3 / 70.8"],
        ["Unc. NCA", "0.25", "0.919 ± 0.020 (0.919 / 1.000)", "0.838 ± 0.002", "0.796 ± 0.017", "5.63 / 29.64", "4.2 / 47.9 / 62.5"],
        ["2D U-Net (GN)", "0.00", "0.950 ± 0.010 (0.973 / 0.975)", "0.763 ± 0.011", "0.637 ± 0.155", "9.44 / 21.26", "0.0 / 75.0 / 89.6"],
        ["2D U-Net (GN)", "0.25", "**0.955 ± 0.007** (0.964 / 0.990)", "0.776 ± 0.006", "0.723 ± 0.024", "7.03 / 31.90", "4.2 / 70.8 / 89.6"],
    ]
    add(
        make_table(
            tb2_headers,
            tb2_rows,
            [1400, 480, 2060, 1100, 1100, 1300, 1858],
            ["left", "right", "right", "right", "right", "right", "right"],
            font_sz=12,
            section_breaks=(2, 4),
            cell_pad_lr=28,
        )
    )

    # Table B3: Ignition gate tau sweep + retrained
    add(
        p_table_caption(
            "Table B3.",
            "Ignition gate threshold *τ* ablation on FC-NCA (3 seeds: 42–44, mean ± std): test inference sweep "
            "on *p*_{*t*0} = 0 weights plus 3-seed retrained verification at *τ* = 10^{−2} (with *p*_{*t*0} = 0 "
            "and Final *p*_{*t*0} = 0.25). All rows maintain 0.00% negative fuel, 0.00% fuel increase, and "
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

    # Table B5: Post-Hoc Geodesic Reachability Masking Ablation across all 3 benchmarks
    add(
        p_table_caption(
            "Table B5.",
            "Post-hoc geodesic fuel-reachability masking control (*τ* = 10^{−2}, zero retraining) across all "
            "three benchmarks (synthetic 3 seeds, NDWS 3 seeds, WSTS 5 seeds; mean ± std). Synthetic rows "
            "pair step-wise *R*_{1} masking with monotonic fuel clamping (giving 0.00% violations and 100.0% "
            "W1–W3 containment; *τ* = 10^{−4} matches to 4 decimal places). NDWS rows apply *R*_{*K*} masking "
            "(outside-cone mean *p* = 0.00000). WSTS rows apply daily *R*_{6} masking and report all-window "
            "counterfactual firebreak breach (%) at widths 2 / 3.",
        )
    )
    tb5_headers = ["Benchmark", "Wrapped Model (+ Reach. Mask)", "Primary Metric 1", "Primary Metric 2", "Primary Metric 3", "FB Contain / Breach"]
    tb5_rows = [
        ["Synthetic", "Unc. NCA + Reach. Mask", "64 IoU: 0.836 ± 0.002", "256 IoU: 0.834 ± 0.004", "Neg/Inc: 0.00 / 0.00%", "W1–3: 100.0%"],
        ["Synthetic", "2D U-Net (No-Norm) + Reach. Mask", "64 IoU: 0.870 ± 0.015", "256 IoU: 0.867 ± 0.018", "Neg/Inc: 0.00 / 0.00%", "W1–3: 100.0%"],
        ["Synthetic", "2D U-Net (GN) + Reach. Mask", "64 IoU: 0.757 ± 0.024", "256 IoU: 0.688 ± 0.120", "Neg/Inc: 0.00 / 0.00%", "W1–3: 100.0%"],
        ["NDWS", "Unc. NCA (*K* = 8) + Reach. Mask", "PR-AUC: 0.230 ± 0.004", "Macro: 0.254 ± 0.001", "F1: 0.336 ± 0.001", "Haze: 0.00000"],
        ["NDWS", "Unc. NCA (*K* = 32) + Reach. Mask", "PR-AUC: 0.238 ± 0.002", "Macro: 0.260 ± 0.004", "F1: 0.340 ± 0.003", "Haze: 0.00000"],
        ["NDWS", "2D U-Net (GN) + Reach. Mask (*K* = 8)", "PR-AUC: 0.257 ± 0.005", "Macro: 0.274 ± 0.004", "F1: 0.356 ± 0.004", "Haze: 0.00000"],
        ["NDWS", "2D U-Net (GN) + Reach. Mask (*K* = 32)", "PR-AUC: 0.270 ± 0.008", "Macro: 0.291 ± 0.003", "F1: 0.354 ± 0.007", "Haze: 0.00000"],
        ["WSTS 64", "Unc. NCA + Reach. Mask", "PR-AUC: 0.168 ± 0.008", "F1: 0.259 ± 0.006", "Re-burn: 38.1 ± 5.1%", "–"],
        ["WSTS 128", "Unc. NCA + Reach. Mask", "PR-AUC: 0.152 ± 0.009", "F1: 0.253 ± 0.004", "Re-burn: 38.8 ± 4.7%", "Breach: 1.1 / 0.9%"],
        ["WSTS 64", "2D U-Net (No-Norm) + Reach. Mask", "PR-AUC: 0.204 ± 0.010", "F1: 0.287 ± 0.008", "Re-burn: 32.4 ± 2.8%", "–"],
        ["WSTS 128", "2D U-Net (No-Norm) + Reach. Mask", "PR-AUC: 0.179 ± 0.008", "F1: 0.271 ± 0.007", "Re-burn: 30.7 ± 3.7%", "Breach: 0.2 / 0.0%"],
        ["WSTS 64", "2D U-Net (GN) + Reach. Mask", "PR-AUC: 0.159 ± 0.011", "F1: 0.239 ± 0.015", "Re-burn: 23.3 ± 3.4%", "–"],
        ["WSTS 128", "2D U-Net (GN) + Reach. Mask", "PR-AUC: 0.110 ± 0.017", "F1: 0.157 ± 0.037", "Re-burn: 36.8 ± 5.2%", "Breach: 0.4 / 0.4%"],
    ]
    add(
        make_table(
            tb5_headers,
            tb5_rows,
            [920, 2360, 1520, 1520, 1520, 1458],
            ["left", "left", "right", "right", "right", "right"],
            font_sz=11,
            section_breaks=(3, 7),
            cell_pad_lr=26,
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
    # Check Abstract word count (~190-215 words)
    abs_words = len(re.sub(r"[*{}^_]", "", texts[0]).split())
    assert 185 <= abs_words <= 218, f"Abstract word count out of range [185, 218]: {abs_words}"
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
    """Confirm every reported relative percentage matches displayed rounded table values."""
    checks = [
        ("Synthetic No-Norm U-Net drop -3.0%", round((0.846 - 0.872) / 0.872 * 100, 1), -3.0),
        ("Synthetic GN U-Net drop -16.5%", round((0.637 - 0.763) / 0.763 * 100, 1), -16.5),
        ("Synthetic LN U-Net drop -13.5%", round((0.566 - 0.654) / 0.654 * 100, 1), -13.5),
        ("Synthetic Tiled latency ratio 12.1x", round(254.7 / 21.1, 1), 12.1),
        ("NDWS local Final PR-AUC 93.7%", round(0.340 / 0.363 * 100, 1), 93.7),
        ("WSTS 64->128 GN U-Net F1 -19.8%", round((0.207 - 0.258) / 0.258 * 100, 1), -19.8),
        ("WSTS 128 Final vs GN PR-AUC +20.4%", round((0.177 - 0.147) / 0.147 * 100, 1), 20.4),
        ("WSTS 128 Final vs GN F1 +30.9%", round((0.271 - 0.207) / 0.207 * 100, 1), 30.9),
        ("WSTS 128 Final vs Tiled PR-AUC +36.2%", round((0.177 - 0.130) / 0.130 * 100, 1), 36.2),
        ("WSTS 128 Final vs Nat128 GN PR-AUC +22.1%", round((0.177 - 0.145) / 0.145 * 100, 1), 22.1),
        ("WSTS 128 Final vs Nat128 GN F1 +12.0%", round((0.271 - 0.242) / 0.242 * 100, 1), 12.0),
        ("WSTS 128 Final vs Nat128 NN PR-AUC +17.2%", round((0.177 - 0.151) / 0.151 * 100, 1), 17.2),
        ("WSTS 128 Final vs Nat128 NN F1 +7.5%", round((0.271 - 0.252) / 0.252 * 100, 1), 7.5),
        ("Exact unrounded Holm M=12 min adj p 0.0670", round(0.0055810915679556945 * 12, 4), 0.0670),
        ("Exact unrounded Holm M=36 LN PR-AUC p 0.0058", round(0.0001615285873413086 * 36, 4), 0.0058),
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
    print("Verified full document XML: zero em-dashes, zero placeholders, zero overloaded 𝒮, zero banned words, zero raw underscores.", flush=True)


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
