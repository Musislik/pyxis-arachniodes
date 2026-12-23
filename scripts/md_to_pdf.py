#!/usr/bin/env python3
"""Convert a Markdown technical report into ODT and PDF using a LibreOffice (.ott) template."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime
import mimetypes
from pathlib import Path
import re
import subprocess
import tempfile
import zipfile

from lxml import etree
from PIL import Image

NS = {
    "office": "urn:oasis:names:tc:opendocument:xmlns:office:1.0",
    "style": "urn:oasis:names:tc:opendocument:xmlns:style:1.0",
    "text": "urn:oasis:names:tc:opendocument:xmlns:text:1.0",
    "table": "urn:oasis:names:tc:opendocument:xmlns:table:1.0",
    "draw": "urn:oasis:names:tc:opendocument:xmlns:drawing:1.0",
    "fo": "urn:oasis:names:tc:opendocument:xmlns:xsl-fo-compatible:1.0",
    "xlink": "http://www.w3.org/1999/xlink",
    "dc": "http://purl.org/dc/elements/1.1/",
    "meta": "urn:oasis:names:tc:opendocument:xmlns:meta:1.0",
    "svg": "urn:oasis:names:tc:opendocument:xmlns:svg-compatible:1.0",
    "manifest": "urn:oasis:names:tc:opendocument:xmlns:manifest:1.0",
    "loext": "urn:org:documentfoundation:names:experimental:office:xmlns:loext:1.0",
}

ODT_MIMETYPE = "application/vnd.oasis.opendocument.text"
MATH_SYMBOL_CHARS = frozenset("→←↔∈∉⊤⊥∑∏∫√≤≥≠≈−")

# Order matters: longest delimiters first (*** before ** before *).
INLINE_RE = re.compile(
    r"(\*\*\*(?:(?!\*\*\*).)+\*\*\*"
    r"|\*\*(?:(?!\*\*).)+\*\*"
    r"|\*(?!\s)(?:[^*]|\*(?!\*))*?(?<!\s)\*"
    r"|`[^`]+`"
    r"|\$(?!\s)[^$]+(?<!\s)\$"
    r"|\[[^\]]+\]\([^)]+\)"
    r"|https?://[^\s<>)\]]+"
    r"|<sub>[^<]+</sub>"
    r"|<sup>[^<]+</sup>)"
)

EXPLICIT_CAPTION_RE = re.compile(r"^\*((?:Obrázek|Obr\.|Tabulka|Tab\.)\s+\d+.+)\*$")
TABLE_CAPTION_RE = re.compile(r"^\*((?:Tabulka|Tab\.)\s+\d+.+)\*$")
FIG_CAPTION_RE = re.compile(r"^\*((?:Obrázek|Obr\.)\s+\d+.+)\*$")


def q(prefix: str, local: str) -> str:
    return f"{{{NS[prefix]}}}{local}"


def sub(
    parent: etree._Element,
    tag_prefix: str,
    tag_local: str,
    attrs: dict[str, str] | None = None,
    text: str | None = None,
) -> etree._Element:
    node = etree.SubElement(parent, q(tag_prefix, tag_local))
    if attrs:
        for k, v in attrs.items():
            p, l = k.split(":", 1)
            node.set(q(p, l), v)
    if text is not None:
        node.text = text
    return node


def append_text_chunk(parent: etree._Element, chunk: str) -> None:
    """Append plain text to parent or last child tail."""
    if not chunk:
        return
    if len(parent) == 0:
        parent.text = (parent.text or "") + chunk
    else:
        last = parent[-1]
        last.tail = (last.tail or "") + chunk


def apply_czech_nbsp(text: str) -> str:
    """Insert Czech typographic non-breaking spaces in prose text (ČSN 01 6910)."""
    # Thousands separators inside numbers: "1 377" -> "1\u00A0377"
    text = re.sub(r"(?<=\d) (?=\d{3}(?!\d))", "\u00A0", text)
    # Number + unit / percent / multiplication sign spacing
    text = re.sub(r"(?<=\d) (%|px|cm|mm|ms|s|FPS|M|GFLOPs|GB|dB|Hz|kHz|MHz)(?![A-Za-zÀ-ž])", "\u00A0\\1", text)
    # Labels + number: "Obrázek 1", "Tabulka 2", "sekce 4.3", "Fáze 1"
    text = re.sub(
        r"\b(Obrázek|Obr\.|Tabulka|Tab\.|sekce|Sekce|Fáze|kapitola|fold|želva|želvy|Video)\s+(?=\d|[A-Z]\b)",
        "\\1\u00A0",
        text,
    )
    # Common Czech two-word ties (např., tj., atd., viz)
    text = re.sub(r"\b(viz|např\.|tj\.|tzn\.|tzv\.|č\.|str\.)\s+", "\\1\u00A0", text)
    # Single-letter Czech prepositions and conjunctions (apply twice for chains like "a v ")
    for _ in range(2):
        text = re.sub(
            r"(^|[\s(\[„–—])([aikosuvzAIKOSUVZ])\s+(?=\S)",
            "\\1\\2\u00A0",
            text,
        )
    # Keep arrows / plus-minus glued sensibly to numbers in short expressions like "6 153 → 977"
    text = re.sub(r" ([→±×]) ", "\u00A0\\1\u00A0", text)
    return text


def append_text_with_math_fallback(
    parent: etree._Element,
    text: str,
    nbsp: bool = False,
    in_code: bool = False,
) -> None:
    """Append text, wrapping characters missing in Noto Sans inside Math_20_Symbol."""
    if not text:
        return
    if nbsp and not in_code:
        text = apply_czech_nbsp(text)
    if in_code:
        append_text_chunk(parent, text)
        return

    buf: list[str] = []
    for ch in text:
        if ch in MATH_SYMBOL_CHARS:
            if buf:
                append_text_chunk(parent, "".join(buf))
                buf.clear()
            sub(parent, "text", "span", {"text:style-name": "Math_20_Symbol"}, ch)
        else:
            buf.append(ch)
    if buf:
        append_text_chunk(parent, "".join(buf))


def render_inline_math(parent: etree._Element, expr: str) -> None:
    """Render simple inline LaTeX math expression into styled ODF spans."""
    s = expr.strip()
    # Replace common LaTeX commands with Unicode equivalents
    replacements = [
        (r"\top", "⊤"),
        (r"\in", "∈"),
        (r"\notin", "∉"),
        (r"\le", "≤"),
        (r"\leq", "≤"),
        (r"\ge", "≥"),
        (r"\geq", "≥"),
        (r"\neq", "≠"),
        (r"\approx", "≈"),
        (r"\times", "×"),
        (r"\cdot", "·"),
        (r"\pm", "±"),
        (r"\to", "→"),
        (r"\rightarrow", "→"),
        (r"\Delta", "Δ"),
        (r"\alpha", "α"),
        (r"\beta", "β"),
        (r"\gamma", "γ"),
        (r"\lambda", "λ"),
        (r"\sigma", "σ"),
        (r"\mu", "μ"),
        (r"\max", "max"),
        (r"\min", "min"),
    ]
    token_re = re.compile(
        r"(\\mathbf\{[^}]+\}|\\mathrm\{[^}]+\}|\\text\{[^}]+\}|\\[A-Za-z]+"
        r"|_\{[^}]+\}|_[A-Za-z0-9]|\^\{[^}]+\}|\^\\[A-Za-z]+|\^[A-Za-z0-9]"
        r"|[A-Za-z]+|[0-9]+(?:\.[0-9]+)?|-|\s+|.)"
    )
    rep_map = dict(replacements)
    for m in token_re.finditer(s):
        tok = m.group(0)
        if tok.startswith(r"\mathbf{") and tok.endswith("}"):
            inner = tok[8:-1]
            sub(parent, "text", "span", {"text:style-name": "Strong_20_Emphasis"}, inner)
        elif tok.startswith(r"\mathrm{") and tok.endswith("}"):
            append_text_chunk(parent, tok[8:-1])
        elif tok.startswith(r"\text{") and tok.endswith("}"):
            append_text_chunk(parent, tok[6:-1])
        elif tok in rep_map:
            append_text_with_math_fallback(parent, rep_map[tok], nbsp=False)
        elif tok.startswith("_"):
            inner = tok[2:-1] if tok.startswith("_{") else tok[1:]
            inner = rep_map.get(inner, inner)
            sp = sub(parent, "text", "span", {"text:style-name": "Subscript"})
            append_text_with_math_fallback(sp, inner, nbsp=False)
        elif tok.startswith("^"):
            inner = tok[2:-1] if tok.startswith("^{") else tok[1:]
            inner = rep_map.get(inner, inner)
            sp = sub(parent, "text", "span", {"text:style-name": "Superscript"})
            append_text_with_math_fallback(sp, inner, nbsp=False)
        elif tok == "-":
            append_text_with_math_fallback(parent, "−", nbsp=False)
        elif tok.isspace():
            append_text_chunk(parent, "\u00A0")
        elif tok.isalpha() and len(tok) == 1:
            sub(parent, "text", "span", {"text:style-name": "Emphasis"}, tok)
        else:
            append_text_with_math_fallback(parent, tok, nbsp=False)


def render_inline(
    parent: etree._Element,
    text: str,
    in_table: bool = False,
    bold: bool = False,
    italic: bool = False,
    nbsp: bool = True,
    in_italic_caption: bool = False,
) -> None:
    """Parse inline Markdown, links, bare URLs, math, and <sub>/<sup> into ODF nodes."""
    pos = 0
    for m in INLINE_RE.finditer(text):
        if m.start() > pos:
            append_text_with_math_fallback(parent, text[pos:m.start()], nbsp=nbsp)
        tok = m.group(0)
        if tok.startswith("***") and tok.endswith("***") and len(tok) > 6:
            sp_b = sub(parent, "text", "span", {"text:style-name": "Strong_20_Emphasis"})
            sp_i = sub(sp_b, "text", "span", {"text:style-name": "Emphasis"})
            render_inline(sp_i, tok[3:-3], in_table=in_table, bold=True, italic=True, nbsp=nbsp, in_italic_caption=in_italic_caption)
        elif tok.startswith("**") and tok.endswith("**") and len(tok) > 4:
            sp = sub(parent, "text", "span", {"text:style-name": "Strong_20_Emphasis"})
            render_inline(sp, tok[2:-2], in_table=in_table, bold=True, italic=italic, nbsp=nbsp, in_italic_caption=in_italic_caption)
        elif tok.startswith("*") and tok.endswith("*") and len(tok) > 2:
            if in_italic_caption:
                sp = sub(parent, "text", "span", {"text:style-name": "Caption_20_Roman"})
                render_inline(sp, tok[1:-1], in_table=in_table, bold=bold, italic=False, nbsp=nbsp, in_italic_caption=False)
            else:
                sp = sub(parent, "text", "span", {"text:style-name": "Emphasis"})
                render_inline(sp, tok[1:-1], in_table=in_table, bold=bold, italic=True, nbsp=nbsp, in_italic_caption=in_italic_caption)
        elif tok.startswith("`") and tok.endswith("`"):
            if in_table:
                code_style = "Table_20_Source_20_Body_Bold" if bold else "Table_20_Source_20_Text"
            else:
                code_style = "Source_20_Bold" if bold else "Source_20_Text_20_Compact"
            code_txt = tok[1:-1]
            code_txt = re.sub(r"(?<=\d) (?=\d{3}(?!\d)|%|±|×|→)|(?<=[±×→]) (?=\d)", "\u00A0", code_txt)
            sub(parent, "text", "span", {"text:style-name": code_style}, code_txt)
        elif tok.startswith("$") and tok.endswith("$") and len(tok) > 2:
            render_inline_math(parent, tok[1:-1])
        elif tok.startswith("["):
            lm = re.match(r"^\[([^\]]+)\]\(([^)]+)\)$", tok)
            if lm:
                label, url = lm.group(1), lm.group(2)
                link = sub(parent, "text", "a", {
                    "xlink:type": "simple",
                    "xlink:href": url,
                    "text:style-name": "Internet_20_link",
                    "text:visited-style-name": "Internet_20_link",
                })
                render_inline(link, label, in_table=in_table, bold=bold, italic=italic, nbsp=False, in_italic_caption=in_italic_caption)
            else:
                append_text_with_math_fallback(parent, tok, nbsp=nbsp)
        elif tok.startswith(("http://", "https://")):
            trimmed = tok.rstrip(".,;:")
            trailing = tok[len(trimmed):]
            link = sub(parent, "text", "a", {
                "xlink:type": "simple",
                "xlink:href": trimmed,
                "text:style-name": "Internet_20_link",
                "text:visited-style-name": "Internet_20_link",
            })
            append_text_chunk(link, trimmed)
            if trailing:
                append_text_chunk(parent, trailing)
        elif tok.startswith("<sub>") and tok.endswith("</sub>"):
            span = sub(parent, "text", "span", {"text:style-name": "Subscript"})
            render_inline(span, tok[5:-6], in_table=in_table, bold=bold, italic=italic, nbsp=False, in_italic_caption=in_italic_caption)
        elif tok.startswith("<sup>") and tok.endswith("</sup>"):
            span = sub(parent, "text", "span", {"text:style-name": "Superscript"})
            render_inline(span, tok[5:-6], in_table=in_table, bold=bold, italic=italic, nbsp=False, in_italic_caption=in_italic_caption)
        pos = m.end()
    if pos < len(text):
        append_text_with_math_fallback(parent, text[pos:], nbsp=nbsp)


@dataclass
class EmbeddedImage:
    zip_path: str
    src_path: Path
    media_type: str
    width_cm: float
    height_cm: float


def compute_image_size_cm(
    img_path: Path,
    printable_width_cm: float = 16.6,
    max_width_cm: float = 16.0,
    max_height_cm: float = 8.8,
    square_max_height_cm: float = 7.2,
    strip_width_cm: float = 15.0,
) -> tuple[float, float]:
    """Compute aspect-ratio-preserving image size adapted to wide strips, diagrams, and photos."""
    with Image.open(img_path) as im:
        w_px, h_px = im.size
    aspect = w_px / max(h_px, 1)
    if aspect >= 5.0:
        # Ultra-wide multi-panel strips (e.g., Grad-CAM rows 2040x224 -> all 6 fit cleanly on 1 page)
        width_cm = min(strip_width_cm, printable_width_cm)
        height_cm = width_cm / aspect
    elif aspect >= 1.6:
        # Wide multi-panel figures (e.g., sanitation comparison)
        width_cm = min(max_width_cm, printable_width_cm)
        height_cm = width_cm / aspect
        if height_cm > max_height_cm:
            height_cm = max_height_cm
            width_cm = height_cm * aspect
    elif aspect >= 1.15:
        # Moderate landscape grid (e.g., augmentation examples 1150x917)
        height_cm = min(10.2, max_height_cm + 1.4)
        width_cm = height_cm * aspect
        if width_cm > 13.0:
            width_cm = 13.0
            height_cm = width_cm / aspect
    else:
        # Square or portrait photo (e.g., asymmetry example 1836x1905)
        height_cm = square_max_height_cm
        width_cm = height_cm * aspect
        if width_cm > 9.8:
            width_cm = 9.8
            height_cm = width_cm / aspect
    return round(width_cm, 2), round(height_cm, 2)


def add_custom_auto_styles(auto_styles: etree._Element) -> None:
    """Add helper automatic styles complementing technicka_zprava_2.ott."""
    # Inline image frame
    fr_st = sub(auto_styles, "style", "style", {
        "style:name": "MDImageFrame",
        "style:family": "graphic",
    })
    sub(fr_st, "style", "graphic-properties", {
        "style:vertical-pos": "top",
        "style:vertical-rel": "baseline",
        "style:mirror": "none",
        "fo:clip": "rect(0cm, 0cm, 0cm, 0cm)",
        "draw:luminance": "0%",
        "draw:contrast": "0%",
        "draw:red": "0%",
        "draw:green": "0%",
        "draw:blue": "0%",
        "draw:gamma": "100%",
        "draw:color-inversion": "false",
        "draw:image-opacity": "100%",
        "draw:color-mode": "standard",
        "fo:border": "none",
        "fo:padding": "0cm",
    })

    # Math symbol fallback font (covers ⊤, ∈, → missing in Noto Sans)
    ms_st = sub(auto_styles, "style", "style", {
        "style:name": "Math_20_Symbol",
        "style:family": "text",
    })
    sub(ms_st, "style", "text-properties", {
        "style:font-name": "Noto Sans Math",
        "style:font-name-asian": "Noto Sans Math",
        "style:font-name-complex": "Noto Sans Math",
    })

    # Regular and bold inline monospace matched cleanly to 9.8pt body text
    sr_st = sub(auto_styles, "style", "style", {
        "style:name": "Source_20_Text_20_Compact",
        "style:family": "text",
        "style:parent-style-name": "Source_20_Text",
    })
    sub(sr_st, "style", "text-properties", {
        "style:font-name": "Noto Sans Mono",
        "fo:font-size": "8.7pt",
        "fo:background-color": "#F1F5F9",
        "fo:color": "#102A43",
    })

    sb_st = sub(auto_styles, "style", "style", {
        "style:name": "Source_20_Bold",
        "style:family": "text",
        "style:parent-style-name": "Source_20_Text",
    })
    sub(sb_st, "style", "text-properties", {
        "style:font-name": "Noto Sans Mono",
        "fo:font-size": "8.7pt",
        "fo:font-weight": "bold",
        "fo:background-color": "#F1F5F9",
        "fo:color": "#102A43",
    })

    tsb_st = sub(auto_styles, "style", "style", {
        "style:name": "Table_20_Source_20_Header_Bold",
        "style:family": "text",
        "style:parent-style-name": "Table_20_Source_20_Text",
    })
    sub(tsb_st, "style", "text-properties", {
        "style:font-name": "Noto Sans Mono",
        "fo:font-size": "7.9pt",
        "fo:font-weight": "bold",
        "fo:color": "#004C8C",
    })

    tsbb_st = sub(auto_styles, "style", "style", {
        "style:name": "Table_20_Source_20_Body_Bold",
        "style:family": "text",
        "style:parent-style-name": "Table_20_Source_20_Text",
    })
    sub(tsbb_st, "style", "text-properties", {
        "style:font-name": "Noto Sans Mono",
        "fo:font-size": "7.9pt",
        "fo:font-weight": "bold",
        "fo:color": "#102A43",
    })

    tsbbn_st = sub(auto_styles, "style", "style", {
        "style:name": "Table_20_Source_20_Narrow_Bold",
        "style:family": "text",
        "style:parent-style-name": "Table_20_Source_20_Text",
    })
    sub(tsbbn_st, "style", "text-properties", {
        "style:font-name": "Noto Sans Mono",
        "fo:font-size": "9.0pt",
        "fo:font-weight": "bold",
        "fo:color": "#102A43",
    })

    # Regular table monospace adjusted cleanly to match compact table font
    tsr_st = sub(auto_styles, "style", "style", {
        "style:name": "Table_20_Source_20_Compact",
        "style:family": "text",
        "style:parent-style-name": "Table_20_Source_20_Text",
    })
    sub(tsr_st, "style", "text-properties", {
        "style:font-name": "Noto Sans Mono",
        "fo:font-size": "7.9pt",
        "fo:color": "#102A43",
    })

    # Compact balanced typography for clean report pagination (10pt Noto Sans matches 11pt serif optically)
    body_st = sub(auto_styles, "style", "style", {
        "style:name": "Body_20_Compact",
        "style:family": "paragraph",
        "style:parent-style-name": "Text_20_body",
    })
    sub(body_st, "style", "paragraph-properties", {
        "fo:text-align": "justify",
        "fo:line-height": "115%",
        "fo:margin-top": "0cm",
        "fo:margin-bottom": "0.13cm",
        "fo:orphans": "2",
        "fo:widows": "2",
        "style:contextual-spacing": "false",
    })
    sub(body_st, "style", "text-properties", {
        "fo:font-size": "9.8pt",
        "fo:color": "#1F2933",
    })

    # Compact body variant that keeps lead-in paragraphs attached to following list/figure
    body_kwn_st = sub(auto_styles, "style", "style", {
        "style:name": "Body_20_Compact_KWN",
        "style:family": "paragraph",
        "style:parent-style-name": "Body_20_Compact",
    })
    sub(body_kwn_st, "style", "paragraph-properties", {
        "fo:keep-with-next": "always",
    })

    list_st = sub(auto_styles, "style", "style", {
        "style:name": "List_20_Compact",
        "style:family": "paragraph",
        "style:parent-style-name": "List_20_1",
    })
    sub(list_st, "style", "paragraph-properties", {
        "fo:text-align": "justify",
        "fo:line-height": "113%",
        "fo:margin-top": "0cm",
        "fo:margin-bottom": "0.07cm",
        "style:contextual-spacing": "false",
    })
    sub(list_st, "style", "text-properties", {
        "fo:font-size": "9.8pt",
        "fo:color": "#1F2933",
    })

    num_st = sub(auto_styles, "style", "style", {
        "style:name": "Numbering_20_Compact",
        "style:family": "paragraph",
        "style:parent-style-name": "Numbering_20_1",
    })
    sub(num_st, "style", "paragraph-properties", {
        "fo:text-align": "justify",
        "fo:line-height": "113%",
        "fo:margin-top": "0cm",
        "fo:margin-bottom": "0.07cm",
        "style:contextual-spacing": "false",
    })
    sub(num_st, "style", "text-properties", {
        "fo:font-size": "9.8pt",
        "fo:color": "#1F2933",
    })

    # Upright text inside italic captions (standard nested emphasis convention)
    cr_st = sub(auto_styles, "style", "style", {
        "style:name": "Caption_20_Roman",
        "style:family": "text",
    })
    sub(cr_st, "style", "text-properties", {
        "fo:font-style": "normal",
    })

    # Metadata block right under document title
    meta_st = sub(auto_styles, "style", "style", {
        "style:name": "Doc_20_Meta",
        "style:family": "paragraph",
        "style:parent-style-name": "Standard",
    })
    sub(meta_st, "style", "paragraph-properties", {
        "fo:text-align": "left",
        "fo:line-height": "122%",
        "fo:margin-top": "0cm",
        "fo:margin-bottom": "0.22cm",
        "fo:padding-bottom": "0.11cm",
        "fo:border-bottom": "0.5pt solid #CBD5E1",
        "style:contextual-spacing": "false",
    })
    sub(meta_st, "style", "text-properties", {
        "fo:font-size": "9.5pt",
        "fo:color": "#334E68",
    })

    # Table caption (above table, kept attached to table)
    tcap_st = sub(auto_styles, "style", "style", {
        "style:name": "Table_20_Caption",
        "style:family": "paragraph",
        "style:parent-style-name": "Caption",
    })
    sub(tcap_st, "style", "paragraph-properties", {
        "fo:text-align": "center",
        "fo:margin-top": "0.16cm",
        "fo:margin-bottom": "0.06cm",
        "fo:keep-with-next": "always",
        "style:contextual-spacing": "false",
    })

    # Figure caption (tight under figure, 8.0pt keeps all Grad-CAM captions on a crisp single line)
    fcap_st = sub(auto_styles, "style", "style", {
        "style:name": "Figure_20_Caption",
        "style:family": "paragraph",
        "style:parent-style-name": "Caption",
    })
    sub(fcap_st, "style", "paragraph-properties", {
        "fo:text-align": "center",
        "fo:margin-top": "0.02cm",
        "fo:margin-bottom": "0.13cm",
        "fo:line-height": "112%",
        "style:contextual-spacing": "false",
    })
    sub(fcap_st, "style", "text-properties", {
        "fo:font-size": "7.8pt",
        "fo:font-style": "italic",
        "fo:color": "#486581",
    })

    # Bibliography entry (left aligned, hanging indent so [1] hangs cleanly)
    bib_st = sub(auto_styles, "style", "style", {
        "style:name": "Bibliography_20_Item",
        "style:family": "paragraph",
        "style:parent-style-name": "Standard",
    })
    sub(bib_st, "style", "paragraph-properties", {
        "fo:text-align": "left",
        "fo:line-height": "118%",
        "fo:margin-left": "0.75cm",
        "fo:text-indent": "-0.75cm",
        "fo:margin-top": "0cm",
        "fo:margin-bottom": "0.14cm",
        "style:contextual-spacing": "false",
    })
    sub(bib_st, "style", "text-properties", {
        "fo:font-size": "9.2pt",
        "fo:color": "#1F2933",
    })


def estimate_cell_token_widths_cm(
    cell_md: str,
    font_pt: float,
    mono_pt: float,
    is_header: bool = False,
) -> tuple[float, float]:
    """Return (max_unbreakable_width_cm, single_line_width_cm) for a Markdown table cell."""
    prop_ch = (0.53 if is_header else 0.49) * font_pt * 2.54 / 72.0
    mono_ch = (0.64 if is_header else 0.62) * mono_pt * 2.54 / 72.0

    # Measure single-line width using code vs proportional spans
    s = cell_md.strip()
    total_w = 0.0
    pos = 0
    for m in re.finditer(r"`([^`]+)`", s):
        if m.start() > pos:
            plain = re.sub(r"[*_]", "", s[pos:m.start()])
            total_w += len(plain) * prop_ch
        total_w += len(m.group(1)) * mono_ch
        pos = m.end()
    if pos < len(s):
        plain = re.sub(r"[*_]", "", s[pos:])
        total_w += len(plain) * prop_ch

    # Measure longest unbreakable whitespace-separated token (preserving mono width)
    max_tok_w = 0.0
    # Split on spaces outside "1 377" thousands and "89,1 %" units? Treat each split chunk,
    # keeping exact code tokens like MobileNetV2, mAP@0.5:0.95, 0,034 intact.
    for tok in re.split(r"\s+", s):
        if not tok:
            continue
        tw = 0.0
        tpos = 0
        for m in re.finditer(r"`([^`]+)`", tok):
            if m.start() > tpos:
                tw += len(re.sub(r"[*_]", "", tok[tpos:m.start()])) * prop_ch
            tw += len(m.group(1)) * mono_ch
            tpos = m.end()
        if tpos < len(tok):
            tw += len(re.sub(r"[*_]", "", tok[tpos:])) * prop_ch
        max_tok_w = max(max_tok_w, tw)

    return max_tok_w, total_w


def estimate_table_col_widths(
    headers: list[str],
    rows: list[list[str]],
    printable_width_cm: float = 16.6,
    font_pt: float = 8.4,
    mono_pt: float = 7.9,
) -> list[float]:
    """Compute balanced, content-aware column widths that never break tokens mid-word."""
    ncols = len(headers)
    pad_cm = 0.28 if ncols >= 6 else 0.44

    min_widths: list[float] = []
    pref_widths: list[float] = []
    for ci in range(ncols):
        h_min, h_full = estimate_cell_token_widths_cm(headers[ci], font_pt, mono_pt, is_header=True)
        # Allow multi-word headers to wrap onto 2 lines
        h_pref = max(h_min, h_full * 0.62)
        c_min = h_min
        c_pref = h_pref
        for r in rows:
            if ci >= len(r):
                continue
            cell = r[ci].strip()
            # "val ± std" wraps nicely on two lines at "±"
            if "±" in cell:
                parts = [p.strip() for p in cell.split("±", 1)]
                p1_min, p1_full = estimate_cell_token_widths_cm(parts[0], font_pt, mono_pt)
                p2_min, p2_full = estimate_cell_token_widths_cm("±\u00A0" + parts[1], font_pt, mono_pt)
                c_min = max(c_min, p1_min, p2_min, p1_full, p2_full)
                c_pref = max(c_pref, p1_full, p2_full)
            else:
                rm, rf = estimate_cell_token_widths_cm(cell, font_pt, mono_pt, is_header=cell.startswith("**") and cell.endswith("**"))
                # Keep "count / total (pct)" line 1 ("count / total") unbreakable
                count_pct = re.match(r"^(?:\*\*)?`([^`]+?/\s*[^`]+?)`\s*\((.+)\)(?:\*\*)?$", cell)
                if count_pct:
                    bold_c = cell.startswith("**") and cell.endswith("**")
                    _, bp_full = estimate_cell_token_widths_cm(f"`{count_pct.group(1)}`", font_pt, mono_pt, is_header=bold_c)
                    _, pct_full = estimate_cell_token_widths_cm(f"({count_pct.group(2)})", font_pt, mono_pt, is_header=bold_c)
                    c_min = max(c_min, bp_full, pct_full)
                    c_pref = max(c_pref, bp_full, pct_full)
                else:
                    c_min = max(c_min, rm)
                    c_pref = max(c_pref, min(rf, 3.2 if ncols >= 6 else 7.5))
        min_widths.append(round(c_min + pad_cm, 2))
        pref_widths.append(round(max(c_pref, c_min) + pad_cm, 2))

    # Start with minimum widths and distribute remaining space proportionally to (pref - min) + small slack
    min_sum = sum(min_widths)
    if min_sum >= printable_width_cm:
        scale = printable_width_cm / min_sum
        widths = [round(w * scale, 2) for w in min_widths]
    else:
        target_total = printable_width_cm if ncols >= 6 else min(max(sum(pref_widths) + 0.6, 10.4), printable_width_cm)
        rem = target_total - min_sum
        extra_weights = [max(pw - mw, 0.0) + 0.25 for mw, pw in zip(min_widths, pref_widths)]
        wsum = sum(extra_weights)
        widths = [round(mw + rem * (ew / wsum), 2) for mw, ew in zip(min_widths, extra_weights)]

    # Normalize exact sum for full-width tables
    if ncols >= 6:
        diff = round(printable_width_cm - sum(widths), 2)
        if diff != 0:
            widest_i = max(range(ncols), key=lambda k: widths[k])
            widths[widest_i] = round(widths[widest_i] + diff, 2)
    return widths


def add_table(
    body_text: etree._Element,
    auto_styles: etree._Element,
    table_idx: int,
    headers: list[str],
    alignments: list[str],
    rows: list[list[str]],
    printable_width_cm: float = 16.6,
) -> None:
    ncols = len(headers)
    t_name = f"MDTable{table_idx}"
    is_wide = ncols >= 6
    font_pt = 8.4 if is_wide else 9.3
    mono_pt = 7.9 if is_wide else 9.0
    col_widths = estimate_table_col_widths(headers, rows, printable_width_cm, font_pt=font_pt, mono_pt=mono_pt)
    total_w = round(sum(col_widths), 2)

    t_st = sub(auto_styles, "style", "style", {
        "style:name": t_name,
        "style:family": "table",
    })
    sub(t_st, "style", "table-properties", {
        "style:width": f"{total_w:.2f}cm",
        "table:align": "center",
        "fo:margin-top": "0.04cm",
        "fo:margin-bottom": "0.18cm",
        "table:border-model": "collapsing",
    })

    for ci, cw in enumerate(col_widths):
        c_name = f"{t_name}.Col{ci}"
        c_st = sub(auto_styles, "style", "style", {
            "style:name": c_name,
            "style:family": "table-column",
        })
        sub(c_st, "style", "table-column-properties", {
            "style:column-width": f"{cw:.2f}cm",
        })

    # Keep rows together so compact tables stay cleanly intact
    row_keep_name = f"{t_name}.RowKeep"
    rk_st = sub(auto_styles, "style", "style", {
        "style:name": row_keep_name,
        "style:family": "table-row",
    })
    sub(rk_st, "style", "table-row-properties", {
        "fo:keep-together": "always",
    })

    pad = "0.05cm 0.09cm" if is_wide else "0.09cm 0.18cm"
    h_cell_name = f"{t_name}.HCell"
    hc_st = sub(auto_styles, "style", "style", {
        "style:name": h_cell_name,
        "style:family": "table-cell",
    })
    sub(hc_st, "style", "table-cell-properties", {
        "fo:background-color": "#F4F7FA",
        "fo:padding": pad,
        "style:vertical-align": "middle",
        "fo:border-top": "1.5pt solid #004C8C",
        "fo:border-bottom": "1.2pt solid #004C8C",
        "fo:border-left": "none",
        "fo:border-right": "none",
    })

    b_cell_name = f"{t_name}.BodyCell"
    bc_st = sub(auto_styles, "style", "style", {
        "style:name": b_cell_name,
        "style:family": "table-cell",
    })
    sub(bc_st, "style", "table-cell-properties", {
        "fo:background-color": "#FFFFFF",
        "fo:padding": pad,
        "style:vertical-align": "middle",
        "fo:border-top": "none",
        "fo:border-bottom": "0.5pt solid #D9E2EC",
        "fo:border-left": "none",
        "fo:border-right": "none",
    })

    total_cell_name = f"{t_name}.TotalCell"
    tc_st = sub(auto_styles, "style", "style", {
        "style:name": total_cell_name,
        "style:family": "table-cell",
    })
    sub(tc_st, "style", "table-cell-properties", {
        "fo:background-color": "#F8FAFC",
        "fo:padding": pad,
        "style:vertical-align": "middle",
        "fo:border-top": "0.75pt solid #9FB3C8",
        "fo:border-bottom": "1.5pt solid #004C8C",
        "fo:border-left": "none",
        "fo:border-right": "none",
    })

    last_cell_name = f"{t_name}.LastCell"
    lc_st = sub(auto_styles, "style", "style", {
        "style:name": last_cell_name,
        "style:family": "table-cell",
    })
    sub(lc_st, "style", "table-cell-properties", {
        "fo:background-color": "#FFFFFF",
        "fo:padding": pad,
        "style:vertical-align": "middle",
        "fo:border-top": "none",
        "fo:border-bottom": "1.5pt solid #004C8C",
        "fo:border-left": "none",
        "fo:border-right": "none",
    })

    # Compute automatic style for table cell paragraphs with optional keep-with-next
    align_styles: dict[tuple[str, bool], tuple[str, str]] = {}
    for al in ("left", "center", "right"):
        for kwn in (False, True):
            suf = "_kwn" if kwn else ""
            hp_name = f"{t_name}.HP_{al}{suf}"
            hp_st = sub(auto_styles, "style", "style", {
                "style:name": hp_name,
                "style:family": "paragraph",
                "style:parent-style-name": "Table_20_Heading",
            })
            sub(hp_st, "style", "paragraph-properties", {
                "fo:text-align": al,
                "fo:line-height": "110%",
                "fo:margin-top": "0.01cm",
                "fo:margin-bottom": "0.01cm",
                "fo:keep-with-next": "always",
            })
            sub(hp_st, "style", "text-properties", {
                "fo:font-size": f"{font_pt:.1f}pt",
                "fo:font-weight": "bold",
                "fo:color": "#004C8C",
            })

            bp_name = f"{t_name}.BP_{al}{suf}"
            bp_props = {
                "fo:text-align": al,
                "fo:line-height": "112%",
                "fo:margin-top": "0.01cm",
                "fo:margin-bottom": "0.01cm",
            }
            if kwn:
                bp_props["fo:keep-with-next"] = "always"
            bp_st = sub(auto_styles, "style", "style", {
                "style:name": bp_name,
                "style:family": "paragraph",
                "style:parent-style-name": "Table_20_Contents",
            })
            sub(bp_st, "style", "paragraph-properties", bp_props)
            sub(bp_st, "style", "text-properties", {
                "fo:font-size": f"{font_pt:.1f}pt",
                "fo:color": "#1F2933",
            })
            align_styles[(al, kwn)] = (hp_name, bp_name)

    keep_whole_table = len(rows) <= 12

    tbl = sub(body_text, "table", "table", {
        "table:name": t_name,
        "table:style-name": t_name,
    })
    for ci in range(ncols):
        sub(tbl, "table", "table-column", {
            "table:style-name": f"{t_name}.Col{ci}",
        })

    # Header row
    hdr_group = sub(tbl, "table", "table-header-rows")
    hrow = sub(hdr_group, "table", "table-row", {"table:style-name": row_keep_name})
    for ci, htext in enumerate(headers):
        al = alignments[ci] if ci < len(alignments) else "left"
        hp_name = align_styles[(al, True)][0]
        cell = sub(hrow, "table", "table-cell", {
            "table:style-name": h_cell_name,
            "office:value-type": "string",
        })
        p = sub(cell, "text", "p", {"text:style-name": hp_name})
        render_inline_table(p, htext.strip(), bold=True, is_wide=is_wide, is_header=True)

    # Data rows
    for ri, row in enumerate(rows):
        trow = sub(tbl, "table", "table-row", {"table:style-name": row_keep_name})
        is_last = ri == len(rows) - 1
        first_plain = re.sub(r"[`*_]", "", row[0].strip()) if row else ""
        is_total = is_last and first_plain.lower() in ("celkem", "total", "součet")
        if is_total:
            c_style = total_cell_name
        elif is_last:
            c_style = last_cell_name
        else:
            c_style = b_cell_name
        for ci in range(ncols):
            al = alignments[ci] if ci < len(alignments) else "left"
            bp_name = align_styles[(al, keep_whole_table and not is_last)][1]
            val = row[ci].strip() if ci < len(row) else ""
            cell = sub(trow, "table", "table-cell", {
                "table:style-name": c_style,
                "office:value-type": "string",
            })
            p = sub(cell, "text", "p", {"text:style-name": bp_name})
            # In wide tables, format "val ± std" and "count / total (pct)" cleanly onto 2 symmetric lines
            pm_match = re.match(r"^(\*\*)?`([^`]+?)\s*±\s*([^`]+?)`(\*\*)?$", val) if is_wide else None
            cp_match = re.match(r"^(\*\*)?`([^`]+?/\s*[^`]+?)`\s*\((.+)\)(\*\*)?$", val) if is_wide else None
            if pm_match:
                is_b = bool(pm_match.group(1) and pm_match.group(4))
                v1, v2 = pm_match.group(2).strip(), pm_match.group(3).strip()
                render_inline_table(p, f"**`{v1}`**" if is_b else f"`{v1}`", bold=False, is_wide=is_wide)
                sub(p, "text", "line-break")
                render_inline_table(p, f"**`± {v2}`**" if is_b else f"`± {v2}`", bold=False, is_wide=is_wide)
            elif cp_match:
                is_b = bool(cp_match.group(1) and cp_match.group(4))
                v1, v2 = cp_match.group(2).strip().replace(" ", "\u00A0"), cp_match.group(3).strip()
                render_inline_table(p, f"**`{v1}`**" if is_b else f"`{v1}`", bold=False, is_wide=is_wide)
                sub(p, "text", "line-break")
                render_inline_table(p, f"**({v2})**" if is_b else f"({v2})", bold=False, is_wide=is_wide)
            else:
                render_inline_table(p, val, bold=False, is_wide=is_wide)


def render_inline_table(
    parent: etree._Element,
    text: str,
    bold: bool = False,
    is_wide: bool = False,
    is_header: bool = False,
) -> None:
    """Render inline content inside tables using compact styles."""
    pos = 0
    for m in INLINE_RE.finditer(text):
        if m.start() > pos:
            append_text_with_math_fallback(parent, text[pos:m.start()], nbsp=True)
        tok = m.group(0)
        if tok.startswith("***") and tok.endswith("***") and len(tok) > 6:
            sp_b = sub(parent, "text", "span", {"text:style-name": "Strong_20_Emphasis"})
            sp_i = sub(sp_b, "text", "span", {"text:style-name": "Emphasis"})
            render_inline_table(sp_i, tok[3:-3], bold=True, is_wide=is_wide, is_header=is_header)
        elif tok.startswith("**") and tok.endswith("**") and len(tok) > 4:
            sp = sub(parent, "text", "span", {"text:style-name": "Strong_20_Emphasis"})
            render_inline_table(sp, tok[2:-2], bold=True, is_wide=is_wide, is_header=is_header)
        elif tok.startswith("*") and tok.endswith("*") and len(tok) > 2:
            sp = sub(parent, "text", "span", {"text:style-name": "Emphasis"})
            render_inline_table(sp, tok[1:-1], bold=bold, is_wide=is_wide, is_header=is_header)
        elif tok.startswith("`") and tok.endswith("`"):
            if is_header:
                st = "Table_20_Source_20_Header_Bold"
            elif bold:
                st = "Table_20_Source_20_Body_Bold" if is_wide else "Table_20_Source_20_Narrow_Bold"
            else:
                st = "Table_20_Source_20_Compact" if is_wide else "Table_20_Source_20_Text"
            code_txt = tok[1:-1]
            code_txt = re.sub(r"(?<=\d) (?=\d{3}(?!\d)|%|±|×|→)|(?<=[±×→]) (?=\d)", "\u00A0", code_txt)
            sub(parent, "text", "span", {"text:style-name": st}, code_txt)
        elif tok.startswith("$") and tok.endswith("$") and len(tok) > 2:
            render_inline_math(parent, tok[1:-1])
        elif tok.startswith("["):
            lm = re.match(r"^\[([^\]]+)\]\(([^)]+)\)$", tok)
            if lm:
                link = sub(parent, "text", "a", {
                    "xlink:type": "simple",
                    "xlink:href": lm.group(2),
                    "text:style-name": "Internet_20_link",
                    "text:visited-style-name": "Internet_20_link",
                })
                render_inline_table(link, lm.group(1), bold=bold, is_wide=is_wide, is_header=is_header)
            else:
                append_text_with_math_fallback(parent, tok, nbsp=True)
        else:
            append_text_with_math_fallback(parent, tok, nbsp=True)
        pos = m.end()
    if pos < len(text):
        append_text_with_math_fallback(parent, text[pos:], nbsp=True)


def parse_table_alignments(sep_line: str) -> list[str]:
    cells = [c.strip() for c in sep_line.strip().strip("|").split("|")]
    aligns = []
    for c in cells:
        if c.startswith(":") and c.endswith(":"):
            aligns.append("center")
        elif c.endswith(":"):
            aligns.append("right")
        else:
            aligns.append("left")
    return aligns


def split_table_row(line: str) -> list[str]:
    return [c.strip() for c in line.strip().strip("|").split("|")]


def is_table_start(lines: list[str], idx: int) -> bool:
    if idx + 1 >= len(lines):
        return False
    cur = lines[idx].strip()
    nxt = lines[idx + 1].strip()
    return (
        "|" in cur
        and bool(re.match(r"^\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)+\|?$", nxt))
    )


def parse_list_block(lines: list[str], start: int) -> tuple[list[tuple[int, str, str]], int]:
    """Parse contiguous bullet/numbered list items preserving nesting via indentation."""
    items: list[tuple[int, str, str]] = []
    i = start
    list_item_re = re.compile(r"^(\s*)([-*+]|\d+\.)\s+(.+)$")
    while i < len(lines):
        m = list_item_re.match(lines[i])
        if not m:
            break
        indent = len(m.group(1).expandtabs(4))
        marker = m.group(2)
        kind = "num" if marker[0].isdigit() else "bullet"
        text = m.group(3).strip()
        items.append((indent, kind, text))
        i += 1
    return items, i


def render_list_items(
    parent: etree._Element,
    items: list[tuple[int, str, str]],
) -> None:
    """Emit properly nested ODF <text:list> matching technicka_zprava_2.ott style names."""
    if not items:
        return
    # Stack holds tuples of (indent, list_element, last_li_element, kind)
    stack: list[tuple[int, etree._Element, etree._Element | None, str]] = []
    style_by_kind = {
        "bullet": ("MD_5f_Bullet_5f_List", "List_20_Compact"),
        "num": ("MD_5f_Number_5f_List", "Numbering_20_Compact"),
    }

    for indent, kind, text in items:
        list_style, p_style = style_by_kind[kind]
        if not stack:
            lst = sub(parent, "text", "list", {"text:style-name": list_style})
            stack.append((indent, lst, None, kind))
        elif indent > stack[-1][0]:
            parent_li = stack[-1][2]
            if parent_li is None:
                parent_li = sub(stack[-1][1], "text", "list-item")
            sub_lst = sub(parent_li, "text", "list")
            stack.append((indent, sub_lst, None, kind))
        else:
            while len(stack) > 1 and indent < stack[-1][0]:
                stack.pop()
            if len(stack) == 1 and kind != stack[-1][3]:
                stack.pop()
                lst = sub(parent, "text", "list", {"text:style-name": list_style})
                stack.append((indent, lst, None, kind))

        cur_indent, cur_lst, _, cur_kind = stack[-1]
        li = sub(cur_lst, "text", "list-item")
        p = sub(li, "text", "p", {"text:style-name": p_style})
        render_inline(p, text)
        stack[-1] = (cur_indent, cur_lst, li, cur_kind)


def extract_doc_title(md_text: str) -> str | None:
    for line in md_text.splitlines():
        m = re.match(r"^#\s+(.+)$", line.strip())
        if m:
            return m.group(1).strip()
    return None


def build_content_xml(
    md_text: str,
    md_dir: Path,
    template_ott: Path,
    max_img_w: float,
    max_img_h: float,
    table_captions_above: bool = True,
) -> tuple[bytes, list[EmbeddedImage]]:
    # Copy font-face-decls from template so all template fonts match 1:1
    with zipfile.ZipFile(template_ott, "r") as zin:
        tpl_content = etree.fromstring(zin.read("content.xml"))

    root = etree.Element(
        q("office", "document-content"),
        nsmap={k: v for k, v in NS.items() if k != "manifest"},
    )
    root.set(q("office", "version"), "1.4")
    sub(root, "office", "scripts")

    fonts = sub(root, "office", "font-face-decls")
    tpl_fonts = tpl_content.find(q("office", "font-face-decls"))
    seen_fonts: set[str] = set()
    if tpl_fonts is not None:
        for ff in tpl_fonts:
            name = ff.get(q("style", "name"))
            if name:
                seen_fonts.add(name)
            fonts.append(etree.fromstring(etree.tostring(ff)))
    if "Noto Sans Math" not in seen_fonts:
        sub(fonts, "style", "font-face", {
            "style:name": "Noto Sans Math",
            "svg:font-family": "'Noto Sans Math'",
            "style:font-family-generic": "system",
            "style:font-pitch": "variable",
        })

    auto_styles = sub(root, "office", "automatic-styles")
    add_custom_auto_styles(auto_styles)

    body = sub(root, "office", "body")
    body_text = sub(body, "office", "text")

    seq_decls = sub(body_text, "text", "sequence-decls")
    for sname in ("Illustration", "Table", "Text", "Drawing", "Figure"):
        sub(seq_decls, "text", "sequence-decl", {
            "text:display-outline-level": "0",
            "text:name": sname,
        })

    lines = md_text.splitlines()
    i = 0
    n = len(lines)
    fig_idx = 0
    table_idx = 0
    embedded_images: list[EmbeddedImage] = []
    after_title = False
    in_bibliography = False

    while i < n:
        line = lines[i]
        stripped = line.strip()

        if not stripped:
            i += 1
            continue

        # Horizontal rule
        if re.match(r"^(-{3,}|\*{3,}|_{3,})$", stripped):
            sub(body_text, "text", "p", {"text:style-name": "Horizontal_20_Line"})
            after_title = False
            i += 1
            continue

        # Fenced code block
        if stripped.startswith("```"):
            after_title = False
            i += 1
            code_lines: list[str] = []
            while i < n and not lines[i].strip().startswith("```"):
                code_lines.append(lines[i])
                i += 1
            i += 1
            p = sub(body_text, "text", "p", {"text:style-name": "Preformatted_20_Text"})
            for ci, cl in enumerate(code_lines):
                if ci > 0:
                    sub(p, "text", "line-break")
                append_text_chunk(p, cl)
            continue

        # Headings
        hm = re.match(r"^(#{1,4})\s+(.+)$", stripped)
        if hm:
            lvl = len(hm.group(1))
            htext = hm.group(2).strip()
            if lvl == 1:
                p = sub(body_text, "text", "p", {"text:style-name": "Title"})
                render_inline(p, htext)
                after_title = True
                in_bibliography = False
            else:
                after_title = False
                outline_lvl = lvl - 1
                style_name = {2: "Heading_20_1", 3: "Heading_20_2", 4: "Heading_20_3"}[lvl]
                h = sub(body_text, "text", "h", {
                    "text:style-name": style_name,
                    "text:outline-level": str(outline_lvl),
                })
                render_inline(h, htext)
                if lvl == 2:
                    in_bibliography = bool(re.search(r"literatura|zdroje|reference", htext, re.I))
            i += 1
            continue

        # Metadata block right below Title (e.g., **Autor:** ...  \n**Předmět:** ...)
        if after_title and re.match(r"^\*\*[^*]+:\*\*", stripped):
            meta_lines: list[str] = []
            while i < n and lines[i].strip() and not lines[i].strip().startswith("#"):
                meta_lines.append(lines[i].strip())
                i += 1
            p = sub(body_text, "text", "p", {"text:style-name": "Doc_20_Meta"})
            for mi, ml in enumerate(meta_lines):
                if mi > 0:
                    sub(p, "text", "line-break")
                render_inline(p, ml, nbsp=True)
            after_title = False
            continue
        after_title = False

        # Standalone image: ![alt](path)
        im = re.match(r"^!\[([^\]]*)\]\(([^)]+)\)$", stripped)
        if im:
            alt_text = im.group(1).strip()
            img_rel = im.group(2).strip()
            img_path = (md_dir / img_rel).resolve()
            if img_path.exists():
                fig_idx += 1
                w_cm, h_cm = compute_image_size_cm(
                    img_path,
                    printable_width_cm=16.6,
                    max_width_cm=max_img_w,
                    max_height_cm=max_img_h,
                )
                ext = img_path.suffix.lower() or ".png"
                zip_path = f"Pictures/fig_{fig_idx}{ext}"
                mtype = mimetypes.guess_type(img_path.name)[0] or "image/png"
                embedded_images.append(EmbeddedImage(zip_path, img_path, mtype, w_cm, h_cm))

                fp = sub(body_text, "text", "p", {"text:style-name": "Figure_20_Paragraph"})
                frame = sub(fp, "draw", "frame", {
                    "draw:style-name": "MDImageFrame",
                    "draw:name": f"Figure{fig_idx}",
                    "text:anchor-type": "as-char",
                    "svg:width": f"{w_cm:.2f}cm",
                    "svg:height": f"{h_cm:.2f}cm",
                    "draw:z-index": str(fig_idx - 1),
                })
                sub(frame, "draw", "image", {
                    "xlink:href": zip_path,
                    "xlink:type": "simple",
                    "xlink:show": "embed",
                    "xlink:actuate": "onLoad",
                    "draw:mime-type": mtype,
                })
                if alt_text:
                    sub(frame, "svg", "title", text=alt_text)

                # Look ahead for an explicit "*Obrázek N: ...*" caption to avoid duplicate captions
                j = i + 1
                while j < n and not lines[j].strip():
                    j += 1
                if j < n and FIG_CAPTION_RE.match(lines[j].strip()):
                    cap_inner = FIG_CAPTION_RE.match(lines[j].strip()).group(1).strip()
                    cp = sub(body_text, "text", "p", {"text:style-name": "Figure_20_Caption"})
                    render_inline(cp, cap_inner, nbsp=True, in_italic_caption=True)
                    i = j + 1
                    continue
                if alt_text:
                    cp = sub(body_text, "text", "p", {"text:style-name": "Figure_20_Caption"})
                    render_inline(cp, f"Obrázek\u00A0{fig_idx}: {alt_text}", nbsp=True, in_italic_caption=True)
            else:
                p = sub(body_text, "text", "p", {"text:style-name": "Figure_20_Caption"})
                append_text_chunk(p, f"[Chybějící obrázek: {img_rel}]")
            i += 1
            continue

        # Explicit table caption before table
        tcm = TABLE_CAPTION_RE.match(stripped)
        if tcm:
            cp = sub(body_text, "text", "p", {"text:style-name": "Table_20_Caption"})
            render_inline(cp, tcm.group(1).strip(), nbsp=True, in_italic_caption=True)
            i += 1
            continue

        # Markdown table
        if is_table_start(lines, i):
            headers = split_table_row(stripped)
            alignments = parse_table_alignments(lines[i + 1].strip())
            i += 2
            trows: list[list[str]] = []
            while i < n and "|" in lines[i] and lines[i].strip():
                trows.append(split_table_row(lines[i].strip()))
                i += 1

            # Check for trailing table caption right after table (e.g., Table 2)
            j = i
            while j < n and not lines[j].strip():
                j += 1
            trailing_cap: str | None = None
            if j < n and TABLE_CAPTION_RE.match(lines[j].strip()):
                trailing_cap = TABLE_CAPTION_RE.match(lines[j].strip()).group(1).strip()
                i = j + 1

            if trailing_cap and table_captions_above:
                cp = sub(body_text, "text", "p", {"text:style-name": "Table_20_Caption"})
                render_inline(cp, trailing_cap, nbsp=True, in_italic_caption=True)

            table_idx += 1
            add_table(body_text, auto_styles, table_idx, headers, alignments, trows)

            if trailing_cap and not table_captions_above:
                cp = sub(body_text, "text", "p", {"text:style-name": "Caption"})
                render_inline(cp, trailing_cap, nbsp=True, in_italic_caption=True)
            continue

        # Blockquote
        if stripped.startswith(">"):
            q_lines: list[str] = []
            while i < n and lines[i].strip().startswith(">"):
                q_lines.append(re.sub(r"^>\s?", "", lines[i].strip()))
                i += 1
            p = sub(body_text, "text", "p", {"text:style-name": "Quotations"})
            render_inline(p, " ".join(q_lines))
            continue

        # Bullet or numbered list (with nesting)
        if re.match(r"^\s*([-*+]|\d+\.)\s+", line):
            items, i = parse_list_block(lines, i)
            render_list_items(body_text, items)
            continue

        # Normal paragraph (preserving Markdown hard line breaks: trailing two spaces or backslash)
        para_lines: list[tuple[str, bool]] = []
        while i < n:
            raw = lines[i]
            cur = raw.strip()
            if (
                not cur
                or cur.startswith("#")
                or cur.startswith("```")
                or cur.startswith(">")
                or re.match(r"^\s*([-*+]|\d+\.)\s+", raw)
                or re.match(r"^(-{3,}|\*{3,}|_{3,})$", cur)
                or re.match(r"^!\[([^\]]*)\]\(([^)]+)\)$", cur)
                or EXPLICIT_CAPTION_RE.match(cur)
                or is_table_start(lines, i)
            ):
                break
            hard_break = raw.endswith("  ") or raw.endswith("\\")
            cleaned = cur[:-1].rstrip() if cur.endswith("\\") else cur
            para_lines.append((cleaned, hard_break))
            i += 1

        if para_lines:
            # Keep lead-in paragraphs ending with ":" or immediately introducing a figure attached to the next block
            j_next = i
            while j_next < n and not lines[j_next].strip():
                j_next += 1
            next_is_figure = j_next < n and bool(re.match(r"^!\[([^\]]*)\]\(([^)]+)\)$", lines[j_next].strip()))
            ends_with_colon = para_lines[-1][0].rstrip().endswith(":")
            if in_bibliography:
                p_style = "Bibliography_20_Item"
            elif ends_with_colon or next_is_figure:
                p_style = "Body_20_Compact_KWN"
            else:
                p_style = "Body_20_Compact"
            p = sub(body_text, "text", "p", {"text:style-name": p_style})
            buf: list[str] = []
            for idx_pl, (pl, hb) in enumerate(para_lines):
                buf.append(pl)
                if hb and idx_pl < len(para_lines) - 1:
                    render_inline(p, " ".join(buf), nbsp=not in_bibliography)
                    buf.clear()
                    sub(p, "text", "line-break")
            if buf:
                render_inline(p, " ".join(buf), nbsp=not in_bibliography)

    xml_bytes = etree.tostring(root, xml_declaration=True, encoding="UTF-8", pretty_print=False)
    return xml_bytes, embedded_images


def update_meta_xml(meta_bytes: bytes, title: str | None) -> bytes:
    mroot = etree.fromstring(meta_bytes)
    meta_el = mroot.find(q("office", "meta"))
    if meta_el is not None:
        if title:
            t_el = meta_el.find(q("dc", "title"))
            if t_el is None:
                t_el = sub(meta_el, "dc", "title")
            t_el.text = title
        d_el = meta_el.find(q("dc", "date"))
        if d_el is not None:
            d_el.text = datetime.now().isoformat()
        ic_el = meta_el.find(q("meta", "initial-creator"))
        if ic_el is None:
            ic_el = sub(meta_el, "meta", "initial-creator")
        ic_el.text = "Pavel Musil"
        # Remove stale template stats/duration
        for tag in (
            q("meta", "editing-duration"),
            q("meta", "editing-cycles"),
            q("meta", "document-statistic"),
        ):
            el = meta_el.find(tag)
            if el is not None:
                meta_el.remove(el)
    return etree.tostring(mroot, xml_declaration=True, encoding="UTF-8", pretty_print=False)


def build_odt_from_template(
    template_ott: Path,
    md_path: Path,
    out_odt: Path,
    max_img_w: float,
    max_img_h: float,
    table_captions_above: bool = True,
) -> list[EmbeddedImage]:
    md_text = md_path.read_text(encoding="utf-8")
    doc_title = extract_doc_title(md_text)
    content_bytes, embedded_images = build_content_xml(
        md_text,
        md_path.parent,
        template_ott=template_ott,
        max_img_w=max_img_w,
        max_img_h=max_img_h,
        table_captions_above=table_captions_above,
    )

    out_odt.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(template_ott, "r") as zin, zipfile.ZipFile(out_odt, "w") as zout:
        # ODF requires mimetype to be the first entry, uncompressed.
        zout.writestr("mimetype", ODT_MIMETYPE.encode("ascii"), compress_type=zipfile.ZIP_STORED)

        manifest_bytes: bytes | None = None
        for item in zin.infolist():
            if item.filename in ("mimetype", "content.xml", "Thumbnails/thumbnail.png"):
                continue
            data = zin.read(item.filename)
            if item.filename == "META-INF/manifest.xml":
                manifest_bytes = data
                continue
            if item.filename == "meta.xml":
                data = update_meta_xml(data, doc_title)
            zout.writestr(item.filename, data, compress_type=zipfile.ZIP_DEFLATED)

        zout.writestr("content.xml", content_bytes, compress_type=zipfile.ZIP_DEFLATED)

        for img in embedded_images:
            zout.writestr(img.zip_path, img.src_path.read_bytes(), compress_type=zipfile.ZIP_DEFLATED)

        if manifest_bytes is not None:
            mroot = etree.fromstring(manifest_bytes)
            for fe in list(mroot.findall(q("manifest", "file-entry"))):
                fp = fe.get(q("manifest", "full-path"))
                if fp == "/":
                    fe.set(q("manifest", "media-type"), ODT_MIMETYPE)
                elif fp == "Thumbnails/thumbnail.png":
                    mroot.remove(fe)
            for img in embedded_images:
                sub(mroot, "manifest", "file-entry", {
                    "manifest:full-path": img.zip_path,
                    "manifest:media-type": img.media_type,
                })
            updated_manifest = etree.tostring(mroot, xml_declaration=True, encoding="UTF-8", pretty_print=True)
        else:
            mroot = etree.Element(q("manifest", "manifest"), nsmap={"manifest": NS["manifest"]})
            mroot.set(q("manifest", "version"), "1.4")
            for fp, mt in [("/", ODT_MIMETYPE), ("styles.xml", "text/xml"), ("content.xml", "text/xml")]:
                sub(mroot, "manifest", "file-entry", {"manifest:full-path": fp, "manifest:media-type": mt})
            for img in embedded_images:
                sub(mroot, "manifest", "file-entry", {"manifest:full-path": img.zip_path, "manifest:media-type": img.media_type})
            updated_manifest = etree.tostring(mroot, xml_declaration=True, encoding="UTF-8", pretty_print=True)

        zout.writestr("META-INF/manifest.xml", updated_manifest, compress_type=zipfile.ZIP_DEFLATED)

    return embedded_images


def convert_odt_to_pdf(odt_path: Path, out_pdf: Path) -> None:
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmpdir:
        lo_profile = Path(tmpdir) / "lo_profile"
        lo_profile.mkdir(parents=True, exist_ok=True)
        cmd = [
            "libreoffice",
            f"-env:UserInstallation={lo_profile.as_uri()}",
            "--headless",
            "--convert-to",
            "pdf",
            "--outdir",
            tmpdir,
            str(odt_path),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=True)
        generated_pdf = Path(tmpdir) / f"{odt_path.stem}.pdf"
        if not generated_pdf.exists():
            raise RuntimeError(f"LibreOffice did not produce PDF: {res.stdout}\n{res.stderr}")
        out_pdf.write_bytes(generated_pdf.read_bytes())


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert Markdown report to ODT and PDF using an .ott template.")
    parser.add_argument("markdown", nargs="?", default="docs/report.md", help="Input Markdown file (.md)")
    parser.add_argument(
        "--template",
        default="docs/templates/technicka_zprava_2.ott",
        help="LibreOffice Writer template (.ott)",
    )
    parser.add_argument("--odt", help="Output .odt path (defaults to <markdown_stem>.odt)")
    parser.add_argument("--pdf", help="Output .pdf path (defaults to <markdown_stem>.pdf)")
    parser.add_argument("--max-img-width", type=float, default=16.0, help="Max width for wide diagrams in cm")
    parser.add_argument("--max-img-height", type=float, default=8.8, help="Max height for wide diagrams in cm")
    parser.add_argument(
        "--keep-trailing-table-captions",
        action="store_true",
        help="Do not move trailing '*Tabulka N: ...*' captions above the table",
    )
    args = parser.parse_args()

    md_path = Path(args.markdown).resolve()
    template_path = Path(args.template).resolve()
    out_odt = Path(args.odt).resolve() if args.odt else md_path.with_suffix(".odt")
    out_pdf = Path(args.pdf).resolve() if args.pdf else md_path.with_suffix(".pdf")

    images = build_odt_from_template(
        template_path,
        md_path,
        out_odt,
        max_img_w=args.max_img_width,
        max_img_h=args.max_img_height,
        table_captions_above=not args.keep_trailing_table_captions,
    )
    print(f"ODT written: {out_odt} ({len(images)} figures embedded)")

    convert_odt_to_pdf(out_odt, out_pdf)
    print(f"PDF written: {out_pdf}")


if __name__ == "__main__":
    main()
