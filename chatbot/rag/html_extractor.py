"""
NutriCare AI - Safe Offline HTML Medical Document Extractor.

Extracts structured medical content blocks from local HTML files using
BeautifulSoup without executing JavaScript or fetching external resources.
Applies explicit source-specific article selectors verified against the
collected medical corpus and preserves provenance, warnings, lists, tables,
and references.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

from bs4 import BeautifulSoup, Comment, NavigableString, Tag

from chatbot.rag.content_structure import (
    ContentLimitError,
    RawExtractedElement,
    build_structured_blocks,
    contains_warning_cue,
    normalize_extracted_text,
)
from chatbot.rag.extraction_config import MAX_CONTENT_BLOCKS, MAX_EXTRACTED_CHARS, MAX_INPUT_FILE_BYTES
from chatbot.rag.extraction_schemas import StructuredContentBlock


_GLOBAL_REMOVE_SELECTORS = (
    "script",
    "style",
    "noscript",
    "template",
    "svg",
    "canvas",
    "iframe",
    "form",
    "button",
    "input",
    "select",
    "textarea",
    "nav",
    "header",
    "footer",
    "[role='navigation']",
    "[role='banner']",
    "[role='search']",
    "[aria-hidden='true']",
    "[class*='cookie']",
    "[id*='cookie']",
    "[class*='consent']",
    "[class*='newsletter']",
    "[class*='social']",
    "[class*='share']",
    "[class*='breadcrumb']",
    "[id*='breadcrumb']",
    "[class*='advertisement']",
    "[class*='ads-']",
)

_JS_SHELL_PHRASES = (
    "enable javascript",
    "javascript is required",
    "requires javascript to run",
    "you need to enable javascript",
    "please turn on javascript",
)


@dataclass(frozen=True, slots=True)
class HtmlSourceRule:
    """Declarative per-organization HTML content and chrome-stripping selectors."""

    organization_id: str
    title_selectors: tuple[str, ...]
    container_selectors: tuple[str, ...]
    remove_selectors: tuple[str, ...] = ()
    note_selectors: tuple[str, ...] = ()
    reference_selectors: tuple[str, ...] = ()
    subtitle_selectors: tuple[str, ...] = ()
    strip_in_page_toc: bool = False


ORG_HTML_RULES = MappingProxyType({
    "who": HtmlSourceRule(
        organization_id="who",
        title_selectors=("#content h1", ".sf-item-header-wrapper h1", "h1"),
        container_selectors=("article.sf-detail-body-wrapper",),
        remove_selectors=(".sf-related", ".sf-share", ".sf-social-share"),
        note_selectors=(".sf-item-header-wrapper .timestamp",),
    ),
    "niddk": HtmlSourceRule(
        organization_id="niddk",
        title_selectors=("article.dk-content h1", "h1"),
        container_selectors=(
            "article.dk-content .health-detail-content",
            "article.dk-content",
        ),
        remove_selectors=(".dk-share", ".previous-next", ".site-alerts", ".dk-cta", "aside.references", ".disclaimer", ".dk-review-date"),
        note_selectors=("article.dk-content .dk-review-date", "article.dk-content .disclaimer"),
        reference_selectors=("article.dk-content aside.references",),
        strip_in_page_toc=True,
    ),
    "cdc": HtmlSourceRule(
        organization_id="cdc",
        title_selectors=("main h1", "h1"),
        container_selectors=(
            "#content .cdc-dfe-body__top .dfe-section--page-summary",
            "#content .cdc-dfe-body__center",
        ),
        remove_selectors=(
            ".cdc-dfe-body__right",
            ".page-right-rail",
            ".page-mobile-bar",
            ".page-content-sources",
            ".related-pages",
            ".cdc-callout__icon",
        ),
        note_selectors=("#content .callout-content-source",),
    ),
    "medlineplus": HtmlSourceRule(
        organization_id="medlineplus",
        title_selectors=("#mplus-content article .page-info h1", "article h1", "h1"),
        # NLM MedlinePlus public-domain permission applies strictly to the Health Topic Summary;
        # external resource sections (#section51+) and A.D.A.M. encyclopedia aside links are excluded.
        container_selectors=("#topic-summary",),
        remove_selectors=("div.side", ".page-action-bottom", "#toc-section", "#table-of-contents"),
        subtitle_selectors=("#mplus-content article .page-info .alsocalled", "#mplus-content article .page-info .also-called"),
    ),
    "nhs": HtmlSourceRule(
        organization_id="nhs",
        title_selectors=("main#maincontent h1", "main h1", "h1"),
        container_selectors=(
            "main#maincontent article .nhsuk-grid-column-two-thirds",
            "main#maincontent article",
        ),
        remove_selectors=("aside", ".nhsuk-breadcrumb", ".nhsuk-review-date", ".nhsuk-u-secondary-text-color", ".nhsuk-media"),
        note_selectors=("main#maincontent .nhsuk-u-secondary-text-color",),
    ),
    "generic": HtmlSourceRule(
        organization_id="generic",
        title_selectors=("main article h1", "article h1", "main h1", "h1", "title"),
        container_selectors=("main article", "article", "main", "[role='main']"),
        remove_selectors=("aside:not(.references)", "[class*='sidebar']", "[class*='related']"),
        reference_selectors=("aside.references", ".references", "[class*='footnote']"),
    ),
})


class HtmlExtractionError(RuntimeError):
    """Raised when HTML parsing or content identification fails."""


@dataclass(frozen=True, slots=True)
class HtmlExtractionOutput:
    """Raw structured output returned by the offline HTML parser."""

    extracted_title: str | None
    content_blocks: tuple[StructuredContentBlock, ...]
    warnings: tuple[str, ...]
    selector_used: str
    raw_size_bytes: int
    duration_seconds: float
    has_complex_table: bool
    external_link_ratio: float


def _strip_noise_nodes(soup: BeautifulSoup, extra_selectors: tuple[str, ...]) -> None:
    """Remove HTML comments and unwanted navigation/script/cookie nodes in memory."""
    for comment in soup.find_all(string=lambda s: isinstance(s, Comment)):
        comment.extract()

    for selector in (*_GLOBAL_REMOVE_SELECTORS, *extra_selectors):
        for node in soup.select(selector):
            node.decompose()


def _detect_js_shell(soup: BeautifulSoup, container_text: str) -> bool:
    """Detect SPA/JavaScript-only placeholder shells lacking real prose."""
    full_lower = soup.get_text(" ", strip=True).lower()
    if any(phrase in full_lower for phrase in _JS_SHELL_PHRASES) and len(container_text) < 250:
        return True
    if len(container_text.strip()) < 40 and (
        soup.select_one("div#root:empty, div#__next:empty, div#app:empty") is not None
    ):
        return True
    return False


def _strip_niddk_in_page_toc(container: Tag) -> None:
    """Remove NIDDK's leading 'On this page:' / 'In this section :' anchor list."""
    children = [c for c in container.children if isinstance(c, Tag)]
    for idx, tag in enumerate(children[:4]):
        text_lower = normalize_extracted_text(tag.get_text(" ", strip=True)).lower()
        if tag.name == "p" and text_lower in ("on this page:", "in this section :", "in this section:"):
            if idx + 1 < len(children) and children[idx + 1].name in ("ul", "ol"):
                next_list = children[idx + 1]
                links = next_list.find_all("a")
                if links and all((a.get("href") or "").startswith("#") for a in links):
                    next_list.decompose()
            tag.decompose()
            break


def _extract_list_items(list_tag: Tag, depth: int = 0) -> tuple[list[str], list[int]]:
    """Flatten nested ul/ol elements cleanly while tracking zero-based nesting depths."""
    items: list[str] = []
    depths: list[int] = []
    for li in list_tag.find_all("li", recursive=False):
        nested_lists = li.find_all(["ul", "ol"], recursive=False)
        text_parts: list[str] = []
        for child in li.children:
            if isinstance(child, Tag) and child.name in ("ul", "ol"):
                continue
            if isinstance(child, (Tag, NavigableString)):
                txt = child.get_text(" ", strip=True) if isinstance(child, Tag) else str(child)
                if txt.strip():
                    text_parts.append(txt)
        line = normalize_extracted_text(" ".join(text_parts))
        if line:
            items.append(line)
            depths.append(depth)
        for sub in nested_lists:
            sub_items, sub_depths = _extract_list_items(sub, depth + 1)
            items.extend(sub_items)
            depths.extend(sub_depths)
    return items, depths


def _extract_table(
    table_tag: Tag,
    location: str,
) -> tuple[RawExtractedElement | None, bool]:
    """Extract a structured table preserving headers, rows, caption, and span complexity."""
    caption_tag = table_tag.find("caption", recursive=False)
    caption = (
        normalize_extracted_text(caption_tag.get_text(" ", strip=True))
        if caption_tag
        else None
    )

    complex_flag = bool(table_tag.find("table"))
    all_rows = table_tag.find_all("tr")
    if not all_rows:
        return None, False

    headers: list[str] = []
    data_rows: list[tuple[str, ...]] = []

    thead = table_tag.find("thead", recursive=False)
    header_rows_done = False
    for row_idx, tr in enumerate(all_rows):
        cells = tr.find_all(["th", "td"], recursive=False)
        if not cells:
            continue
        for cell in cells:
            if cell.get("rowspan") not in (None, "1") or cell.get("colspan") not in (None, "1"):
                complex_flag = True
        cell_texts = tuple(normalize_extracted_text(c.get_text(" ", strip=True)) for c in cells)
        is_thead_row = thead is not None and tr in thead.find_all("tr")
        all_th = all(c.name == "th" for c in cells)
        if (is_thead_row or (row_idx == 0 and all_th)) and not header_rows_done:
            headers = list(cell_texts)
            header_rows_done = True
        else:
            data_rows.append(cell_texts)

    col_counts = {len(r) for r in data_rows if r}
    if headers:
        col_counts.add(len(headers))
    if len(col_counts) > 1:
        complex_flag = True

    rendered_lines: list[str] = []
    if caption:
        rendered_lines.append(f"Table: {caption}")
    if headers:
        rendered_lines.append(" | ".join(headers))
    for row in data_rows:
        rendered_lines.append(" | ".join(row))
    rendered = normalize_extracted_text("\n".join(rendered_lines))
    if not rendered:
        return None, complex_flag

    return (
        RawExtractedElement(
            kind="table",
            text=rendered,
            source_location=location,
            headers=tuple(headers),
            rows=tuple(data_rows),
            caption=caption or None,
            complex_structure_flag=complex_flag,
            structural_metadata={
                "tag": "table",
                "row_count": len(data_rows),
                "column_count": max(col_counts) if col_counts else 0,
            },
        ),
        complex_flag,
    )


def _node_locator(tag: Tag, index: int) -> str:
    tag_id = tag.get("id")
    if isinstance(tag_id, str) and tag_id.strip():
        return f"html:#{tag_id.strip()}[{index}]"
    return f"html:{tag.name}[{index}]"


def _is_warning_container(tag: Tag) -> bool:
    cls_str = " ".join(tag.get("class") or []).lower()
    role = str(tag.get("role") or "").lower()
    return (
        "warning" in cls_str
        or "alert" in cls_str
        or "danger" in cls_str
        or role == "alert"
    )


def _is_note_container(tag: Tag) -> bool:
    cls_str = " ".join(tag.get("class") or []).lower()
    return any(
        k in cls_str
        for k in (
            "cdc-callout",
            "nhsuk-inset-text",
            "nhsuk-do-dont-list",
            "callout-content-source",
            "disclaimer",
            "dk-review-date",
        )
    ) or tag.name == "blockquote"


def _walk_dom_single_node(
    child: Tag,
    elements: list[RawExtractedElement],
    *,
    counter: list[int],
    complex_table_seen: list[bool],
    ignore_h1_text: str | None = None,
) -> None:
    """Walk one Tag element in reading order."""
    _walk_children(
        [child],
        elements,
        counter=counter,
        complex_table_seen=complex_table_seen,
        ignore_h1_text=ignore_h1_text,
    )


def _walk_dom(
    root: Tag,
    elements: list[RawExtractedElement],
    *,
    counter: list[int],
    complex_table_seen: list[bool],
    ignore_h1_text: str | None = None,
) -> None:
    """Walk DOM subtree recursively in reading order preserving semantic blocks."""
    _walk_children(
        root.children,
        elements,
        counter=counter,
        complex_table_seen=complex_table_seen,
        ignore_h1_text=ignore_h1_text,
    )


def _walk_children(
    children,
    elements: list[RawExtractedElement],
    *,
    counter: list[int],
    complex_table_seen: list[bool],
    ignore_h1_text: str | None = None,
) -> None:
    for child in children:
        if not isinstance(child, Tag):
            continue

        tag_name = child.name.lower()
        idx = counter[0]
        counter[0] += 1
        loc = _node_locator(child, idx)

        if tag_name in ("h1", "h2", "h3", "h4", "h5", "h6"):
            text = normalize_extracted_text(child.get_text(" ", strip=True))
            if not text:
                continue
            level = int(tag_name[1])
            if tag_name == "h1" and ignore_h1_text and text == ignore_h1_text:
                continue
            elements.append(
                RawExtractedElement(
                    kind="heading",
                    text=text,
                    source_location=loc,
                    heading_level=level,
                    structural_metadata={"tag": tag_name},
                )
            )
            continue

        if tag_name == "p":
            if child.find(["table", "ul", "ol", "h1", "h2", "h3", "h4", "h5", "h6", "blockquote"]):
                inline_buf: list[str] = []
                for sub in child.children:
                    if isinstance(sub, NavigableString):
                        s = str(sub).strip()
                        if s:
                            inline_buf.append(s)
                    elif isinstance(sub, Tag) and sub.name.lower() in (
                        "table",
                        "ul",
                        "ol",
                        "h1",
                        "h2",
                        "h3",
                        "h4",
                        "h5",
                        "h6",
                        "blockquote",
                        "div",
                    ):
                        if inline_buf:
                            pre_text = normalize_extracted_text(" ".join(inline_buf))
                            if pre_text:
                                elements.append(
                                    RawExtractedElement(
                                        kind="paragraph",
                                        text=pre_text,
                                        source_location=loc,
                                        structural_metadata={"tag": "p"},
                                    )
                                )
                            inline_buf.clear()
                        _walk_dom_single_node(
                            sub,
                            elements,
                            counter=counter,
                            complex_table_seen=complex_table_seen,
                            ignore_h1_text=ignore_h1_text,
                        )
                    elif isinstance(sub, Tag):
                        t = sub.get_text(" ", strip=True)
                        if t:
                            inline_buf.append(t)
                if inline_buf:
                    tail_text = normalize_extracted_text(" ".join(inline_buf))
                    if tail_text:
                        elements.append(
                            RawExtractedElement(
                                kind="paragraph",
                                text=tail_text,
                                source_location=loc,
                                structural_metadata={"tag": "p"},
                            )
                        )
                continue

            text = normalize_extracted_text(child.get_text(" ", strip=True))
            if text:
                kind = "warning" if contains_warning_cue(text) and len(text) < 500 and "warning" in text.lower() else "paragraph"
                elements.append(
                    RawExtractedElement(
                        kind=kind,
                        text=text,
                        source_location=loc,
                        severity_hint="caution" if kind == "warning" else None,
                        structural_metadata={"tag": "p"},
                    )
                )
            continue

        if tag_name in ("ul", "ol"):
            items, depths = _extract_list_items(child)
            if items:
                elements.append(
                    RawExtractedElement(
                        kind="ordered_list" if tag_name == "ol" else "unordered_list",
                        text="\n".join(items),
                        source_location=loc,
                        items=tuple(items),
                        nesting_depths=tuple(depths),
                        structural_metadata={"tag": tag_name, "item_count": len(items)},
                    )
                )
            continue

        if tag_name == "table":
            tbl_elem, is_complex = _extract_table(child, loc)
            if is_complex:
                complex_table_seen[0] = True
            if tbl_elem is not None:
                elements.append(tbl_elem)
            continue

        if _is_warning_container(child):
            text = normalize_extracted_text(child.get_text(" ", strip=True))
            if text:
                elements.append(
                    RawExtractedElement(
                        kind="warning",
                        text=text,
                        source_location=loc,
                        severity_hint="warning",
                        structural_metadata={"tag": tag_name, "class": " ".join(child.get("class") or [])},
                    )
                )
            continue

        if "dfe-curated-link__content" in (child.get("class") or []):
            title_el = child.select_one(".dfe-curated-link__title")
            desc_el = child.select_one(".dfe-curated-link__desc")
            card_title = normalize_extracted_text(title_el.get_text(" ", strip=True)) if title_el else ""
            card_desc = normalize_extracted_text(desc_el.get_text(" ", strip=True)) if desc_el else ""
            combined_card = f"{card_title}: {card_desc}".strip(": ")
            if combined_card:
                elements.append(
                    RawExtractedElement(
                        kind="paragraph",
                        text=combined_card,
                        source_location=loc,
                        structural_metadata={"tag": tag_name, "class": "dfe-curated-link__content"},
                    )
                )
            continue

        if _is_note_container(child):
            # Preserve headings inside NHS do/dont lists while marking caution text
            if child.find(["ul", "ol", "h2", "h3"]):
                _walk_dom(
                    child,
                    elements,
                    counter=counter,
                    complex_table_seen=complex_table_seen,
                    ignore_h1_text=ignore_h1_text,
                )
            else:
                text = normalize_extracted_text(child.get_text(" ", strip=True))
                if text:
                    kind = "warning" if contains_warning_cue(text) else "note"
                    elements.append(
                        RawExtractedElement(
                            kind=kind,
                            text=text,
                            source_location=loc,
                            severity_hint="note",
                            structural_metadata={"tag": tag_name, "class": " ".join(child.get("class") or [])},
                        )
                    )
            continue

        _walk_dom(
            child,
            elements,
            counter=counter,
            complex_table_seen=complex_table_seen,
            ignore_h1_text=ignore_h1_text,
        )


def _extract_references_block(
    soup: BeautifulSoup,
    rule: HtmlSourceRule,
    elements: list[RawExtractedElement],
    counter: list[int],
    seen_node_ids: set[int],
) -> None:
    """Extract preserved medical reference sections once cleanly, then mark consumed."""
    for sel in rule.reference_selectors:
        for ref_node in soup.select(sel):
            if id(ref_node) in seen_node_ids:
                continue
            seen_node_ids.add(id(ref_node))
            idx = counter[0]
            counter[0] += 1
            for item in ref_node.find_all(["p", "li"]):
                txt = normalize_extracted_text(item.get_text(" ", strip=True))
                if not txt:
                    continue
                if txt.lower() in ("references", "reference"):
                    continue
                cit = None
                if txt.startswith("[") and "]" in txt[:8]:
                    cit = txt[1 : txt.index("]")].strip()
                elements.append(
                    RawExtractedElement(
                        kind="reference",
                        text=txt,
                        source_location=_node_locator(ref_node, idx),
                        citation_index=cit,
                        structural_metadata={"selector": sel},
                    )
                )


def _extract_note_selectors(
    soup: BeautifulSoup,
    rule: HtmlSourceRule,
    elements: list[RawExtractedElement],
    counter: list[int],
    seen_node_ids: set[int],
) -> None:
    """Extract preserved publication review dates, disclaimers, and content sources once."""
    for sel in (*rule.subtitle_selectors, *rule.note_selectors):
        for node in soup.select(sel):
            if id(node) in seen_node_ids:
                continue
            seen_node_ids.add(id(node))
            txt = normalize_extracted_text(node.get_text(" ", strip=True))
            if not txt:
                continue
            idx = counter[0]
            counter[0] += 1
            elements.append(
                RawExtractedElement(
                    kind="note",
                    text=txt,
                    source_location=f"html:{sel}",
                    severity_hint="provenance_note",
                    structural_metadata={"selector": sel, "note_index": idx},
                )
            )


def extract_html_content(
    html_text: str,
    *,
    source_id: str,
    organization_id: str = "generic",
    fallback_title: str | None = None,
    raw_size_bytes: int | None = None,
    max_content_blocks: int = MAX_CONTENT_BLOCKS,
    max_extracted_chars: int = MAX_EXTRACTED_CHARS,
    timeout_seconds: float | None = None,
) -> HtmlExtractionOutput:
    """
    Parse HTML text cleanly in memory into ordered structured medical blocks.

    Never executes JavaScript or fetches remote resources.
    """
    start = time.monotonic()
    if not isinstance(html_text, str) or not html_text.strip():
        raise HtmlExtractionError("HTML content is empty.")

    effective_bytes = (
        raw_size_bytes if raw_size_bytes is not None else len(html_text.encode("utf-8"))
    )

    soup = BeautifulSoup(html_text, "html.parser")
    rule = ORG_HTML_RULES.get(organization_id, ORG_HTML_RULES["generic"])

    # Capture title, subtitle, preserved notes, and references BEFORE noise removal
    # in case any note/reference container matches a global selector like aside.
    extracted_title: str | None = None
    title_loc = "html:title"
    for sel in rule.title_selectors:
        node = soup.select_one(sel)
        if node is not None:
            candidate_title = normalize_extracted_text(node.get_text(" ", strip=True))
            if candidate_title:
                extracted_title = candidate_title
                title_loc = f"html:{sel}"
                break

    if not extracted_title and fallback_title:
        extracted_title = normalize_extracted_text(fallback_title) or None

    elements: list[RawExtractedElement] = []
    counter = [0]
    complex_table_seen = [False]
    warnings: list[str] = []
    consumed_special_ids: set[int] = set()

    pre_notes: list[RawExtractedElement] = []
    _extract_note_selectors(soup, rule, pre_notes, counter, consumed_special_ids)

    pre_refs: list[RawExtractedElement] = []
    _extract_references_block(soup, rule, pre_refs, counter, consumed_special_ids)

    # Locate target main containers before global removal decomposes non-article chrome
    selected_containers: list[Tag] = []
    matched_selectors: list[str] = []
    for sel in rule.container_selectors:
        found = soup.select(sel)
        if found:
            for item in found:
                if item not in selected_containers:
                    selected_containers.append(item)
            matched_selectors.append(sel)
            # For rule sets with primary + fallback container selectors (NIDDK/NHS/generic),
            # stop after first match unless multi-part CDC rule needs top summary + center body.
            if organization_id != "cdc":
                break

    if not selected_containers:
        container_text_preview = ""
        if _detect_js_shell(soup, container_text_preview):
            raise HtmlExtractionError(
                "JavaScript-dependent shell detected without readable main medical content."
            )
        raise HtmlExtractionError(
            f"Could not identify main medical content container for organization '{organization_id}'."
        )

    for node in selected_containers:
        for comment in node.find_all(string=lambda s: isinstance(s, Comment)):
            comment.extract()
        for sel in (*_GLOBAL_REMOVE_SELECTORS, *rule.remove_selectors, *rule.reference_selectors):
            for bad in node.select(sel):
                bad.decompose()
        if rule.strip_in_page_toc:
            _strip_niddk_in_page_toc(node)
            for lang_ul in node.select("div.dk-box-content ul"):
                if normalize_extracted_text(lang_ul.get_text(" ", strip=True)).lower() in ("spanish", "español", "english"):
                    lang_ul.decompose()

    # Check if container primarily represents a hub/curated-link landing layout
    is_hub_layout = any(
        c.select_one(".dfe-links-layout--featured, .dk-flex-table") is not None
        or any(cls in (c.get("class") or ()) for cls in ("dfe-links-layout--featured",))
        for c in selected_containers
    )

    combined_text = " ".join(
        normalize_extracted_text(c.get_text(" ", strip=True)) for c in selected_containers
    ).strip()

    if _detect_js_shell(soup, combined_text):
        raise HtmlExtractionError(
            "Main content container is an empty or JavaScript-dependent shell."
        )

    if not combined_text:
        raise HtmlExtractionError("Extracted main article container contains no text.")

    # Compute external/link density heuristic to detect navigation hubs
    link_text_len = sum(
        len(normalize_extracted_text(a.get_text(" ", strip=True)))
        for c in selected_containers
        for a in c.find_all("a")
    )
    external_link_ratio = (
        round(link_text_len / max(1, len(combined_text)), 4)
        if combined_text
        else 0.0
    )

    if pre_notes and organization_id in ("medlineplus", "who"):
        # Prepend alias/date notes at top for MedlinePlus/WHO
        elements.extend(pre_notes)
        pre_notes = []

    for container in selected_containers:
        if timeout_seconds is not None and (time.monotonic() - start) > timeout_seconds:
            raise HtmlExtractionError(
                f"HTML parsing exceeded timeout limit ({timeout_seconds}s)."
            )
        _walk_dom(
            container,
            elements,
            counter=counter,
            complex_table_seen=complex_table_seen,
            ignore_h1_text=extracted_title,
        )

    # Append trailing notes/disclaimers/review dates and references
    elements.extend(pre_notes)
    elements.extend(pre_refs)

    if complex_table_seen[0]:
        warnings.append(
            "HTML table with rowspan/colspan, nested table, or uneven column structure detected; technical review recommended."
        )
    if is_hub_layout or (external_link_ratio > 0.45 and len(combined_text) < 3500):
        warnings.append(
            f"Hub/navigation-summary layout detected (link_ratio={external_link_ratio:.2f}); "
            "linked sub-articles may contain deeper clinical details."
        )

    try:
        blocks = build_structured_blocks(
            source_id=source_id,
            document_title=extracted_title,
            elements=elements,
            title_source_location=title_loc,
            max_content_blocks=max_content_blocks,
            max_extracted_chars=max_extracted_chars,
        )
    except ContentLimitError as error:
        raise HtmlExtractionError(str(error)) from None

    duration = time.monotonic() - start
    return HtmlExtractionOutput(
        extracted_title=extracted_title,
        content_blocks=blocks,
        warnings=tuple(warnings),
        selector_used=" + ".join(matched_selectors),
        raw_size_bytes=effective_bytes,
        duration_seconds=duration,
        has_complex_table=complex_table_seen[0],
        external_link_ratio=external_link_ratio,
    )


def extract_html_file(
    file_path: Path,
    *,
    source_id: str,
    organization_id: str = "generic",
    fallback_title: str | None = None,
    max_input_file_bytes: int = MAX_INPUT_FILE_BYTES,
    max_content_blocks: int = MAX_CONTENT_BLOCKS,
    max_extracted_chars: int = MAX_EXTRACTED_CHARS,
    timeout_seconds: float | None = None,
) -> HtmlExtractionOutput:
    """Safely read and extract structured medical blocks from a local HTML file."""
    if not file_path.is_file():
        raise HtmlExtractionError(f"HTML file does not exist: {file_path}")

    size = file_path.stat().st_size
    if size <= 0:
        raise HtmlExtractionError("HTML file is empty.")
    if size > max_input_file_bytes:
        raise HtmlExtractionError(
            f"HTML file size ({size} bytes) exceeds limit ({max_input_file_bytes} bytes)."
        )

    raw_bytes = file_path.read_bytes()
    if b"\x00" in raw_bytes:
        raise HtmlExtractionError("Binary null bytes detected in HTML file.")

    try:
        html_text = raw_bytes.decode("utf-8", errors="strict")
    except UnicodeDecodeError as error:
        raise HtmlExtractionError(f"Invalid UTF-8 encoding in HTML file: {error}") from None

    return extract_html_content(
        html_text,
        source_id=source_id,
        organization_id=organization_id,
        fallback_title=fallback_title,
        raw_size_bytes=size,
        max_content_blocks=max_content_blocks,
        max_extracted_chars=max_extracted_chars,
        timeout_seconds=timeout_seconds,
    )
