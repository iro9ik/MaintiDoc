"""PDF parsing with LlamaIndex Document/Node chunking and PyMuPDF table/image extraction."""

from __future__ import annotations

import io
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import pymupdf as fitz
from llama_index.core import Document
from llama_index.core.node_parser import SentenceSplitter
from PIL import Image

from src.config import EXTRACTED_IMAGES_DIR

_CAPTION_PATTERN = re.compile(
    r"^(?:Figure|Fig\.?|Table|Tableau|Schéma|Diagram)\s*\d+[^\n]*",
    re.IGNORECASE | re.MULTILINE,
)

_MIN_IMAGE_DIM = 16
_MAX_IMAGE_PIXELS = 40_000_000
_logger = logging.getLogger(__name__)


@dataclass
class ParsedChunk:
    """Represents an extracted plain-text or markdown-table chunk from a PDF."""

    doc_name: str
    page_number: int
    content_type: str  # "text" or "table"
    content: str
    chunk_index: int
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class ExtractedImage:
    """Represents an embedded image extracted from a PDF page."""

    doc_name: str
    page_number: int
    image_index: int
    image_filename: str
    image_path: Path
    width: int = 0
    height: int = 0
    surrounding_text: str = ""
    caption: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


def _clean_cell(cell: Any) -> str:
    """Normalize whitespace inside a table cell."""
    if cell is None:
        return ""
    return " ".join(str(cell).split()).replace("|", "\\|")


def _rows_to_markdown(rows: list[list[Any]]) -> str | None:
    """Format extracted table rows as GitHub-flavored Markdown, filtering trivial tables."""
    cleaned_rows = [[_clean_cell(cell) for cell in row] for row in rows]
    non_empty_rows = [row for row in cleaned_rows if any(cell for cell in row)]
    if len(non_empty_rows) < 2:
        return None

    max_cols = max(len(row) for row in non_empty_rows)
    if max_cols < 2:
        return None

    normalized = [row + [""] * (max_cols - len(row)) for row in non_empty_rows]
    # Guard against diagram boxes falsely detected as tables with almost no text
    non_empty_cells = sum(1 for row in normalized for cell in row if cell)
    if non_empty_cells < 4:
        return None

    header = "| " + " | ".join(normalized[0]) + " |"
    separator = "| " + " | ".join("---" for _ in range(max_cols)) + " |"
    body = ["| " + " | ".join(row) + " |" for row in normalized[1:]]
    return "\n".join([header, separator, *body])


def _bbox_overlaps(
    bbox_a: tuple[float, float, float, float],
    bbox_b: tuple[float, float, float, float],
    tolerance: float = 2.0,
) -> bool:
    """Return True if two axis-aligned bounding boxes overlap within tolerance."""
    ax0, ay0, ax1, ay1 = bbox_a
    bx0, by0, bx1, by1 = bbox_b
    return not (
        ax1 < bx0 - tolerance
        or ax0 > bx1 + tolerance
        or ay1 < by0 - tolerance
        or ay0 > by1 + tolerance
    )


def _extract_tables_and_clean_text(page: fitz.Page) -> tuple[list[dict[str, Any]], str]:
    """Extract markdown tables and non-table plain text from a single PDF page."""
    tables_data: list[dict[str, Any]] = []
    table_bboxes: list[tuple[float, float, float, float]] = []

    try:
        finder = page.find_tables()
        detected = getattr(finder, "tables", []) or []
    except Exception as exc:
        _logger.debug("Table detection skipped on page: %s", exc)
        detected = []

    for tbl in detected:
        try:
            rows = tbl.extract()
        except Exception as exc:
            _logger.debug("Table extraction failed on page: %s", exc)
            continue
        markdown = _rows_to_markdown(rows)
        if markdown:
            bbox = tuple(float(v) for v in tbl.bbox)
            table_bboxes.append(bbox)
            tables_data.append(
                {
                    "markdown": markdown,
                    "bbox": list(bbox),
                    "row_count": len(rows),
                }
            )

    if not table_bboxes:
        return tables_data, page.get_text("text", sort=True).strip()

    kept_blocks: list[str] = []
    for block in page.get_text("blocks", sort=True):
        # block = (x0, y0, x1, y1, text, block_no, block_type); block_type 0 = text
        if len(block) < 7 or block[6] != 0:
            continue
        block_bbox = (float(block[0]), float(block[1]), float(block[2]), float(block[3]))
        if any(_bbox_overlaps(block_bbox, tb) for tb in table_bboxes):
            continue
        text = str(block[4]).strip()
        if text:
            kept_blocks.append(text)

    return tables_data, "\n\n".join(kept_blocks).strip()


def _load_llamaindex_page_documents(
    pdf_path: Path,
    clean_text_by_page: dict[int, str],
    doc_meta: dict[str, Any] | None = None,
    total_pages: int | None = None,
) -> list[Document]:
    """Build per-page LlamaIndex Documents aligned with table-free text and PyMuPDF metadata."""
    reader_meta_by_page: dict[int, dict[str, Any]] = {}
    if doc_meta is None or total_pages is None:
        try:
            with fitz.open(pdf_path) as doc:
                doc_meta = {
                    str(k): v
                    for k, v in (doc.metadata or {}).items()
                    if v is not None
                }
                total_pages = len(doc)
        except Exception as exc:
            _logger.warning("Failed to read PDF metadata for %s: %s", pdf_path.name, exc)
            doc_meta = None
            total_pages = None

    if doc_meta is not None and total_pages is not None:
        for page_num in sorted(clean_text_by_page):
            page_meta = dict(doc_meta)
            page_meta.update(
                {
                    "total_pages": total_pages,
                    "file_path": str(pdf_path),
                    "source": str(page_num),
                }
            )
            reader_meta_by_page[page_num] = page_meta

    documents: list[Document] = []
    for page_num in sorted(clean_text_by_page):
        text = clean_text_by_page[page_num]
        if not text.strip():
            continue
        meta = dict(reader_meta_by_page.get(page_num, {}))
        meta.update(
            {
                "doc_name": pdf_path.name,
                "page_number": page_num,
                "content_type": "text",
            }
        )
        documents.append(Document(text=text, metadata=meta))

    return documents


def _extract_captions(page_text: str) -> str:
    """Extract figure/table captions present on a page for image context."""
    matches = [m.group(0).strip() for m in _CAPTION_PATTERN.finditer(page_text)]
    return " | ".join(dict.fromkeys(matches))


def _within_image_bounds(width: int, height: int) -> bool:
    return (
        width >= _MIN_IMAGE_DIM
        and height >= _MIN_IMAGE_DIM
        and width * height <= _MAX_IMAGE_PIXELS
    )


def _save_image_as_png(doc: fitz.Document, image_info: tuple[Any, ...], out_path: Path) -> tuple[int, int] | None:
    """Decode an embedded PDF image xref and persist it as an RGB PNG file."""
    xref = int(image_info[0])
    smask = int(image_info[1]) if len(image_info) > 1 and image_info[1] else 0

    try:
        if smask > 0:
            base_pix = fitz.Pixmap(doc, xref)
            mask_pix = fitz.Pixmap(doc, smask)
            pix = fitz.Pixmap(base_pix, mask_pix)
            if not _within_image_bounds(pix.width, pix.height):
                if pix.width * pix.height > _MAX_IMAGE_PIXELS:
                    _logger.warning("Skipping oversized PDF image xref=%s (%sx%s)", xref, pix.width, pix.height)
                return None
            if pix.n - pix.alpha > 3:
                pix = fitz.Pixmap(fitz.csRGB, pix)
            pix.save(str(out_path))
            return pix.width, pix.height

        extracted = doc.extract_image(xref)
        if extracted and extracted.get("image"):
            with Image.open(io.BytesIO(extracted["image"])) as pil_img:
                width, height = pil_img.size
                if not _within_image_bounds(width, height):
                    if width * height > _MAX_IMAGE_PIXELS:
                        _logger.warning("Skipping oversized PDF image xref=%s (%sx%s)", xref, width, height)
                    return None
                pil_img.convert("RGB").save(out_path, format="PNG")
                return width, height
    except Exception as exc:
        out_path.unlink(missing_ok=True)
        _logger.debug("Primary image extraction failed for xref=%s: %s", xref, exc)

    # Fallback via PyMuPDF Pixmap
    try:
        pix = fitz.Pixmap(doc, xref)
        if not _within_image_bounds(pix.width, pix.height):
            if pix.width * pix.height > _MAX_IMAGE_PIXELS:
                _logger.warning("Skipping oversized PDF pixmap xref=%s (%sx%s)", xref, pix.width, pix.height)
            return None
        if pix.n - pix.alpha > 3:
            pix = fitz.Pixmap(fitz.csRGB, pix)
        pix.save(str(out_path))
        return pix.width, pix.height
    except Exception as exc:
        out_path.unlink(missing_ok=True)
        _logger.warning("Image extraction failed for xref=%s: %s", xref, exc)
        return None


def parse_pdf(
    pdf_path: Path | str,
    output_images_dir: Path = EXTRACTED_IMAGES_DIR,
    chunk_size: int = 512,
    chunk_overlap: int = 64,
    progress_callback: Callable[[str, int, int], None] | None = None,
) -> tuple[list[ParsedChunk], list[ExtractedImage]]:
    """Parse a PDF into plain-text chunks, markdown table chunks, and extracted PNG images."""
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size <= 0:
        raise ValueError(f"chunk_size must be a positive integer, got {chunk_size!r}")
    if (
        isinstance(chunk_overlap, bool)
        or not isinstance(chunk_overlap, int)
        or chunk_overlap < 0
        or chunk_overlap >= chunk_size
    ):
        raise ValueError(f"chunk_overlap must satisfy 0 <= chunk_overlap < chunk_size, got {chunk_overlap!r}")

    pdf_path = Path(pdf_path)
    if not pdf_path.is_file():
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")

    chunks: list[ParsedChunk] = []
    extracted_images: list[ExtractedImage] = []
    clean_text_by_page: dict[int, str] = {}
    doc_meta: dict[str, Any] = {}
    total_pages = 0

    with fitz.open(pdf_path) as doc:
        if doc.needs_pass:
            raise ValueError(f"PDF is encrypted or password-protected: {pdf_path.name}")

        stem = pdf_path.stem
        if not stem or stem in (".", "..") or any(bad in stem for bad in ("/", "\\", "\x00")):
            raise ValueError(f"Invalid PDF filename stem: {pdf_path.name!r}")
        images_root = Path(output_images_dir).resolve()
        doc_images_dir = (images_root / stem).resolve()
        if not doc_images_dir.is_relative_to(images_root) or doc_images_dir == images_root:
            raise ValueError(f"Image output directory escapes root: {doc_images_dir}")

        doc_images_dir.mkdir(parents=True, exist_ok=True)
        for stale_img in doc_images_dir.glob("page_*_img_*.png"):
            if stale_img.is_file() and not stale_img.is_symlink():
                stale_img.unlink(missing_ok=True)

        doc_meta = {
            str(k): v
            for k, v in (doc.metadata or {}).items()
            if v is not None
        }
        total_pages = len(doc)
        if progress_callback is not None:
            progress_callback("parsing", 0, total_pages)

        for page_num, page in enumerate(doc, start=1):
            full_page_text = page.get_text("text", sort=True).strip()
            tables_data, clean_text = _extract_tables_and_clean_text(page)
            clean_text_by_page[page_num] = clean_text

            for table_idx, tbl in enumerate(tables_data, start=1):
                chunks.append(
                    ParsedChunk(
                        doc_name=pdf_path.name,
                        page_number=page_num,
                        content_type="table",
                        content=tbl["markdown"],
                        chunk_index=table_idx - 1,
                        metadata={
                            "table_index": table_idx,
                            "row_count": tbl["row_count"],
                            "bbox": tbl["bbox"],
                        },
                    )
                )

            seen_xrefs: set[int] = set()
            img_counter = 0
            captions = _extract_captions(full_page_text)
            surrounding_excerpt = full_page_text[:1500]

            for image_info in page.get_images(full=True):
                xref = int(image_info[0])
                if xref in seen_xrefs:
                    continue
                seen_xrefs.add(xref)

                next_index = img_counter + 1
                image_filename = f"page_{page_num}_img_{next_index}.png"
                image_path = doc_images_dir / image_filename
                dims = _save_image_as_png(doc, image_info, image_path)
                if dims is None:
                    continue

                img_counter = next_index
                width, height = dims
                extracted_images.append(
                    ExtractedImage(
                        doc_name=pdf_path.name,
                        page_number=page_num,
                        image_index=img_counter,
                        image_filename=image_filename,
                        image_path=image_path,
                        width=width,
                        height=height,
                        surrounding_text=surrounding_excerpt,
                        caption=captions,
                        metadata={
                            "xref": xref,
                            "width": width,
                            "height": height,
                            "caption": captions,
                        },
                    )
                )

            if progress_callback is not None:
                progress_callback("parsing", page_num, total_pages)

    llama_docs = _load_llamaindex_page_documents(
        pdf_path,
        clean_text_by_page,
        doc_meta=doc_meta,
        total_pages=total_pages,
    )
    splitter = SentenceSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    nodes = splitter.get_nodes_from_documents(llama_docs)

    per_page_chunk_idx: dict[int, int] = {}
    text_chunks: list[ParsedChunk] = []
    for node in nodes:
        node_text = node.get_content().strip()
        if not node_text:
            continue
        meta = dict(node.metadata or {})
        page_num = int(meta.get("page_number", 1))
        idx = per_page_chunk_idx.get(page_num, 0)
        per_page_chunk_idx[page_num] = idx + 1
        meta["node_id"] = node.node_id
        text_chunks.append(
            ParsedChunk(
                doc_name=pdf_path.name,
                page_number=page_num,
                content_type="text",
                content=node_text,
                chunk_index=idx,
                metadata=meta,
            )
        )

    all_chunks = text_chunks + chunks
    all_chunks.sort(key=lambda c: (c.page_number, 0 if c.content_type == "text" else 1, c.chunk_index))
    return all_chunks, extracted_images
