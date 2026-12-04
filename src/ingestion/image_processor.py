"""CLIP embeddings and contextual descriptions for extracted PDF images."""

from __future__ import annotations

import base64
import json
import logging
import os
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable

import open_clip
import torch
from PIL import Image

from src.config import (
    CLIP_MODEL_NAME,
    CLIP_PRETRAINED,
    MAX_IMAGE_UPLOAD_BYTES,
    OLLAMA_BASE_URL,
    OLLAMA_VLM_MODEL,
)
from src.ingestion.pdf_parser import ExtractedImage

_logger = logging.getLogger(__name__)


@dataclass
class ProcessedImage:
    """Represents an extracted image enriched with description and CLIP vector."""

    doc_name: str
    page_number: int
    image_filename: str
    image_path: Path
    description: str
    clip_embedding: list[float]
    metadata: dict[str, Any] = field(default_factory=dict)


@lru_cache(maxsize=1)
def _get_clip_components() -> tuple[Any, Any, Any, str]:
    """Load and cache the open_clip model, image preprocessor, tokenizer, and device."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, _, preprocess = open_clip.create_model_and_transforms(
        CLIP_MODEL_NAME,
        pretrained=CLIP_PRETRAINED,
    )
    model = model.to(device).eval()
    tokenizer = open_clip.get_tokenizer(CLIP_MODEL_NAME)
    return model, preprocess, tokenizer, device


def embed_image(image_path: Path | str) -> list[float]:
    """Compute a 512-dimensional L2-normalized CLIP embedding for an image file."""
    path = Path(image_path)
    if not path.is_file():
        raise FileNotFoundError(f"Image file not found: {path}")
    if path.stat().st_size > MAX_IMAGE_UPLOAD_BYTES:
        raise ValueError(
            f"Image file exceeds maximum allowed size of {MAX_IMAGE_UPLOAD_BYTES} bytes: {path.name}"
        )

    model, preprocess, _, device = _get_clip_components()
    with Image.open(path) as img:
        tensor = preprocess(img.convert("RGB")).unsqueeze(0).to(device)

    with torch.inference_mode():
        features = model.encode_image(tensor)
        features = features / features.norm(dim=-1, keepdim=True).clamp(min=1e-12)

    return features[0].cpu().tolist()


def embed_text_clip(text: str) -> list[float]:
    """Compute a 512-dimensional L2-normalized CLIP embedding for a text query."""
    model, _, tokenizer, device = _get_clip_components()
    tokens = tokenizer([text]).to(device)

    with torch.inference_mode():
        features = model.encode_text(tokens)
        features = features / features.norm(dim=-1, keepdim=True).clamp(min=1e-12)

    return features[0].cpu().tolist()


def _describe_with_ollama_vlm(
    image_path: Path,
    context_hint: str,
    vlm_model: str,
    base_url: str,
) -> str | None:
    """Optionally query an Ollama vision-language model to describe an image."""
    parsed = urllib.parse.urlparse(base_url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        _logger.warning("Rejected invalid Ollama VLM base URL scheme: %s", base_url)
        return None
    try:
        if image_path.stat().st_size > MAX_IMAGE_UPLOAD_BYTES:
            _logger.warning("Skipping VLM description for oversized image: %s", image_path.name)
            return None
        image_b64 = base64.b64encode(image_path.read_bytes()).decode("ascii")
        prompt = (
            "Describe this technical diagram or image concisely for maintenance documentation retrieval. "
            "Include visible labels, components, and structure.\n"
            f"Page context: {context_hint[:600]}"
        )
        payload = json.dumps(
            {
                "model": vlm_model,
                "prompt": prompt,
                "images": [image_b64],
                "stream": False,
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{base_url.rstrip('/')}/api/generate",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=45) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        text = str(body.get("response", "")).strip()
        return text or None
    except (OSError, urllib.error.URLError, ValueError):
        return None


def describe_image(image: ExtractedImage) -> str:
    """Generate a searchable text description from PDF captions, surrounding text, and optional VLM."""
    parts: list[str] = [
        f"Image {image.image_filename} from {image.doc_name} (page {image.page_number})."
    ]
    if image.caption.strip():
        parts.append(f"Captions: {image.caption.strip()}")

    surrounding = " ".join(image.surrounding_text.split())
    if surrounding:
        parts.append(f"Page context: {surrounding[:800]}")

    vlm_model = os.getenv("OLLAMA_VLM_MODEL", OLLAMA_VLM_MODEL).strip()
    if vlm_model and image.image_path.is_file():
        vlm_desc = _describe_with_ollama_vlm(
            image.image_path,
            context_hint=f"{image.caption} {surrounding}".strip(),
            vlm_model=vlm_model,
            base_url=os.getenv("OLLAMA_BASE_URL", OLLAMA_BASE_URL),
        )
        if vlm_desc:
            parts.append(f"Visual description: {vlm_desc}")

    return " ".join(parts)


def process_images(
    images: list[ExtractedImage],
    *,
    embed_clip_image_fn: Callable[[Path | str], list[float]] | None = None,
    progress_callback: Callable[[str, int, int], None] | None = None,
) -> list[ProcessedImage]:
    """Generate searchable descriptions and CLIP embeddings for extracted PDF images."""
    embed_fn = embed_clip_image_fn or embed_image
    total = len(images)
    if progress_callback is not None:
        progress_callback("images", 0, total)

    processed: list[ProcessedImage] = []
    for idx, image in enumerate(images, start=1):
        description = describe_image(image)
        clip_embedding = [float(x) for x in embed_fn(image.image_path)]
        meta = dict(image.metadata)
        meta.update(
            {
                "image_index": image.image_index,
                "width": image.width,
                "height": image.height,
                "caption": image.caption,
            }
        )
        processed.append(
            ProcessedImage(
                doc_name=image.doc_name,
                page_number=image.page_number,
                image_filename=image.image_filename,
                image_path=image.image_path,
                description=description,
                clip_embedding=clip_embedding,
                metadata=meta,
            )
        )
        if progress_callback is not None:
            progress_callback("images", idx, total)
    return processed
