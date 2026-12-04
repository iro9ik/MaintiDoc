"""Multimodal ingestion and PGVector storage package for MaintiDoc."""

from src.ingestion.image_processor import (
    ProcessedImage,
    describe_image,
    embed_image,
    embed_text_clip,
    process_images,
)
from src.ingestion.pdf_parser import ExtractedImage, ParsedChunk, parse_pdf
from src.ingestion.vector_store import (
    DatabaseUnavailableError,
    MaintiDocVectorStore,
    OllamaUnavailableError,
    ServiceUnavailableError,
    classify_service_error,
)

__all__ = [
    "DatabaseUnavailableError",
    "ExtractedImage",
    "MaintiDocVectorStore",
    "OllamaUnavailableError",
    "ParsedChunk",
    "ProcessedImage",
    "ServiceUnavailableError",
    "classify_service_error",
    "describe_image",
    "embed_image",
    "embed_text_clip",
    "parse_pdf",
    "process_images",
]
