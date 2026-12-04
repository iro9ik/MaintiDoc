"""End-to-end verification tests for MaintiDoc Etape 1 multimodal RAG."""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path

import psycopg
import pytest

from src.agent import ask_maintidoc
from src.agent.rag_agent import build_maintidoc_llm
from src.config import (
    DATABASE_URL,
    EXTRACTED_IMAGES_DIR,
    OLLAMA_BASE_URL,
    OLLAMA_EMBED_MODEL,
    OLLAMA_LLM_MODEL,
    RAW_PDFS_DIR,
)
from src.ingestion import MaintiDocVectorStore

SAMPLE_PDF = RAW_PDFS_DIR / "Attention_is_all_you_need.pdf"


def _fetch_ollama_models() -> set[str]:
    with urllib.request.urlopen(f"{OLLAMA_BASE_URL.rstrip('/')}/api/tags", timeout=5) as resp:
        assert resp.status == 200
        payload = json.loads(resp.read().decode("utf-8"))
    return {m["name"] for m in payload.get("models", [])}


def test_e2e_infra_and_real_pdf_ingestion() -> None:
    """Verify PGVector health, Ollama models, and real PDF ingestion into PGVector."""
    assert SAMPLE_PDF.is_file(), f"Missing sample PDF at {SAMPLE_PDF}"

    with psycopg.connect(DATABASE_URL, connect_timeout=5) as conn:
        row = conn.execute("SELECT 1").fetchone()
        assert row == (1,)
        ext = conn.execute("SELECT extname FROM pg_extension WHERE extname = 'vector'").fetchone()
        assert ext == ("vector",)

    models = _fetch_ollama_models()
    assert OLLAMA_EMBED_MODEL in models, f"{OLLAMA_EMBED_MODEL} missing from Ollama: {models}"
    assert OLLAMA_LLM_MODEL in models, f"{OLLAMA_LLM_MODEL} missing from Ollama: {models}"

    store = MaintiDocVectorStore()
    store.init_schema()
    stats = store.ingest_pdf(SAMPLE_PDF, output_images_dir=EXTRACTED_IMAGES_DIR, replace_existing=True)

    assert stats["doc_name"] == SAMPLE_PDF.name
    assert stats["text_chunks"] > 10
    assert stats["table_chunks"] >= 1
    assert stats["images"] >= 1
    for img_path_str in stats["image_paths"]:
        assert Path(img_path_str).is_file()

    indexed = store.list_indexed_documents()
    doc_rows = [d for d in indexed if d["doc_name"] == SAMPLE_PDF.name]
    assert len(doc_rows) == 1
    assert doc_rows[0]["text_chunks"] == stats["text_chunks"]
    assert doc_rows[0]["table_chunks"] == stats["table_chunks"]
    assert doc_rows[0]["image_count"] == stats["images"]


def test_e2e_multimodal_retrieval_text_table_and_clip() -> None:
    """Verify real text+table retrieval, CLIP text-to-image, and CLIP photo-to-image search."""
    store = MaintiDocVectorStore()

    text_hits = store.search_text_and_tables("Scaled Dot-Product Attention encoder decoder layers", top_k=5)
    assert len(text_hits) > 0
    assert all(hit["doc_name"] == SAMPLE_PDF.name for hit in text_hits)
    assert all(hit["page_number"] >= 1 for hit in text_hits)
    assert any(hit["content_type"] == "text" for hit in text_hits)

    table_hits = store.search_text_and_tables("BLEU EN-DE EN-FR Training Cost FLOPs table", top_k=5)
    assert len(table_hits) > 0
    assert any(hit["content_type"] == "table" for hit in table_hits), (
        f"Expected at least one table hit, got {[h['content_type'] for h in table_hits]}"
    )

    img_text_hits = store.search_images_by_text("Transformer model architecture diagram", top_k=3)
    assert len(img_text_hits) > 0
    top_img_path = Path(img_text_hits[0]["image_path"])
    assert top_img_path.is_file()

    photo_hits = store.search_images_by_photo(top_img_path, top_k=3)
    assert len(photo_hits) > 0
    assert Path(photo_hits[0]["image_path"]).name == top_img_path.name
    assert photo_hits[0]["score"] == pytest.approx(1.0, abs=1e-3)


def test_e2e_agent_grounded_text_and_table_query() -> None:
    """Verify deterministic (temperature=0) LangChain agent grounds answer in retrieved table/text."""
    llm = build_maintidoc_llm()
    assert llm.temperature == 0

    result = ask_maintidoc(
        "According to Attention_is_all_you_need.pdf, what is the EN-DE BLEU score of the Transformer (big) model?"
    )

    assert "search_text_and_tables" in result["tool_calls"]
    assert len(result["sources"]) > 0
    assert any(src["doc_name"] == SAMPLE_PDF.name and src["page_number"] >= 1 for src in result["sources"])

    answer = result["answer"]
    assert "28.4" in answer, f"Expected grounded BLEU score 28.4 in answer, got:\n{answer}"
    assert "Attention_is_all_you_need.pdf" in answer or "page" in answer.lower() or "p." in answer.lower()
    lowered = answer.lower()
    assert "read-only" in lowered or "lecture seule" in lowered
    assert "technician" in lowered or "technicien" in lowered


def test_e2e_agent_photo_query_and_out_of_context_refusal() -> None:
    """Verify real CLIP photo matching via agent and strict refusal on out-of-context queries."""
    store = MaintiDocVectorStore()
    img_hits = store.search_images_by_text("Transformer model architecture", top_k=1)
    assert len(img_hits) == 1
    query_img = Path(img_hits[0]["image_path"])
    assert query_img.is_file()

    photo_result = ask_maintidoc(
        "Which figure in the indexed PDF matches this uploaded diagram?",
        uploaded_image_path=str(query_img),
    )

    assert "match_uploaded_photo" in photo_result["tool_calls"]
    assert len(photo_result["retrieved_images"]) >= 1
    assert any(Path(img["image_path"]).is_file() for img in photo_result["retrieved_images"])
    assert "technician" in photo_result["answer"].lower() or "technicien" in photo_result["answer"].lower()

    refusal_result = ask_maintidoc(
        "What is the exact hydraulic oil pressure in bar for the XYZ-9000 turbine?"
    )
    assert len(refusal_result["tool_calls"]) >= 1
    refusal_lower = refusal_result["answer"].lower()
    assert any(
        phrase in refusal_lower
        for phrase in (
            "not",
            "no ",
            "aucun",
            "pas ",
            "n'est pas",
            "unavailable",
            "insufficient",
            "does not contain",
            "ne contient pas",
        )
    ), f"Expected clear out-of-context refusal, got:\n{refusal_result['answer']}"
    assert "read-only" in refusal_lower or "lecture seule" in refusal_lower
