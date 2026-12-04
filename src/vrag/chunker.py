"""Document chunking strategies for Condition A (fixed window) and Condition B (semantic)."""

from __future__ import annotations

import functools
import math
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

from vrag.models import Chunk, PDFPage

EmbedderFn = Callable[[list[str]], list[list[float]]]

_PAGE_NUMBER_RE = re.compile(r"^\s*(?:page\s*)?\d+\s*$", re.IGNORECASE)

# --- Cached NLP, Tokenizer & Embedding Singletons ---


@functools.lru_cache(maxsize=1)
def get_cached_bge_model(cls: Any) -> Any:
    """Cache BAAI/bge-small-en-v1.5 singleton on CPU per Table 4 & PRINCIPLES.md."""
    return cls("BAAI/bge-small-en-v1.5", device="cpu")


@functools.lru_cache(maxsize=1)
def _get_cached_tiktoken_encoding() -> Any | None:
    """Return cached tiktoken cl100k_base encoding, or None if unavailable offline."""
    try:
        import tiktoken

        return tiktoken.get_encoding("cl100k_base")
    except Exception:
        return None


def _count_tokens(text: str) -> int:
    """Count tokens using tiktoken if available, else whitespace word count."""
    enc = _get_cached_tiktoken_encoding()
    if enc is not None:
        return len(enc.encode(text))
    return len(text.split())


def l2_normalize(vec: list[float]) -> list[float]:
    """Return unit-length L2 vector, or zero vector when norm is 0."""
    norm = math.sqrt(sum(v * v for v in vec))
    return [v / norm for v in vec] if norm > 0.0 else [0.0 for _ in vec]


def dot(vec_a: list[float], vec_b: list[float]) -> float:
    """Compute inner product between two dense vectors."""
    return sum(a * b for a, b in zip(vec_a, vec_b))


def embed_texts(texts: list[str], embed_fn: EmbedderFn | None = None) -> list[list[float]]:
    """Encode texts with an injectable embedder or the local CPU BAAI/bge-small-en-v1.5 model."""
    if embed_fn is not None:
        return embed_fn(texts)
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as err:
        raise ImportError(
            f"Failed to import sentence-transformers / transformers: {err}. "
            "Ensure tokenizers and transformers versions are compatible "
            "or pass an injectable embed_fn / use Simulation Mode."
        ) from err

    model = get_cached_bge_model(SentenceTransformer)
    return [row.tolist() for row in model.encode(texts, convert_to_numpy=True)]


# --- Layout-Aware PDF Extraction & Sentence Segmentation ---


def _read_source_bytes(source: bytes | str | Path) -> bytes:
    """Normalize PDF bytes, filesystem paths, or raw text into bytes."""
    if isinstance(source, Path):
        return source.read_bytes()
    if isinstance(source, str):
        candidate = Path(source)
        return candidate.read_bytes() if candidate.is_file() else source.encode("utf-8")
    return source


def _extract_layout_aware_page_text(page: Any) -> str:
    """Extract page text using PyMuPDF block sorting while stripping headers/footers."""
    blocks = page.get_text("blocks")
    if not blocks:
        return str(page.get_text("text")).strip()

    page_height = float(getattr(page.rect, "height", 0.0) or 0.0)
    page_width = float(getattr(page.rect, "width", 0.0) or 0.0)
    header_cutoff = page_height * 0.06 if page_height > 0 else 0.0
    footer_cutoff = page_height * 0.94 if page_height > 0 else float("inf")
    mid_x = page_width * 0.5 if page_width > 0 else float("inf")

    text_blocks: list[tuple[int, float, float, str]] = []
    for block in blocks:
        if len(block) < 5:
            continue
        x0, y0, x1, y1 = float(block[0]), float(block[1]), float(block[2]), float(block[3])
        raw_text = str(block[4])
        block_type = int(block[6]) if len(block) > 6 else 0
        if block_type != 0:
            continue
        cleaned = raw_text.strip()
        if not cleaned:
            continue
        # Strip running headers, footers, and standalone page numbers (Table 4).
        if (y1 <= header_cutoff or y0 >= footer_cutoff) and len(cleaned.split()) <= 12:
            continue
        if _PAGE_NUMBER_RE.match(cleaned):
            continue
        # Multi-column sort: left column (0) before right column (1) when narrow blocks exist.
        is_two_col = page_width > 0 and (x1 - x0) < (page_width * 0.52)
        col_idx = 1 if (is_two_col and x0 >= mid_x * 0.92) else 0
        text_blocks.append((col_idx, y0, x0, cleaned))

    if not text_blocks:
        return str(page.get_text("text")).strip()

    text_blocks.sort(key=lambda item: (item[0], item[1], item[2]))
    return "\n".join(item[3] for item in text_blocks)


def extract_pdf_pages(source: bytes | str | Path) -> list[PDFPage]:
    """Extract per-page text from PDF bytes/path via layout-aware PyMuPDF or form-feed fallback."""
    raw_bytes = _read_source_bytes(source)

    if raw_bytes.startswith(b"%PDF"):
        try:
            import fitz  # type: ignore[import-untyped]
        except (ImportError, ModuleNotFoundError) as err:
            raise ModuleNotFoundError(
                "PyMuPDF ('fitz') is required to parse PDF documents. "
                "Please install it using 'pip install pymupdf' or 'pip install -e .'."
            ) from err

        try:
            with fitz.open(stream=raw_bytes, filetype="pdf") as doc:
                return [
                    PDFPage(page_number=idx, text=txt)
                    for idx, page in enumerate(doc, start=1)
                    if (txt := _extract_layout_aware_page_text(page).strip())
                ]
        except Exception as err:
            if isinstance(err, (RuntimeError, ValueError)) or "broken document" in str(err).lower():
                raise ValueError(f"Failed to parse corrupt PDF document: {err}") from err
            raise

    # Form-feed (\f) fallback enables lightweight offline testing without PDF binaries.
    raw_pages = raw_bytes.decode("utf-8", errors="replace").split("\f")
    return [
        PDFPage(page_number=idx, text=cleaned)
        for idx, page_text in enumerate(raw_pages, start=1)
        if (cleaned := page_text.strip())
    ]


_ABBREV_SENT_SPLIT_RE = re.compile(
    r"(?<!\bal)(?<!\be\.g)(?<!\bi\.e)(?<!\bFig)(?<!\bEq)(?<!\bSec)(?<!\bDr)(?<!\bvs)"
    r"(?<=[.!?])\s+(?=[A-Z0-9\[])"
)


def split_sentences(text: str) -> list[str]:
    """Split text into sentences deterministically without splitting common academic citations."""
    cleaned = re.sub(r"\s+", " ", text).strip()
    if not cleaned:
        return []
    return [p.strip() for p in _ABBREV_SENT_SPLIT_RE.split(cleaned) if p.strip()]


# --- Chunking Strategies (Condition A & Condition B) ---


def fixed_window_chunk(
    pdf_text: str,
    token_size: int = 512,
    overlap: int | None = None,
    page_number: int = 1,
    start_index: int = 1,
) -> list[Chunk]:
    """Condition A (Baseline Standard RAG): Fixed-size token chunking (512 tokens, 64 overlap)."""
    if token_size <= 0:
        raise ValueError("token_size must be positive")
    effective_overlap = (64 if token_size > 64 else 0) if overlap is None else overlap
    if effective_overlap < 0 or effective_overlap >= token_size:
        raise ValueError("overlap must be in [0, token_size)")

    step = token_size - effective_overlap
    enc = _get_cached_tiktoken_encoding()
    if enc is not None:
        token_ids = enc.encode(pdf_text)
        if not token_ids:
            return []
        return [
            Chunk(
                chunk_id=f"C{start_index + offset}",
                text=enc.decode(token_ids[start : start + token_size]).strip(),
                page_number=page_number,
            )
            for offset, start in enumerate(range(0, len(token_ids), step))
        ]

    tokens = pdf_text.split()
    if not tokens:
        return []
    return [
        Chunk(
            chunk_id=f"C{start_index + offset}",
            text=" ".join(tokens[start : start + token_size]),
            page_number=page_number,
        )
        for offset, start in enumerate(range(0, len(tokens), step))
    ]


def _percentile(values: list[float], pct: float) -> float:
    """Compute linear-interpolated percentile (0-100) without external dependencies."""
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (pct / 100.0) * (len(ordered) - 1)
    low = int(math.floor(rank))
    high = int(math.ceil(rank))
    if low == high:
        return ordered[low]
    weight = rank - low
    return ordered[low] * (1.0 - weight) + ordered[high] * weight


def _group_sentences_by_similarity(
    tagged_sentences: list[tuple[int, str]],
    similarity_threshold: float | None,
    breakpoint_percentile: float,
    max_tokens: int,
    embed_fn: EmbedderFn | None,
    start_index: int = 1,
) -> list[Chunk]:
    """Group adjacent sentences using 15th-percentile cosine breakpoint & max 512 tokens."""
    if similarity_threshold is not None and not (0.0 < similarity_threshold <= 1.0):
        raise ValueError("similarity_threshold must be in (0.0, 1.0]")
    if not (0.0 <= breakpoint_percentile <= 100.0):
        raise ValueError("breakpoint_percentile must be in [0.0, 100.0]")
    if max_tokens <= 0:
        raise ValueError("max_tokens must be positive")
    if not tagged_sentences:
        return []

    normed = [l2_normalize(v) for v in embed_texts([s for _, s in tagged_sentences], embed_fn)]
    pair_sims = [dot(normed[idx - 1], normed[idx]) for idx in range(1, len(tagged_sentences))]
    cutoff = (
        similarity_threshold
        if similarity_threshold is not None
        else _percentile(pair_sims, breakpoint_percentile)
    )

    chunks: list[Chunk] = []
    current_page, first_sent = tagged_sentences[0]
    current_group = [first_sent]
    current_tokens = _count_tokens(first_sent)

    for idx in range(1, len(tagged_sentences)):
        sent_page, sent = tagged_sentences[idx]
        sent_tokens = _count_tokens(sent)
        sim = pair_sims[idx - 1]
        exceeds_budget = (current_tokens + sent_tokens) > max_tokens

        if sim >= cutoff and not exceeds_budget:
            current_group.append(sent)
            current_tokens += sent_tokens
            continue

        chunks.append(
            Chunk(
                chunk_id=f"C{start_index + len(chunks)}",
                text=" ".join(current_group),
                page_number=current_page,
            )
        )
        current_page = sent_page
        current_group = [sent]
        current_tokens = sent_tokens

    chunks.append(
        Chunk(
            chunk_id=f"C{start_index + len(chunks)}",
            text=" ".join(current_group),
            page_number=current_page,
        )
    )
    return chunks


def semantic_cosine_chunk(
    pdf_text: str,
    similarity_threshold: float | None = None,
    page_number: int = 1,
    embed_fn: EmbedderFn | None = None,
    start_index: int = 1,
    breakpoint_percentile: float = 15.0,
    max_tokens: int = 512,
) -> list[Chunk]:
    """Condition B (Verification-Driven RAG): 15th-percentile cosine semantic chunking."""
    tagged = [(page_number, sent) for sent in split_sentences(pdf_text)]
    return _group_sentences_by_similarity(
        tagged_sentences=tagged,
        similarity_threshold=similarity_threshold,
        breakpoint_percentile=breakpoint_percentile,
        max_tokens=max_tokens,
        embed_fn=embed_fn,
        start_index=start_index,
    )


def chunk_pages_fixed(
    pages: list[PDFPage],
    token_size: int = 512,
    overlap: int | None = None,
) -> list[Chunk]:
    """Chunk a list of PDFPages using Condition A fixed-window token chunking."""
    all_chunks: list[Chunk] = []
    for page in pages:
        all_chunks.extend(
            fixed_window_chunk(
                pdf_text=page.text,
                token_size=token_size,
                overlap=overlap,
                page_number=page.page_number,
                start_index=len(all_chunks) + 1,
            )
        )
    return all_chunks


def chunk_pages_semantic(
    pages: list[PDFPage],
    similarity_threshold: float | None = None,
    embed_fn: EmbedderFn | None = None,
    cross_page: bool = True,
    breakpoint_percentile: float = 15.0,
    max_tokens: int = 512,
) -> list[Chunk]:
    """Chunk PDFPages using Condition B sentence-level semantic cosine chunking."""
    if similarity_threshold is not None and not (0.0 < similarity_threshold <= 1.0):
        raise ValueError("similarity_threshold must be in (0.0, 1.0]")

    if cross_page:
        tagged = [(p.page_number, sent) for p in pages for sent in split_sentences(p.text)]
        return _group_sentences_by_similarity(
            tagged_sentences=tagged,
            similarity_threshold=similarity_threshold,
            breakpoint_percentile=breakpoint_percentile,
            max_tokens=max_tokens,
            embed_fn=embed_fn,
        )

    all_chunks: list[Chunk] = []
    for page in pages:
        all_chunks.extend(
            semantic_cosine_chunk(
                pdf_text=page.text,
                similarity_threshold=similarity_threshold,
                page_number=page.page_number,
                embed_fn=embed_fn,
                start_index=len(all_chunks) + 1,
                breakpoint_percentile=breakpoint_percentile,
                max_tokens=max_tokens,
            )
        )
    return all_chunks
