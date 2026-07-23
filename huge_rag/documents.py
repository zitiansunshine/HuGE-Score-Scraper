from __future__ import annotations

import hashlib
import re


def content_hash(text: str) -> str:
    normalized = re.sub(r"\s+", " ", text).strip()
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def chunk_section(text: str, *, maximum_chars: int = 3_000) -> list[str]:
    """Chunk at paragraph boundaries while keeping short evidence sections intact."""
    normalized = text.strip()
    if not normalized:
        return []
    if len(normalized) <= maximum_chars:
        return [normalized]
    paragraphs = [part.strip() for part in re.split(r"\n\s*\n", normalized) if part.strip()]
    if len(paragraphs) == 1:
        paragraphs = [part.strip() for part in re.split(r"(?<=[.!?])\s+", normalized) if part]
    chunks: list[str] = []
    current: list[str] = []
    length = 0
    for paragraph in paragraphs:
        extra = len(paragraph) + (2 if current else 0)
        if current and length + extra > maximum_chars:
            chunks.append("\n\n".join(current))
            current = []
            length = 0
        if len(paragraph) > maximum_chars:
            for start in range(0, len(paragraph), maximum_chars):
                if current:
                    chunks.append("\n\n".join(current))
                    current = []
                    length = 0
                chunks.append(paragraph[start : start + maximum_chars])
            continue
        current.append(paragraph)
        length += extra
    if current:
        chunks.append("\n\n".join(current))
    return chunks

