from huge_rag.documents import chunk_section, content_hash


def test_content_hash_ignores_repeated_whitespace():
    assert content_hash("a  b\n c") == content_hash("a b c")


def test_chunk_section_preserves_short_sections_and_splits_long_ones():
    assert chunk_section("short section") == ["short section"]
    chunks = chunk_section("First paragraph.\n\n" + "x" * 40, maximum_chars=30)
    assert len(chunks) >= 2
    assert all(len(chunk) <= 30 for chunk in chunks)

