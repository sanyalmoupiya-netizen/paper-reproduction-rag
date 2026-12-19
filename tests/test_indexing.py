import pytest

from src.indexing import chunk_text


def test_chunk_text_creates_overlapping_chunks():
    chunks = chunk_text("a b c d e f", chunk_size=4, overlap=1)
    assert chunks == ["a b c d", "d e f"]


def test_chunk_text_handles_empty_input():
    assert chunk_text("   ") == []


@pytest.mark.parametrize("size,overlap", [(0, 0), (4, 4), (4, 5), (4, -1)])
def test_chunk_text_rejects_invalid_configuration(size, overlap):
    with pytest.raises(ValueError):
        chunk_text("some words", chunk_size=size, overlap=overlap)
