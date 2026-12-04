"""Tests for transcript parsing and chunking (no network, no LLM)."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend import (  # noqa: E402
    TranscriptUnavailable,
    _cache_key,
    extract_video_id,
    load_captions,
    parse_pasted_transcript,
    snippets_to_documents,
)

VID = "k2xkyNuKI90"


@pytest.mark.parametrize("url", [
    f"https://www.youtube.com/watch?v={VID}",
    f"https://youtu.be/{VID}?si=abc",
    f"https://www.youtube.com/shorts/{VID}",
    f"https://www.youtube.com/embed/{VID}",
    f"https://www.youtube.com/watch?feature=share&v={VID}&t=42s",
])
def test_extract_video_id(url):
    assert extract_video_id(url) == VID


def test_extract_video_id_rejects_garbage():
    with pytest.raises(ValueError):
        extract_video_id("https://example.com/not-a-video")


def test_parse_youtube_panel_format_with_a11y_labels():
    pasted = """0:00
2 seconds
Welcome back to the channel
0:04
Today we look at transformers
1:02:05
1 hour, 2 minutes, 5 seconds
That's the end
"""
    snippets = parse_pasted_transcript(pasted)
    assert snippets == [
        {"text": "Welcome back to the channel", "start": 0},
        {"text": "Today we look at transformers", "start": 4},
        {"text": "That's the end", "start": 3725},
    ]


def test_parse_inline_bracket_timestamps():
    snippets = parse_pasted_transcript("[00:10] first line\n01:30 second line")
    assert snippets == [{"text": "first line", "start": 10}, {"text": "second line", "start": 90}]


def test_parse_srt():
    srt = """1
00:00:01,000 --> 00:00:03,000
Hello there

2
00:01:05,500 --> 00:01:07,000
General Kenobi
"""
    assert parse_pasted_transcript(srt) == [
        {"text": "Hello there", "start": 1},
        {"text": "General Kenobi", "start": 65},
    ]


def test_parse_plain_text_has_no_timestamps():
    snippets = parse_pasted_transcript("just some words\nmore words")
    assert all(s["start"] is None for s in snippets)


def test_chunking_groups_into_30s_windows_with_metadata():
    snippets = [{"text": f"s{t}", "start": t} for t in (0, 10, 25, 31, 45, 70)]
    docs = snippets_to_documents(snippets, VID)
    assert [d.metadata["start_seconds"] for d in docs] == [0, 31, 70]
    assert docs[0].page_content == "s0 s10 s25"
    assert docs[1].metadata["source"].endswith("&t=31s")


def test_chunking_plain_text_is_single_doc_without_timestamp():
    docs = snippets_to_documents([{"text": "a", "start": None}, {"text": "b", "start": None}], VID)
    assert len(docs) == 1 and "start_seconds" not in docs[0].metadata


def test_load_captions_prefers_pasted_text_and_rejects_empty():
    docs = load_captions(VID, "0:00\nhello\n0:40\nworld")
    assert [d.metadata["start_seconds"] for d in docs] == [0, 40]
    with pytest.raises(TranscriptUnavailable):
        load_captions(VID, "2 seconds\n\n")


def test_cache_key_separates_pasted_from_fetched():
    assert _cache_key(VID, None) == VID
    assert _cache_key(VID, "abc") != _cache_key(VID, "abd")
    assert _cache_key(VID, "abc").startswith(f"{VID}-paste-")


def test_list_chat_models_filters_non_chat_and_puts_default_first(monkeypatch):
    import backend

    class FakeResp:
        def raise_for_status(self):
            pass

        def json(self):
            ids = ["nvidia/nemotron-3.5-embed-1b", "z-ai/glm-5.3-flash", backend.DEFAULT_MODEL,
                   "nvidia/llama-3.1-nemoguard-8b-topic-control", "nvidia/nvclip"]
            return {"data": [{"id": i} for i in ids]}

    monkeypatch.setattr(backend.requests, "get", lambda *a, **k: FakeResp())
    assert backend.list_chat_models() == [backend.DEFAULT_MODEL, "z-ai/glm-5.3-flash"]


def test_list_chat_models_falls_back_when_offline(monkeypatch):
    import backend

    def boom(*a, **k):
        raise backend.requests.ConnectionError("offline")

    monkeypatch.setattr(backend.requests, "get", boom)
    assert backend.list_chat_models() == backend.FALLBACK_MODELS
