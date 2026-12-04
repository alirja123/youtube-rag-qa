"""Offline tests for structured key moments and the tool-calling agent (no network, no LLM)."""

import sys
from pathlib import Path

from langchain_core.documents import Document
from langchain_core.messages import AIMessage

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import backend  # noqa: E402
from backend import KeyMoment, build_tools, format_ts, ground_moments  # noqa: E402


class FakeVectorDB:
    """Just enough of Chroma for the tools: get() and similarity_search()."""

    def __init__(self, docs):
        self.docs = docs

    def get(self, include=None):
        return {"documents": [d.page_content for d in self.docs], "metadatas": [d.metadata for d in self.docs]}

    def similarity_search(self, query, k=4):
        words = set(query.lower().split())
        scored = sorted(self.docs, key=lambda d: -len(words & set(d.page_content.lower().split())))
        return scored[:k]


DOCS = [
    Document(page_content="Peter is bitten by a spider", metadata={"start_seconds": 0}),
    Document(page_content="He can climb walls now", metadata={"start_seconds": 30}),
    Document(page_content="A green monster attacks the school", metadata={"start_seconds": 70}),
    Document(page_content="Everyone gets a week off", metadata={"start_seconds": 400}),
]


def test_format_ts():
    assert format_ts(5) == "0:05"
    assert format_ts(125) == "2:05"
    assert format_ts(3725) == "1:02:05"


def test_ground_moments_replaces_model_times_and_dedupes():
    moments = [
        KeyMoment(start_seconds=999, title="Monster", summary="attack"),  # wrong time from the model
        KeyMoment(start_seconds=0, title="Bite", summary="spider"),
        KeyMoment(start_seconds=5, title="Bite again", summary="spider"),  # same scene -> merged
    ]
    truth = {"Monster": 70, "Bite": 0, "Bite again": 0}
    out = ground_moments(moments, lambda m: truth[m.title])
    assert [(m.start_seconds, m.title) for m in out] == [(0, "Bite"), (70, "Monster")]


def test_ground_moments_caps_count_with_even_spread():
    moments = [KeyMoment(start_seconds=i, title=str(i), summary="x") for i in range(20)]
    out = ground_moments(moments, lambda m: int(m.title) * 30)
    assert len(out) == backend.MAX_MOMENTS
    assert out[0].start_seconds == 0 and out == sorted(out, key=lambda m: m.start_seconds)


def test_tools_search_and_segment():
    tools, chunks = build_tools(FakeVectorDB(DOCS))
    search, segment = {t.name: t for t in tools}["search_transcript"], {t.name: t for t in tools}["get_segment"]
    assert search.invoke({"query": "green monster", "k": 1}) == "[1:10] A green monster attacks the school"
    seg = segment.invoke({"start_seconds": 0, "end_seconds": 60})
    assert "[0:00]" in seg and "[0:30]" in seg and "1:10" not in seg
    # end is capped at start + 180s
    assert "6:40" not in segment.invoke({"start_seconds": 0, "end_seconds": 10_000})


class FakeToolLLM:
    """Scripted model: first asks for a search, then answers."""

    def __init__(self):
        self.calls = 0
        self.choices = []

    def bind_tools(self, tools, tool_choice=None):
        self.choices.append(tool_choice)
        return self

    def invoke(self, messages):
        self.calls += 1
        if self.calls == 1:
            return AIMessage(content="", tool_calls=[{"name": "search_transcript", "args": {"query": "week off"}, "id": "c1"}])
        assert messages[-1].type == "tool" and "week off" in messages[-1].content
        return AIMessage(content="Because a monster attacked the school [6:40].")


def test_run_agent_executes_tools_and_collects_sources(monkeypatch):
    fake = FakeToolLLM()
    monkeypatch.setattr(backend, "_get_vectordb", lambda vid, txt=None: FakeVectorDB(DOCS))
    monkeypatch.setattr(backend, "get_llm", lambda key, model=None: fake)
    answer, steps, sources = backend.run_agent("https://youtu.be/k2xkyNuKI90", "why a week off?", "key")
    assert answer.startswith("Because")
    assert [s["tool"] for s in steps] == ["search_transcript"]
    assert 400 in [d.metadata["start_seconds"] for d in sources]
    assert "required" in fake.choices  # first round is forced to use a tool


class FlakyGuidedLLM:
    """Guided decoding fails (like NVIDIA's intermittent 400); function calling works."""

    def with_structured_output(self, schema):
        class Boom:
            def invoke(self, prompt):
                raise Exception("[400] unknown field `guided_json`")
        return Boom()

    def bind_tools(self, tools, tool_choice=None):
        assert tool_choice == "KeyMoments"
        return self

    def invoke(self, prompt):
        return AIMessage(content="", tool_calls=[{"name": "KeyMoments", "id": "c1", "args": {
            "moments": [{"start_seconds": 30, "title": "Walls", "summary": "He climbs walls"}]}}])


def test_structured_invoke_falls_back_to_function_calling(monkeypatch):
    monkeypatch.setattr(backend, "get_llm", lambda key, model=None: FlakyGuidedLLM())
    result = backend.structured_invoke("key", "m", backend.KeyMoments, "prompt")
    assert isinstance(result, backend.KeyMoments)
    assert result.moments[0].title == "Walls"
