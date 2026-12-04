"""RAG backend: fetch YouTube captions, embed into Chroma, answer with an NVIDIA-hosted LLM."""

import hashlib
import os
import re
from functools import lru_cache
from pathlib import Path

import requests
from pydantic import BaseModel, Field

from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_nvidia_ai_endpoints import ChatNVIDIA
from langchain_text_splitters import RecursiveCharacterTextSplitter
from youtube_transcript_api import (
    IpBlocked,
    NoTranscriptFound,
    RequestBlocked,
    YouTubeTranscriptApi,
)
from youtube_transcript_api.proxies import GenericProxyConfig, WebshareProxyConfig

# Per-video Chroma stores are cached here (git-ignored; ephemeral on Streamlit Cloud).
VECTOR_DB_DIR = Path(__file__).parent / "vector_db"
CHUNK_SECONDS = 30
PREFERRED_LANGUAGES = ("en", "en-US", "en-GB", "en-IN")


class TranscriptUnavailable(ValueError):
    """Raised when captions can't be fetched. `blocked` means YouTube refused the
    request (typical on cloud hosts), so the UI should offer the paste fallback."""

    def __init__(self, message: str, blocked: bool = False):
        super().__init__(message)
        self.blocked = blocked


@lru_cache(maxsize=1)  # load the sentence-transformer once per process, not per question
def get_embeddings():
    return HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")


# NVIDIA retires models often (the original llama-3.1 list hit end-of-life in 2026),
# so the UI loads the live catalog and only falls back to this list when offline.
DEFAULT_MODEL = "nvidia/nemotron-3.5-lightning-30b-a3b"
FALLBACK_MODELS = [
    DEFAULT_MODEL,
    "nvidia/nemotron-3-ultra-550b-a55b",
    "mistralai/mistral-large-4-1t-a52b",
    "moonshotai/kimi-k3.1-pro",
    "z-ai/glm-5.3-flash",
    "google/gemma-3-12b-it",
]
_NON_CHAT = ("embed", "rerank", "guard", "safety", "retriever", "clip", "detector",
             "translate", "pii", "calibration", "starcoder", "cosmos", "-vl", "vlm")


def list_chat_models() -> list[str]:
    """Chat-capable models currently in NVIDIA's public catalog (no key needed)."""
    try:
        resp = requests.get("https://integrate.api.nvidia.com/v1/models", timeout=5)
        resp.raise_for_status()
        ids = sorted(m["id"] for m in resp.json()["data"])
        models = [i for i in ids if not any(k in i.lower() for k in _NON_CHAT)]
    except Exception:
        return FALLBACK_MODELS
    if not models:
        return FALLBACK_MODELS
    # Put the default first so the dropdown opens on it.
    return sorted(models, key=lambda m: m != DEFAULT_MODEL)


def get_llm(api_key, model_name=DEFAULT_MODEL):
    if not api_key:
        raise ValueError("NVIDIA API Key is missing. Please enter it in the sidebar.")
    kwargs = {}
    if model_name.startswith("nvidia/nemotron"):
        # Nemotron models reason before answering by default. Grounded RAG answers
        # don't need it, and skipping it halves latency (6s vs 13s on a summary).
        kwargs["model_kwargs"] = {"chat_template_kwargs": {"enable_thinking": False}}
    return ChatNVIDIA(
        model=model_name,
        temperature=0.2,
        api_key=api_key,
        # Reasoning tokens count toward the cap; LangChain's default of 1024 let
        # reasoning models spend it all "thinking" and return an empty answer.
        max_tokens=4096,
        **kwargs,
    )


def extract_video_id(url: str) -> str:
    regex = r"(?:youtube\.com\/(?:[^\/]+\/.+\/|(?:v|e(?:mbed)?)\/|shorts\/|.*[?&]v=)|youtu\.be\/)([^\"&?\/\s]{11})"
    match = re.search(regex, url)
    if match:
        return match.group(1)
    raise ValueError("Could not extract a valid 11-character Video ID.")


# ---------------------------------------------------------------- transcripts

def _proxy_config():
    """Optional proxy, read from env vars (the Streamlit app copies its secrets here).
    YouTube blocks most cloud-provider IPs, so hosted deployments need one of these
    to fetch captions automatically."""
    user, password = os.getenv("WEBSHARE_PROXY_USERNAME"), os.getenv("WEBSHARE_PROXY_PASSWORD")
    if user and password:
        return WebshareProxyConfig(proxy_username=user, proxy_password=password)
    url = os.getenv("PROXY_URL")
    if url:
        return GenericProxyConfig(http_url=url, https_url=url)
    return None


def fetch_transcript(video_id: str) -> list[dict]:
    """Return raw snippets [{text, start, duration}] from YouTube."""
    api = YouTubeTranscriptApi(proxy_config=_proxy_config())
    try:
        transcripts = api.list(video_id)
        try:
            transcript = transcripts.find_transcript(PREFERRED_LANGUAGES)
        except NoTranscriptFound:
            transcript = next(iter(transcripts))  # fall back to whatever language exists
        return transcript.fetch().to_raw_data()
    except (IpBlocked, RequestBlocked) as e:
        raise TranscriptUnavailable(
            "YouTube is blocking caption requests from this server's IP "
            "(common on cloud hosts). Paste the transcript below instead.",
            blocked=True,
        ) from e
    except requests.exceptions.RequestException as e:  # proxy down, timeouts, DNS...
        raise TranscriptUnavailable(
            f"Couldn't reach YouTube ({type(e).__name__}). Paste the transcript below instead.",
            blocked=True,
        ) from e
    except StopIteration:
        raise TranscriptUnavailable(f"Video '{video_id}' has no captions.")
    except Exception as e:
        raise TranscriptUnavailable(
            f"Failed to fetch captions for video '{video_id}'. "
            f"Ensure it has subtitles enabled. ({type(e).__name__})"
        ) from e


_TS = r"(?:(\d{1,2}):)?(\d{1,2}):(\d{2})"
_TS_ONLY = re.compile(rf"^\[?{_TS}\]?$")
_TS_PREFIX = re.compile(rf"^\[?{_TS}\]?\s+(.+)$")
_SRT_RANGE = re.compile(r"^(\d{2}):(\d{2}):(\d{2})[,.]\d{3}\s*-->")
# YouTube's transcript panel adds screen-reader labels like "1 minute, 5 seconds"
_DURATION_LABEL = re.compile(r"^\d+\s+(second|minute|hour)s?(,\s*\d+\s+(second|minute|hour)s?)*$", re.I)


def _to_seconds(h, m, s) -> int:
    return int(h or 0) * 3600 + int(m) * 60 + int(s)


def parse_pasted_transcript(text: str) -> list[dict]:
    """Parse a transcript pasted from YouTube's "Show transcript" panel, an SRT/VTT
    file, or "[mm:ss] text" lines. Returns snippets [{text, start}], where start is
    None when the text has no timestamps."""
    snippets: list[dict] = []
    current_start = None
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.isdigit() or line.upper() == "WEBVTT" or _DURATION_LABEL.match(line):
            continue  # blank lines, SRT counters, VTT header, a11y labels
        if m := _SRT_RANGE.match(line):
            current_start = _to_seconds(*m.groups())
        elif m := _TS_ONLY.match(line):
            current_start = _to_seconds(*m.groups())
        elif m := _TS_PREFIX.match(line):
            snippets.append({"text": m.group(4), "start": _to_seconds(*m.groups()[:3])})
            current_start = None
        else:
            snippets.append({"text": line, "start": current_start})
    return snippets


def snippets_to_documents(snippets: list[dict], video_id: str) -> list[Document]:
    """Group snippets into ~30s windows. Each window's `start_seconds` metadata
    becomes a clickable timestamp citation in the UI."""
    if not snippets:
        return []
    base = f"https://www.youtube.com/watch?v={video_id}"
    if all(s.get("start") is None for s in snippets):  # untimestamped paste
        return [Document(page_content=" ".join(s["text"] for s in snippets), metadata={"source": base})]

    docs, buf, window_start, last_start = [], [], None, 0
    for s in snippets:
        start = s.get("start")
        start = last_start if start is None else int(start)
        last_start = start
        if window_start is None:
            window_start = start
        if start >= window_start + CHUNK_SECONDS and buf:
            docs.append(_window_doc(buf, window_start, base))
            buf, window_start = [], start
        buf.append(s["text"])
    if buf:
        docs.append(_window_doc(buf, window_start, base))
    return docs


def _window_doc(texts, start, base) -> Document:
    return Document(
        page_content=" ".join(texts),
        metadata={"source": f"{base}&t={start}s", "start_seconds": start},
    )


def load_captions(video_id: str, transcript_text: str | None = None) -> list[Document]:
    """Use the pasted transcript if given, otherwise fetch from YouTube."""
    if transcript_text and transcript_text.strip():
        snippets = parse_pasted_transcript(transcript_text)
    else:
        snippets = fetch_transcript(video_id)
    docs = snippets_to_documents(snippets, video_id)
    if not any(d.page_content.strip() for d in docs):
        raise TranscriptUnavailable(f"No transcript text found for video '{video_id}'.")
    return docs


def _cache_key(video_id: str, transcript_text: str | None) -> str:
    # A pasted transcript gets its own cache entry so it never mixes with a fetched one.
    if transcript_text and transcript_text.strip():
        return f"{video_id}-paste-{hashlib.sha1(transcript_text.encode()).hexdigest()[:10]}"
    return video_id


# ---------------------------------------------------------------- LLM calls

def summarize_video(youtube_url: str, api_key: str, model_name=DEFAULT_MODEL,
                    transcript_text: str | None = None):
    video_id = extract_video_id(youtube_url)
    docs = load_captions(video_id, transcript_text)
    full_text = " ".join(d.page_content for d in docs)[:10000]
    llm = get_llm(api_key, model_name)
    summary_prompt = f"Summarize this YouTube transcript concisely and highlight the key takeaways:\n\n{full_text}"
    return llm.invoke(summary_prompt).content


def _get_vectordb(video_id: str, transcript_text: str | None = None) -> Chroma:
    """Load the cached Chroma store for this transcript, or build it once."""
    db_dir = VECTOR_DB_DIR / _cache_key(video_id, transcript_text)
    if db_dir.exists() and any(db_dir.iterdir()):
        return Chroma(persist_directory=str(db_dir), embedding_function=get_embeddings())
    docs = load_captions(video_id, transcript_text)  # fetch before creating the dir
    splitter = RecursiveCharacterTextSplitter(chunk_size=700, chunk_overlap=100)
    split_docs = splitter.split_documents(docs)
    db_dir.mkdir(parents=True, exist_ok=True)
    return Chroma.from_documents(split_docs, embedding=get_embeddings(), persist_directory=str(db_dir))


def _all_chunks(vectordb: Chroma) -> list[Document]:
    """Every stored chunk, in video order (used by tools and key moments)."""
    data = vectordb.get(include=["documents", "metadatas"])
    docs = [Document(page_content=t, metadata=m or {}) for t, m in zip(data["documents"], data["metadatas"])]
    return sorted(docs, key=lambda d: d.metadata.get("start_seconds", 0))


def format_ts(seconds) -> str:
    seconds = int(seconds)
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def _format_chunks(docs: list[Document]) -> str:
    lines = []
    for d in docs:
        start = d.metadata.get("start_seconds")
        prefix = f"[{format_ts(start)}] " if start is not None else ""
        lines.append(prefix + d.page_content)
    return "\n".join(lines) or "(no matching passages)"


SYSTEM_PROMPT = (
    "You are an expert teacher helping a student understand a video. Answer only from the "
    "transcript passages provided. If they don't contain the answer, say so."
)


def run_rag(youtube_url: str, query: str, api_key: str, chat_history: list = None,
            model_name=DEFAULT_MODEL, streaming=False,
            transcript_text: str | None = None):
    """Standard RAG: always retrieve the top 8 chunks, then answer in one LLM call."""
    video_id = extract_video_id(youtube_url)
    vectordb = _get_vectordb(video_id, transcript_text)
    retrieved_docs = vectordb.as_retriever(search_kwargs={"k": 8}).invoke(query)

    messages = [SystemMessage(content=f"{SYSTEM_PROMPT}\n\nTranscript passages:\n{_format_chunks(retrieved_docs)}")]
    for msg in chat_history or []:
        cls = HumanMessage if msg["role"] == "user" else AIMessage
        messages.append(cls(content=msg["content"]))
    messages.append(HumanMessage(content=query))

    llm = get_llm(api_key, model_name)
    if streaming:
        return llm.stream(messages), retrieved_docs
    return llm.invoke(messages).content, retrieved_docs


# ---------------------------------------------------------------- structured output

def structured_invoke(api_key: str, model_name: str, schema: type[BaseModel], prompt: str) -> BaseModel:
    """Get a validated `schema` instance from the LLM.

    1. Guided decoding (`with_structured_output`, sent as `guided_json`): the server constrains
       tokens to the JSON schema. Some NVIDIA backends intermittently reject that field (400).
    2. Fallback: function calling. The schema is offered as the only tool and the model is
       forced to call it; its arguments are then validated by Pydantic.
    """
    llm = get_llm(api_key, model_name)
    try:
        result = llm.with_structured_output(schema).invoke(prompt)
        if result is not None:
            return result if isinstance(result, schema) else schema.model_validate(result)
    except Exception as e:
        if "[401]" in str(e) or "[403]" in str(e):
            raise  # bad key: no point retrying another way
    reply = llm.bind_tools([schema], tool_choice=schema.__name__).invoke(prompt)
    if not reply.tool_calls:
        raise ValueError("The model returned no structured result. Try again or pick another model.")
    return schema.model_validate(reply.tool_calls[0]["args"])


class KeyMoment(BaseModel):
    start_seconds: int = Field(description="Start time of the moment, in seconds, copied from a [m:ss] marker in the transcript")
    title: str = Field(description="A short title for the moment, at most 8 words")
    summary: str = Field(description="One sentence on what happens or is said")


class KeyMoments(BaseModel):
    moments: list[KeyMoment] = Field(description="3 to 8 key moments in chronological order")


def extract_key_moments(youtube_url: str, api_key: str, model_name=DEFAULT_MODEL,
                        transcript_text: str | None = None, max_chars: int = 14000) -> list[KeyMoment]:
    """Ask the LLM for a schema-validated list of chapters (Pydantic structured output).
    Timestamps are then checked against the real transcript, so the model can't invent one."""
    video_id = extract_video_id(youtube_url)
    chunks = _all_chunks(_get_vectordb(video_id, transcript_text))
    transcript = _format_chunks(chunks)[:max_chars]
    vectordb = _get_vectordb(video_id, transcript_text)
    result = structured_invoke(
        api_key, model_name, KeyMoments,
        "Split this video transcript into 3 to 8 key moments. Use only timestamps that appear "
        f"in the [m:ss] markers.\n\nTranscript:\n{transcript}",
    )
    moments = result.moments

    def locate(m: KeyMoment) -> int | None:
        hit = vectordb.similarity_search(f"{m.title}. {m.summary}", k=1)
        return hit[0].metadata.get("start_seconds") if hit else None

    return ground_moments(moments, locate)


MAX_MOMENTS = 8


def ground_moments(moments: list[KeyMoment], locate) -> list[KeyMoment]:
    """Structured output guarantees the JSON shape, not the facts: in testing the model
    returned 17 moments (schema asked for 3-8) and put scenes minutes from where they occur.
    So each moment's time is replaced by the start of the transcript chunk that best matches
    its title + summary (`locate`), then duplicates are merged, order fixed and count capped."""
    clean, seen = [], set()
    for m in moments:
        start = locate(m)
        if start is None:  # untimestamped transcript: keep the model's ordering
            clean.append(m)
            continue
        start = int(start)
        if start in seen:
            continue
        seen.add(start)
        clean.append(m.model_copy(update={"start_seconds": start}))
    clean.sort(key=lambda m: m.start_seconds)
    if len(clean) > MAX_MOMENTS:  # keep an even spread across the video
        step = len(clean) / MAX_MOMENTS
        clean = [clean[int(i * step)] for i in range(MAX_MOMENTS)]
    return clean


# ---------------------------------------------------------------- tool-calling agent

MAX_AGENT_STEPS = 5


def build_tools(vectordb: Chroma):
    """Tools the agent can call. Closures over this video's vector store."""
    chunks = _all_chunks(vectordb)

    @tool
    def search_transcript(query: str, k: int = 4) -> str:
        """Semantic search over the video transcript. Returns up to k passages with [m:ss] timestamps.
        Call it again with different wording if the first results don't answer the question."""
        hits = vectordb.similarity_search(query, k=max(1, min(int(k), 8)))
        return _format_chunks(hits)

    @tool
    def get_segment(start_seconds: int, end_seconds: int) -> str:
        """Read the full transcript between two times (in seconds), e.g. to see what happens
        right before or after a passage found by search_transcript. Max 3 minutes per call."""
        start, end = int(start_seconds), int(end_seconds)
        end = min(max(end, start), start + 180)
        segment = [c for c in chunks if start <= c.metadata.get("start_seconds", -1) <= end]
        return _format_chunks(segment)

    return [search_transcript, get_segment], chunks


def run_agent(youtube_url: str, query: str, api_key: str, chat_history: list = None,
              model_name=DEFAULT_MODEL, transcript_text: str | None = None):
    """Agentic RAG: the model decides which tools to call (and how often) before answering.
    Returns (answer, steps, sources) where steps record every tool call for the UI."""
    video_id = extract_video_id(youtube_url)
    vectordb = _get_vectordb(video_id, transcript_text)
    tools, chunks = build_tools(vectordb)
    by_name = {t.name: t for t in tools}
    base = get_llm(api_key, model_name)
    # First round must call a tool: the eval caught the agent answering 2/9 questions from
    # nothing (0 tool calls, invented answers) when tool use was only asked for in the prompt.
    first_llm = base.bind_tools(tools, tool_choice="required")
    llm = base.bind_tools(tools)

    messages = [SystemMessage(content=(
        f"{SYSTEM_PROMPT} You can't see the transcript directly: use the tools to find passages, "
        "then answer and cite the [m:ss] timestamps you relied on."
    ))]
    for msg in chat_history or []:
        cls = HumanMessage if msg["role"] == "user" else AIMessage
        messages.append(cls(content=msg["content"]))
    messages.append(HumanMessage(content=query))

    steps, cited = [], {}
    for step in range(MAX_AGENT_STEPS):
        reply = (first_llm if step == 0 else llm).invoke(messages)
        messages.append(reply)
        if not reply.tool_calls:
            return reply.content, steps, _sources_from(cited)
        for call in reply.tool_calls:
            fn = by_name.get(call["name"])
            try:
                output = fn.invoke(call["args"]) if fn else f"Unknown tool {call['name']}"
            except Exception as e:  # bad arguments from the model: tell it, let it retry
                output = f"Tool error: {e}"
            steps.append({"tool": call["name"], "args": call["args"], "output": output})
            for c in chunks:  # remember which chunks the agent actually saw
                if c.metadata.get("start_seconds") is not None and f"[{format_ts(c.metadata['start_seconds'])}]" in output:
                    cited[c.metadata["start_seconds"]] = c
            messages.append(ToolMessage(content=output, tool_call_id=call["id"]))

    # Out of steps: force a final answer without tools.
    final = get_llm(api_key, model_name).invoke(
        messages + [HumanMessage(content="Answer now using what the tools returned.")]
    )
    return final.content, steps, _sources_from(cited)


def _sources_from(cited: dict) -> list[Document]:
    return [cited[k] for k in sorted(cited)][:8]
