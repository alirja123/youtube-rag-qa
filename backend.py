"""RAG backend: fetch YouTube captions, embed into Chroma, answer with an NVIDIA-hosted LLM."""

import hashlib
import os
import re
from functools import lru_cache
from pathlib import Path

import requests

from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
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


def run_rag(youtube_url: str, query: str, api_key: str, chat_history: list = None,
            model_name=DEFAULT_MODEL, streaming=False,
            transcript_text: str | None = None):
    video_id = extract_video_id(youtube_url)
    db_dir = VECTOR_DB_DIR / _cache_key(video_id, transcript_text)

    if db_dir.exists() and any(db_dir.iterdir()):
        vectordb = Chroma(persist_directory=str(db_dir), embedding_function=get_embeddings())
    else:
        docs = load_captions(video_id, transcript_text)  # fetch before creating the dir
        splitter = RecursiveCharacterTextSplitter(chunk_size=700, chunk_overlap=100)
        split_docs = splitter.split_documents(docs)
        db_dir.mkdir(parents=True, exist_ok=True)
        vectordb = Chroma.from_documents(split_docs, embedding=get_embeddings(), persist_directory=str(db_dir))

    retriever = vectordb.as_retriever(search_kwargs={"k": 8})
    retrieved_docs = retriever.invoke(query)
    context = "\n".join(d.page_content for d in retrieved_docs)

    messages = [
        SystemMessage(content=f"You are an expert teacher helping a student understand a video. Use the provided context to answer questions. Context:\n{context}")
    ]
    for msg in chat_history or []:
        cls = HumanMessage if msg["role"] == "user" else AIMessage
        messages.append(cls(content=msg["content"]))
    messages.append(HumanMessage(content=query))

    llm = get_llm(api_key, model_name)
    if streaming:
        return llm.stream(messages), retrieved_docs
    return llm.invoke(messages).content, retrieved_docs
