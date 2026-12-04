# YouTube Video Q&A (RAG)

Ask questions about any caption-enabled YouTube video and get answers grounded in its transcript, with clickable timestamped sources when the transcript provides them.

**Live demo:** https://alirja-youtube-rag.streamlit.app

Built with **LangChain**, **Chroma**, **sentence-transformers** and **Streamlit**, using LLMs served from **NVIDIA NIM** (Nemotron, Mistral, Kimi, GLM, Gemma and others).

---

## How it works

```
YouTube URL ──► transcript (youtube-transcript-api, optional proxy)
                │   └─ blocked? ──► user pastes transcript ──► timestamp parser
                ▼
     30-second windows with start_seconds metadata
                │
                ▼
        RecursiveCharacterTextSplitter (700 chars, 100 overlap)
                    │
                    ▼
     all-MiniLM-L6-v2 embeddings ──► Chroma (cached per video ID)
                    │
   question ──► top-k=8 retrieval ──► system prompt + chat history ──► NVIDIA LLM (streamed)
```

1. **Ingest:** the video ID is parsed from any URL format (watch, `youtu.be`, shorts, embed) and the transcript is fetched. It is grouped into 30-second windows, and each window keeps its start time, which later becomes a clickable citation. If YouTube blocks the request, the app asks for a pasted transcript instead. The parser accepts YouTube's "Show transcript" panel, SRT/VTT files and `[mm:ss] text` lines, and keeps timestamps from all three.
2. **Index:** the transcript is chunked and embedded locally with `sentence-transformers/all-MiniLM-L6-v2`, then saved in a Chroma store keyed by video ID. A second question about the same video skips this step.
3. **Retrieve and generate:** the 8 most similar chunks go into the system prompt along with the chat history. The selected NVIDIA-hosted model streams its answer back token by token.
4. **Summarize:** a one-click summary of the first ~10k characters of the transcript.
5. **Agent mode (tool calling):** instead of always taking the top 8 chunks, the model gets two tools: `search_transcript(query, k)` and `get_segment(start_seconds, end_seconds)`. It decides what to call, rephrases searches, reads around a hit, and stops when it has enough (capped at 5 rounds). Each call shows in the UI.
6. **Key moments (structured output):** the model returns chapters as JSON validated against a Pydantic schema (`start_seconds`, `title`, `summary`). Valid JSON can still be wrong: in testing the model returned 17 moments where 3–8 were asked for, and put scenes minutes away from where they happen. So each moment's timestamp is replaced by the start of the transcript chunk that best matches its title and summary in the vector store, duplicates are merged, and the list is capped at 8.

## Features

- Multi-turn chat about a video, with conversation memory
- Two answer modes: one-shot RAG (streamed) or a tool-calling agent, with its tool calls visible
- Key moments: schema-validated chapters, each grounded to a real timestamp
- An eval harness comparing both modes on retrieval hit rate, correctness and groundedness (LLM judge)
- Clickable timestamp citations that jump to the moment in the video
- A paste-transcript fallback for when YouTube blocks automatic fetching, plus optional proxy support
- Streaming responses
- Source chunks shown under each answer
- Per-video vector cache, plus a button to clear it
- A model picker that loads NVIDIA's live catalog, so retired models drop off automatically

## Run locally

Requires Python 3.10+ and a free NVIDIA API key from [build.nvidia.com](https://build.nvidia.com).

```bash
git clone https://github.com/alirja123/youtube-rag-qa.git
cd youtube-rag-qa
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux
pip install -r requirements.txt
streamlit run app.py
```

Paste your key into the sidebar. If you get a 401 or 403 error, run `python scripts/check_nvidia_key.py`. It asks for the key without displaying it and lists which models accept it. You can also copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml` and put the key there. That file is git-ignored.

## Deploy (Streamlit Community Cloud)

1. Fork or push this repo to GitHub.
2. At [share.streamlit.io](https://share.streamlit.io), create an app with main file `app.py` and Python 3.12.
3. Optional: under **Settings → Secrets**, add `NVIDIA_API_KEY = "nvapi-..."` so visitors can use the app without their own key.
4. Optional: add proxy credentials (see `.streamlit/secrets.toml.example`) so the hosted app can fetch captions automatically. YouTube blocks most cloud IPs. Without a proxy, users paste the transcript instead.

## Project structure

```
app.py          Streamlit UI: layout, chat state, streaming, sources, paste fallback
backend.py      RAG pipeline: transcript fetch/parse, chunking, embeddings, Chroma, LLM calls
scripts/        check_nvidia_key.py: shows which models your key can call
evals/          dataset.json (hand-written Q&A), run_eval.py, results.md
tests/          pytest suite: parsing, chunking, timestamp grounding, tools, agent loop (offline)
requirements.txt
.streamlit/     config + secrets template
```

## Tests

```bash
pip install pytest
pytest -q
```

## Evals

```bash
NVIDIA_API_KEY=nvapi-... python evals/run_eval.py          # both modes
```

It runs 9 hand-written questions about one video (one deliberately unanswerable) through each mode. It measures whether the retrieved chunks include the window holding the answer, then asks an LLM judge, using structured output, whether each answer is correct and grounded. Latest numbers: [`evals/results.md`](evals/results.md).

The eval has already caught a real bug. Agent mode first scored 7/9: on two questions it answered without calling any tool and made up an answer, because the prompt only *asked* it to use tools. Forcing a tool call on the first round (`tool_choice="required"`) brought it to 9/9. Both modes now score 9/9, including declining the unanswerable question. The set is small and the judge is lenient (it accepted "Queens" for "Midtown High"), so the next step is more questions across several videos and a stricter judge.

## Known limitations

- Only works on videos that have captions (manual or auto-generated).
- YouTube blocks transcript requests from most cloud-provider IPs. On the hosted demo you'll usually need to paste the transcript, unless a proxy is configured.
- The summary covers only the first ~10k characters of long transcripts.
