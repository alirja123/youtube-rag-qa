# YouTube Video Q&A (RAG)

Ask questions about any caption-enabled YouTube video and get answers grounded in its transcript, with clickable timestamped sources when the transcript provides them.

**Live demo:** _coming soon (Streamlit Community Cloud)_

Built with **LangChain**, **Chroma**, **sentence-transformers** and **Streamlit**, using LLMs served from **NVIDIA NIM** (Llama 3.1, DeepSeek, Nemotron and others).

---

## How it works

```
YouTube URL ──► transcript (youtube-transcript-api)
                    │
                    ▼
        RecursiveCharacterTextSplitter (700 chars, 100 overlap)
                    │
                    ▼
     all-MiniLM-L6-v2 embeddings ──► Chroma (cached per video ID)
                    │
   question ──► top-k=8 retrieval ──► system prompt + chat history ──► NVIDIA LLM (streamed)
```

1. **Ingest:** the video ID is parsed from any URL format (watch, `youtu.be`, shorts, embed) and the transcript is fetched.
2. **Index:** the transcript is chunked and embedded locally with `sentence-transformers/all-MiniLM-L6-v2`, then saved in a Chroma store keyed by video ID. A second question about the same video skips this step.
3. **Retrieve and generate:** the 8 most similar chunks go into the system prompt along with the chat history. The selected NVIDIA-hosted model streams its answer back token by token.
4. **Summarize:** a one-click summary of the first ~10k characters of the transcript.

## Features

- Multi-turn chat about a video, with conversation memory
- Streaming responses
- Source chunks shown under each answer
- Per-video vector cache, plus a button to clear it
- Choice of 8 NVIDIA NIM models from the sidebar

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

Paste your key into the sidebar. You can also copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml` and put the key there. That file is git-ignored.

## Deploy (Streamlit Community Cloud)

1. Fork or push this repo to GitHub.
2. At [share.streamlit.io](https://share.streamlit.io), create an app with main file `app.py` and Python 3.12.
3. Optional: under **Settings → Secrets**, add `NVIDIA_API_KEY = "nvapi-..."` so visitors can use the app without their own key.

## Project structure

```
app.py          Streamlit UI: layout, chat state, streaming, sources
backend.py      RAG pipeline: caption loading, chunking, embeddings, Chroma, LLM calls
requirements.txt
.streamlit/     config + secrets template
```

## Known limitations

- Only works on videos that have captions (manual or auto-generated).
- YouTube sometimes blocks transcript requests from cloud-provider IPs, so the hosted demo can fail on videos that work locally.
- The summary covers only the first ~10k characters of long transcripts.
