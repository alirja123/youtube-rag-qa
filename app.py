import os
import shutil

import streamlit as st

from backend import (
    VECTOR_DB_DIR,
    TranscriptUnavailable,
    extract_key_moments,
    extract_video_id,
    format_ts,
    run_agent,
    list_chat_models,
    run_rag,
    summarize_video,
)

# Copy optional proxy credentials from Streamlit secrets into env vars, where the
# backend looks for them (keeps backend.py free of Streamlit imports).
for _name in ("WEBSHARE_PROXY_USERNAME", "WEBSHARE_PROXY_PASSWORD", "PROXY_URL"):
    try:
        if _name in st.secrets and not os.getenv(_name):
            os.environ[_name] = str(st.secrets[_name])
    except Exception:  # no secrets file configured
        break


st.set_page_config(page_title="YouTube Q&A", layout="wide")

st.title("🎥 YouTube Video Q&A")
st.caption("Ask questions about any caption-enabled YouTube video. Answers cite timestamped transcript chunks.")

# Initialize session state for messages and current URL
if "messages" not in st.session_state:
    st.session_state.messages = []
if "current_url" not in st.session_state:
    st.session_state.current_url = ""
if "transcript_text" not in st.session_state:
    st.session_state.transcript_text = ""
if "captions_blocked" not in st.session_state:
    st.session_state.captions_blocked = False


def handle_transcript_error(err: TranscriptUnavailable) -> None:
    """Show why captions failed; if YouTube blocked us, open the paste box."""
    if err.blocked:
        st.session_state.captions_blocked = True
        st.rerun()
    st.warning(f"⚠️ {err}")

# -------- Sidebar --------
st.sidebar.header("Controls")
def _secret_key() -> str:
    """Optional server-side key from .streamlit/secrets.toml or Streamlit Cloud secrets."""
    try:
        return st.secrets.get("NVIDIA_API_KEY", "")
    except Exception:  # no secrets file configured
        return ""

user_key = st.sidebar.text_input(
    "Nvidia API Key",
    type="password",
    help="Get a free key at build.nvidia.com. Leave blank to use the app's demo key, if one is configured.",
)
nvidia_api_key = (user_key or _secret_key()).strip()  # pasted keys often carry spaces/newlines


def show_llm_error(err: Exception) -> None:
    """Turn NVIDIA auth errors into something actionable."""
    msg = str(err)
    if "[401]" in msg or "[403]" in msg:
        st.error(
            f"NVIDIA rejected the request for **{model_name}** ({msg.splitlines()[0]}). "
            "Your key may be invalid or expired, or it may not have access to this model. "
            "Try a different model in the sidebar, or create a new key at build.nvidia.com."
        )
    else:
        st.error(f"Error: {msg}")


@st.cache_data(ttl=3600, show_spinner=False)
def _models() -> list[str]:
    return list_chat_models()


model_name = st.sidebar.selectbox(
    "Select Nvidia Model",
    _models(),
    index=0,
    help="Loaded live from NVIDIA's catalog, so retired models disappear automatically.",
)
answer_mode = st.sidebar.radio(
    "Answer mode",
    ["Standard RAG", "Agent (tool calling)"],
    help=(
        "Standard RAG retrieves the top 8 transcript chunks and answers in one call (fast, streamed). "
        "Agent mode lets the model call search_transcript / get_segment tools as many times as it "
        "needs before answering, and shows each call."
    ),
)
show_sources = st.sidebar.checkbox("Show Sources", True)

if st.sidebar.button("Clear History"):
    st.session_state.messages = []
    st.rerun()

if st.sidebar.button("Clear Vector Cache"):
    if VECTOR_DB_DIR.exists():
        shutil.rmtree(VECTOR_DB_DIR)
        VECTOR_DB_DIR.mkdir(exist_ok=True)
        st.sidebar.success("Cache cleared!")
    else:
        st.sidebar.info("Cache is already empty")

# -------- Layout --------
col1, col2 = st.columns([3, 2])

with col1:
    youtube_url = st.text_input(
        "YouTube URL",
        placeholder="https://www.youtube.com/watch?v=..."
    )

    if youtube_url != st.session_state.current_url:
        st.session_state.current_url = youtube_url
        st.session_state.messages = []  # Reset chat for new video
        st.session_state.transcript_text = ""
        st.session_state.captions_blocked = False

    if youtube_url:
        st.video(youtube_url)

    if st.session_state.captions_blocked and not st.session_state.transcript_text.strip():
        st.info(
            "**YouTube blocked the automatic caption download from this server.** "
            "Paste the transcript below and ask again. It takes about 10 seconds."
        )

    with st.expander(
        "📋 Paste transcript manually",
        expanded=st.session_state.captions_blocked,
    ):
        st.markdown(
            "On YouTube: open the video, click **…more** under the description, then "
            "**Show transcript**. Select all of the text in the panel, copy it, and paste "
            "it here. Timestamps are kept, so source citations still link to the right moment."
        )
        st.text_area(
            "Transcript",
            key="transcript_text",
            height=180,
            placeholder="0:00\nWelcome back to the channel...\n0:04\nToday we're looking at...",
            label_visibility="collapsed",
        )

summarize_clicked = st.sidebar.button("Summarize Video")
moments_clicked = st.sidebar.button("Key moments", help="Structured output: chapters as schema-validated JSON, each grounded to a real timestamp.")


def ts_link(video_id: str, seconds) -> str:
    return f"[{format_ts(seconds)}](https://www.youtube.com/watch?v={video_id}&t={int(seconds)}s)"


def render_sources(sources, video_id: str) -> None:
    with st.expander(f"Sources ({len(sources)})"):
        for i, doc in enumerate(sources, 1):
            start = doc.metadata.get("start_seconds")
            stamp = f"**{ts_link(video_id, start)}**: " if start is not None else ""
            st.markdown(f"{i}. {stamp}{doc.page_content[:300]}...")


def render_steps(steps) -> None:
    with st.expander(f"🛠 Tool calls ({len(steps)})"):
        for i, s in enumerate(steps, 1):
            args = ", ".join(f"{k}={v!r}" for k, v in s["args"].items())
            n = s["output"].count("\n[") + (1 if s["output"].startswith("[") else 0)
            st.markdown(f"{i}. `{s['tool']}({args})` → {n} passage(s)")


def run_sidebar_action(label: str, spinner: str, fn) -> None:
    """Shared flow for the Summarize / Key moments buttons."""
    if not nvidia_api_key:
        st.error("Please enter your Nvidia API Key in the sidebar.")
        return
    if not youtube_url:
        st.warning("Please enter a YouTube URL first")
        return
    try:
        with st.spinner(spinner):
            content = fn()
        content = content.strip() or f"_The model returned an empty {label.lower()}. Try again or pick a different model._"
        with chat_container:
            with st.chat_message("assistant"):
                st.markdown(f"### {label}\n{content}")
        st.session_state.messages.append({"role": "assistant", "content": f"### {label}\n{content}"})
    except TranscriptUnavailable as e:
        handle_transcript_error(e)
    except Exception as e:
        show_llm_error(e)


with col2:
    st.subheader("Chat with Video")
    chat_container = st.container(height=500)
    with chat_container:
        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])

    if summarize_clicked:
        run_sidebar_action("Video Summary", "Summarizing video...", lambda: summarize_video(
            youtube_url, api_key=nvidia_api_key, model_name=model_name,
            transcript_text=st.session_state.transcript_text,
        ))

    if moments_clicked:
        def _moments_md() -> str:
            moments = extract_key_moments(
                youtube_url, api_key=nvidia_api_key, model_name=model_name,
                transcript_text=st.session_state.transcript_text,
            )
            vid = extract_video_id(youtube_url)
            return "\n".join(f"- **{ts_link(vid, m.start_seconds)}** {m.title}: {m.summary}" for m in moments)
        run_sidebar_action("Key moments", "Extracting key moments...", _moments_md)

    if query := st.chat_input("Ask a question about the video"):
        if not youtube_url:
            st.warning("Please enter a YouTube URL first")
        elif not nvidia_api_key:
            st.error("Please enter your Nvidia API Key in the sidebar.")
        else:
            with chat_container:
                with st.chat_message("user"):
                    st.markdown(query)
            st.session_state.messages.append({"role": "user", "content": query})
            common = dict(
                api_key=nvidia_api_key,
                chat_history=st.session_state.messages[:-1],
                model_name=model_name,
                transcript_text=st.session_state.transcript_text,
            )
            video_id = extract_video_id(youtube_url)
            try:
                with chat_container:
                    with st.chat_message("assistant"):
                        if answer_mode.startswith("Agent"):
                            with st.spinner("Agent is searching the transcript..."):
                                response, steps, sources = run_agent(youtube_url, query, **common)
                            st.markdown(response or "_The agent returned no answer. Try again._")
                            render_steps(steps)
                        else:
                            with st.spinner("Thinking..."):
                                stream, sources = run_rag(youtube_url, query, streaming=True, **common)
                            response = st.write_stream(stream)
                        if not (response or "").strip():
                            response = (
                                "_The model returned no answer. Reasoning models can spend "
                                "their whole token budget thinking. Try again, or pick a "
                                "different model in the sidebar._"
                            )
                            st.markdown(response)
                        if show_sources and sources:
                            render_sources(sources, video_id)
                st.session_state.messages.append({"role": "assistant", "content": response})
            except TranscriptUnavailable as e:
                st.session_state.messages.pop()  # drop the unanswered question
                handle_transcript_error(e)
            except Exception as e:
                st.session_state.messages.pop()
                show_llm_error(e)
