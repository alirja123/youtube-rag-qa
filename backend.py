"""RAG backend: fetch YouTube captions, embed into Chroma, answer with an NVIDIA-hosted LLM."""

import re
from functools import lru_cache
from pathlib import Path
from langchain_nvidia_ai_endpoints import ChatNVIDIA
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.document_loaders import YoutubeLoader
from langchain_community.document_loaders.youtube import TranscriptFormat

# Per-video Chroma stores are cached here (git-ignored; ephemeral on Streamlit Cloud).
VECTOR_DB_DIR = Path(__file__).parent / "vector_db"

@lru_cache(maxsize=1)  # load the sentence-transformer once per process, not per question
def get_embeddings():
    return HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

def get_llm(api_key, model_name="meta/llama-3.1-8b-instruct"):
    if not api_key:
        raise ValueError("NVIDIA API Key is missing. Please enter it in the sidebar.")
    return ChatNVIDIA(
        model=model_name,
        temperature=0.2,
        api_key=api_key
    )

def extract_video_id(url: str) -> str:
    regex = r"(?:youtube\.com\/(?:[^\/]+\/.+\/|(?:v|e(?:mbed)?)\/|shorts\/|.*[?&]v=)|youtu\.be\/)([^\"&?\/\s]{11})"
    match = re.search(regex, url)
    if match:
        return match.group(1)
    raise ValueError("Could not extract a valid 11-character Video ID.")

def load_captions(video_id: str) -> list[Document]:
    try:
        # 30-second transcript chunks carry `start_seconds` metadata, which the UI
        # turns into clickable timestamp citations.
        loader = YoutubeLoader(
            video_id=video_id,
            add_video_info=False,
            transcript_format=TranscriptFormat.CHUNKS,
            chunk_size_seconds=30,
        )
        docs = loader.load()
    except Exception as e:
        raise ValueError(
            f"Failed to fetch captions for video '{video_id}'. "
            f"Ensure it has subtitles enabled. Error: {e}"
        )
    if not docs or not any(d.page_content.strip() for d in docs):
        raise ValueError(f"No captions found for video '{video_id}'.")
    return docs

def summarize_video(youtube_url: str, api_key: str, model_name="meta/llama-3.1-8b-instruct"):
    video_id = extract_video_id(youtube_url)
    docs = load_captions(video_id)
    full_text = " ".join([d.page_content for d in docs])[:10000]
    llm = get_llm(api_key, model_name)
    summary_prompt = f"Summarize this YouTube transcript concisely and highlight the key takeaways:\n\n{full_text}"
    return llm.invoke(summary_prompt).content

def run_rag(youtube_url: str, query: str, api_key: str, chat_history: list = None, model_name="meta/llama-3.1-8b-instruct", streaming=False):
    video_id = extract_video_id(youtube_url)
    db_dir = VECTOR_DB_DIR / video_id
    db_dir.mkdir(parents=True, exist_ok=True)

    if any(db_dir.iterdir()) if db_dir.exists() else False:
        vectordb = Chroma(persist_directory=str(db_dir), embedding_function=get_embeddings())
    else:
        docs = load_captions(video_id)
        splitter = RecursiveCharacterTextSplitter(chunk_size=700, chunk_overlap=100)
        split_docs = splitter.split_documents(docs)
        vectordb = Chroma.from_documents(split_docs, embedding=get_embeddings(), persist_directory=str(db_dir))

    retriever = vectordb.as_retriever(search_kwargs={"k": 8})
    retrieved_docs = retriever.invoke(query)
    context = "\n".join(d.page_content for d in retrieved_docs)
    
    # Convert chat history to LangChain messages
    messages = [
        SystemMessage(content=f"You are an expert teacher helping a student understand a video. Use the provided context to answer questions. Context:\n{context}")
    ]
    
    if chat_history:
        for msg in chat_history:
            if msg["role"] == "user":
                messages.append(HumanMessage(content=msg["content"]))
            else:
                messages.append(AIMessage(content=msg["content"]))
    
    messages.append(HumanMessage(content=query))

    llm = get_llm(api_key, model_name)
    
    if streaming:
        return llm.stream(messages), retrieved_docs
    else:
        return llm.invoke(messages).content, retrieved_docs
