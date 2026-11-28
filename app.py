"""RAG College Assistant - Streamlit chat UI."""

import html
import io
import os
import time
import zipfile
from datetime import datetime
from pathlib import Path
from xml.etree import ElementTree

import streamlit as st
from dotenv import load_dotenv


APP_DIR = Path(__file__).resolve().parent
DOCUMENT_PATH = APP_DIR.parent / "College_Regulations_and_Student_Data.pdf"
EMBEDDING_MODELS = ["all-MiniLM-L6-v2", "BAAI/bge-small-en-v1.5"]
LLM_MODELS = ["gemini-3.5-flash-lite", "gemini-3.6-flash"]
SUGGESTIONS = [
    "What is the minimum attendance required?",
    "What are the exam fee payment deadlines?",
    "How does the grading system work?",
    "What are the hostel rules?",
]

load_dotenv(APP_DIR / ".env")

st.set_page_config(
    page_title="College Assistant",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    #MainMenu, footer {visibility: hidden;}
    .block-container {padding-top: 1.5rem; max-width: 900px;}
    .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {
        background: #0b1b35 !important;
        color: #f8fafc !important;
    }
    [data-testid="stHeader"], [data-testid="stBottomBlockContainer"] {
        background: #0b1b35 !important;
    }
    [data-testid="stSidebar"] {
        background: #10284a;
        border-right: 1px solid #294567;
    }
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"],
    [data-testid="stSidebar"] [data-testid="stCaptionContainer"],
    [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] [data-testid="stWidgetLabel"] {
        color: #f8fafc !important;
    }
    .hero {
        background: linear-gradient(135deg, #1e3a8a 0%, #4f46e5 100%);
        padding: 1.4rem 1.6rem;
        border-radius: 16px;
        color: white;
        margin-bottom: 1.2rem;
    }
    .hero h1 {margin: 0; font-size: 1.6rem; color: white !important;}
    .hero p {margin: .3rem 0 0; color: #e0e7ff !important; font-size: .95rem;}
    .source-card {
        background: rgba(148, 163, 184, .1);
        border-left: 4px solid #818cf8;
        color: #f8fafc;
        padding: .6rem .8rem;
        border-radius: 8px;
        margin-bottom: .5rem;
        font-size: .85rem;
    }
    .badge {
        display: inline-block;
        padding: 2px 10px;
        border-radius: 999px;
        background: rgba(129, 140, 248, .2);
        color: #c7d2fe;
        font-size: .75rem;
        margin-right: 6px;
    }
    [data-testid="stChatMessage"] {
        border-radius: 14px;
        padding: .8rem 1rem;
        background: rgba(30, 58, 138, .14) !important;
    }
    [data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] * {
        color: #f8fafc !important;
    }
    [data-testid="stExpander"],
    [data-testid="stExpander"] details,
    [data-testid="stExpander"] summary,
    [data-testid="stExpander"] div[role="region"] {
        background: #10284a !important;
        color: #f8fafc !important;
        border-color: #3b5578 !important;
    }
    [data-testid="stExpander"] [data-testid="stMarkdownContainer"] * {
        color: #f8fafc !important;
    }
    [data-testid="stButton"] button {
        color: #f8fafc !important;
        background: #17365e !important;
        border: 1px solid #3b5578 !important;
    }
    [data-testid="stButton"] button:hover {
        background: #244b7a !important;
        border-color: #819bc0 !important;
    }
    [data-testid="stChatInput"] {
        background: #10284a !important;
        border: 1px solid #3b5578;
    }
    [data-testid="stChatInput"] textarea {
        color: #ffffff !important;
        -webkit-text-fill-color: #ffffff !important;
        background: transparent !important;
    }
    [data-testid="stChatInput"] textarea::placeholder {
        color: #b8c8dc !important;
        opacity: 1;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def _read_document_pages(name: str, extension: str, content: bytes):
    if extension == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(content))
        return [
            (page_number, page.extract_text() or "")
            for page_number, page in enumerate(reader.pages, start=1)
        ]
    if extension == ".txt":
        return [(1, content.decode("utf-8-sig"))]
    if extension == ".docx":
        namespace = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
        with zipfile.ZipFile(io.BytesIO(content)) as archive:
            root = ElementTree.fromstring(archive.read("word/document.xml"))
        paragraphs = []
        for paragraph in root.iter(f"{namespace}p"):
            text = "".join(
                node.text or "" for node in paragraph.iter(f"{namespace}t")
            )
            if text.strip():
                paragraphs.append(text)
        return [("n/a", "\n".join(paragraphs))]
    raise ValueError(f"Unsupported document type for {name}.")


@st.cache_resource(show_spinner="Loading models and vector store...")
def _load_vector_store(
    embedding_model: str,
    uploaded_documents: tuple[tuple[str, str, bytes], ...],
):
    import faiss
    import numpy as np
    from sentence_transformers import SentenceTransformer

    if not DOCUMENT_PATH.is_file():
        raise FileNotFoundError(f"College PDF not found: {DOCUMENT_PATH}")

    documents = [
        (
            DOCUMENT_PATH.name,
            DOCUMENT_PATH.suffix.lower(),
            DOCUMENT_PATH.read_bytes(),
        ),
        *uploaded_documents,
    ]
    chunks = []
    sources = []
    for name, extension, content in documents:
        pages = _read_document_pages(name, extension, content)
        for page_number, page_text in pages:
            for start in range(0, len(page_text), 450):
                chunk = page_text[start : start + 500].strip()
                if chunk:
                    chunks.append(chunk)
                    sources.append(
                        {
                            "file": name,
                            "page": page_number,
                            "snippet": chunk[:250],
                        }
                    )

    if not chunks:
        raise ValueError("No readable text was found in the selected documents.")

    model = SentenceTransformer(embedding_model)
    embeddings = np.asarray(model.encode(chunks), dtype="float32")
    index = faiss.IndexFlatL2(embeddings.shape[1])
    index.add(embeddings)
    return {"model": model, "index": index, "chunks": chunks, "sources": sources}


def load_rag_pipeline(
    embedding_model: str,
    llm_model: str,
    uploaded_documents: tuple[tuple[str, str, bytes], ...],
):
    vector_store = _load_vector_store(embedding_model, uploaded_documents)
    return {**vector_store, "llm_model": llm_model}


def get_answer(
    question: str,
    history: list,
    pipeline,
    top_k: int,
    temperature: float,
):
    import numpy as np
    from google import genai

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY is missing. Add it to rag_college_assistant/.env."
        )

    query_embedding = np.asarray(
        pipeline["model"].encode([question]),
        dtype="float32",
    )
    result_count = min(top_k, len(pipeline["chunks"]))
    _, indices = pipeline["index"].search(query_embedding, result_count)
    matched_indices = [int(index) for index in indices[0] if index >= 0]
    context = "\n\n".join(
        f"[{pipeline['sources'][index]['file']}, page "
        f"{pipeline['sources'][index]['page']}]\n{pipeline['chunks'][index]}"
        for index in matched_indices
    )
    sources = [pipeline["sources"][index] for index in matched_indices]
    conversation = "\n".join(
        f"{'Student' if message['role'] == 'user' else 'Assistant'}: "
        f"{message['content']}"
        for message in history[-6:]
        if message["role"] in {"user", "assistant"}
        and not message.get("is_error")
    )
    prompt = f"""You are a helpful college assistant.
Answer using ONLY the retrieved document context. If the answer is not present,
say that the information is not available in the uploaded documents.
Use conversation history only to interpret follow-up questions, not as a source
of facts.

Retrieved document context:
{context}

Conversation history:
{conversation or "(No previous conversation.)"}

Question:
{question}

Answer:"""
    client = genai.Client(
        api_key=api_key,
        http_options=genai.types.HttpOptions(timeout=60000),
    )
    response_stream = client.models.generate_content_stream(
        model=pipeline["llm_model"],
        contents=prompt,
        config=genai.types.GenerateContentConfig(temperature=temperature),
    )
    answer = "".join(response.text or "" for response in response_stream)
    if not answer.strip():
        raise ValueError("Gemini returned an empty answer.")
    return answer, sources


def stream_text(text: str):
    for word in text.split(" "):
        yield word + " "
        time.sleep(0.02)


if "messages" not in st.session_state:
    st.session_state.messages = []
if "pending" not in st.session_state:
    st.session_state.pending = None


def render_sources(sources):
    if not sources:
        return
    with st.expander(f"📚 Sources ({len(sources)})"):
        for source in sources:
            file_name = html.escape(str(source.get("file", "unknown")))
            page_number = html.escape(str(source.get("page", "-")))
            snippet = html.escape(str(source.get("snippet", "")))
            st.markdown(
                f"""<div class="source-card">
                <b>{file_name}</b> · page {page_number}<br>{snippet}</div>""",
                unsafe_allow_html=True,
            )


with st.sidebar:
    st.markdown("## 🎓 College Assistant")
    st.caption("Ask about rules, attendance, exams and student information.")
    st.divider()

    st.markdown("### ⚙️ Model settings")
    embedding_model = st.selectbox("Embedding model", EMBEDDING_MODELS)
    llm_model = st.selectbox("LLM", LLM_MODELS)
    top_k = st.slider("Documents to retrieve (top-k)", 1, 10, 4)
    temperature = st.slider("Temperature", 0.0, 1.0, 0.2, 0.05)
    show_sources = st.toggle("Show sources", value=True)

    st.divider()
    st.markdown("### 📄 Knowledge base")
    st.caption(f"Included document: {DOCUMENT_PATH.name}")
    uploaded_files = st.file_uploader(
        "Add documents",
        type=["pdf", "txt", "docx"],
        accept_multiple_files=True,
    )
    if uploaded_files:
        st.success(f"{len(uploaded_files)} additional file(s) selected.")
    uploaded_documents = tuple(
        (
            uploaded_file.name,
            Path(uploaded_file.name).suffix.lower(),
            uploaded_file.getvalue(),
        )
        for uploaded_file in uploaded_files
    )

    st.divider()
    clear_column, export_column = st.columns(2)
    if clear_column.button("🗑️ Clear chat", use_container_width=True):
        st.session_state.messages = []
        st.session_state.pending = None
        st.rerun()
    if st.session_state.messages:
        export = "\n\n".join(
            f"{message['role'].upper()}: {message['content']}"
            for message in st.session_state.messages
        )
        export_column.download_button(
            "💾 Export",
            export,
            file_name="college_chat.txt",
            use_container_width=True,
        )

st.markdown(
    """
    <div class="hero">
        <h1>🎓 College Assistant</h1>
        <p>Answers from your college documents, with source references.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

if not st.session_state.messages:
    st.markdown("#### 💡 Try asking")
    columns = st.columns(2)
    for index, suggestion in enumerate(SUGGESTIONS):
        if columns[index % 2].button(
            suggestion,
            key=f"suggestion_{index}",
            use_container_width=True,
        ):
            st.session_state.pending = suggestion
            st.rerun()

for message in st.session_state.messages:
    avatar = "🧑‍🎓" if message["role"] == "user" else "🤖"
    with st.chat_message(message["role"], avatar=avatar):
        st.markdown(message["content"])
        if message["role"] == "assistant":
            if show_sources:
                render_sources(message.get("sources"))
            if message.get("meta"):
                st.caption(message["meta"])

user_input = st.chat_input("Ask anything about your college...")
question = user_input or st.session_state.pending
st.session_state.pending = None

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user", avatar="🧑‍🎓"):
        st.markdown(question)

    with st.chat_message("assistant", avatar="🤖"):
        try:
            pipeline = load_rag_pipeline(
                embedding_model,
                llm_model,
                uploaded_documents,
            )
            started_at = time.time()
            with st.spinner("Searching your college documents and drafting an answer..."):
                answer, sources = get_answer(
                    question,
                    st.session_state.messages[:-1],
                    pipeline,
                    top_k,
                    temperature,
                )
            st.write_stream(stream_text(answer))
            if show_sources:
                render_sources(sources)
            elapsed = time.time() - started_at
            meta = (
                f"{llm_model} · {embedding_model} · {elapsed:.1f}s · "
                f"{datetime.now():%H:%M}"
            )
            st.caption(meta)
            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": answer,
                    "sources": sources,
                    "meta": meta,
                }
            )
        except Exception as error:
            api_key = os.getenv("GEMINI_API_KEY", "")
            details = str(error).replace(api_key, "[redacted]") if api_key else str(error)
            error_message = (
                "I couldn't answer that. Check your API key, connection, and "
                f"selected model, then try again.\n\nDetails: {details}"
            )
            st.error(error_message)
            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": error_message,
                    "is_error": True,
                }
            )
