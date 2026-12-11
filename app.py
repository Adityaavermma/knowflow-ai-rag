"""KnowFlow AI - Streamlit chat interface.

    streamlit run app.py

Then open the URL Streamlit prints (usually http://localhost:8501).
"""
from __future__ import annotations

from pathlib import Path

import streamlit as st

from knowflow import config
from knowflow.ingest import ingest
from knowflow.loaders import list_document_files
from knowflow.rag import KnowFlowRAG

st.set_page_config(page_title="KnowFlow AI", page_icon="📚", layout="wide")


@st.cache_resource(show_spinner="Opening the vector store...")
def get_rag() -> KnowFlowRAG:
    """Created once per server process and shared by every rerun (Streamlit reruns the
    whole script on each interaction, so anything expensive must be cached)."""
    rag = KnowFlowRAG()
    if rag.vs._collection.count() == 0:              # first launch: build the index
        ingest()
    return rag


def run_ingest(reset: bool = False) -> None:
    with st.spinner("Parsing, chunking and embedding documents..."):
        summary = ingest(reset=reset)
    st.sidebar.success(f"added {len(summary['added'])}, updated {len(summary['updated'])}, "
                       f"skipped {len(summary['skipped'])}, removed {len(summary['removed'])} "
                       f"-> {summary['total_chunks_in_store']} chunks")
    get_rag.clear()                                   # reload with the new index


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.title("📚 KnowFlow AI")
    rag = get_rag()
    if rag.gemini:
        st.caption(f"Mode: **{rag.mode}** · embeddings `{config.GEMINI_EMBED_MODEL}`")
    else:
        st.warning("Offline mode: no GOOGLE_API_KEY found. Retrieval uses local lexical "
                   "embeddings and answers are extracted sentences, not generated.")
    k = st.slider("Chunks to retrieve (k)", min_value=1, max_value=8, value=config.TOP_K)

    st.subheader("Documents")
    uploads = st.file_uploader("Add .md, .txt or .pdf files", type=["md", "txt", "pdf"],
                               accept_multiple_files=True)
    if uploads and st.button("Ingest uploaded files", type="primary"):
        for up in uploads:
            target = config.DOCS_DIR / Path(up.name).name        # .name strips any folder path
            target.write_bytes(up.getbuffer())
        run_ingest()
    if st.button("Re-scan docs folder"):
        run_ingest()

    files = list_document_files()
    st.caption(f"{len(files)} files · {rag.vs._collection.count()} chunks indexed")
    for f in files:
        st.markdown(f"- `{f.name}`")

# ------------------------------------------------------------------ chat
st.header("Ask your documents")
st.caption("Answers cite their sources like [1]. Expand *Sources* to see the exact passages used.")

if "history" not in st.session_state:
    st.session_state.history = []          # list of Answer objects


def render(answer) -> None:
    with st.chat_message("user"):
        st.write(answer.question)
    with st.chat_message("assistant"):
        st.markdown(answer.text)
        with st.expander(f"Sources ({len(answer.sources)})"):
            for s in answer.sources:
                st.markdown(f"**{s.label}** · similarity `{s.score:.3f}`")
                st.text(s.text[:1200])


for past in st.session_state.history:
    render(past)

if question := st.chat_input("e.g. How many days of annual leave do I get?"):
    with st.spinner("Retrieving and answering..."):
        answer = rag.ask(question, k=k)
    st.session_state.history.append(answer)
    render(answer)
