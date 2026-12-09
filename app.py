"""Streamlit chat interface.

Run:
    streamlit run app.py
"""
import streamlit as st

import config
from src.rag import LLMUnavailableError, answer_question, detect_components

st.set_page_config(page_title="Datasheet Assistant", page_icon="🔌", layout="wide")
st.title("🔌 Datasheet Assistant")
st.caption("Ask questions about the component datasheets. Answers cite the excerpts they come from.")


# --- Sidebar: settings -------------------------------------------------------
with st.sidebar:
    st.header("Settings")
    pipeline = st.radio(
        "Parsing pipeline", ["docling", "baseline"],
        help="Docling keeps table structure; baseline uses naive PyPDF text extraction.",
    )
    k = st.slider("Top-k chunks", 1, 15, config.TOP_K)

    components = ["Auto (from question)"] + sorted(p.stem.upper() for p in config.DATA_DIR.glob("*.pdf"))
    component = st.selectbox(
        "Component filter", components,
        help="'Auto' restricts the search to the components named in the question.",
    )
    st.caption(f"LLM: `{config.OLLAMA_MODEL}`  \nEmbeddings: `{config.EMBEDDING_MODEL}`")

    if st.button("Clear chat"):
        st.session_state.messages = []


def render_sources(sources: list[dict]) -> None:
    """Show the retrieved chunks, numbered like the [n] citations in the answer."""
    if not sources:
        return
    with st.expander(f"Sources ({len(sources)} chunks)"):
        for i, src in enumerate(sources, start=1):
            title = f"**[{i}] {src['source']} — page {src['page']}** · {src['chunk_type']}"
            if src["section"]:
                title += f" · *{src['section']}*"
            st.markdown(title)
            if src["chunk_type"] == "table":
                st.markdown(src["content"])  # Markdown tables render as real tables
            else:
                st.text(src["content"])
            st.divider()


# --- Chat history ------------------------------------------------------------
# st.session_state survives reruns (Streamlit re-executes the whole script on
# every interaction), so the conversation is stored there.
if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        render_sources(msg.get("sources", []))


# --- New question ------------------------------------------------------------
question = st.chat_input("e.g. What is the absolute maximum supply voltage of the ADS1115?")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        forced = None if component.startswith("Auto") else component
        detected = [forced] if forced else detect_components(question)
        if detected:
            st.caption("Searching in: " + ", ".join(detected))

        with st.spinner("Searching the datasheets..."):
            try:
                result = answer_question(question, pipeline=pipeline, k=k, component=forced)
            except (ValueError, LLMUnavailableError) as exc:  # empty question, Ollama down / model missing
                st.error(str(exc))
                st.stop()
            except Exception as exc:  # e.g. vector index missing or corrupted
                st.error(f"Unexpected error: {exc}\n\nWas the index built with `python -m src.index`?")
                st.stop()

        # Store plain dicts (not LangChain Documents) so the history stays simple.
        sources = [
            {"source": d.metadata.get("source"), "page": d.metadata.get("page"),
             "chunk_type": d.metadata.get("chunk_type"), "section": d.metadata.get("section", ""),
             "content": d.page_content}
            for d in result["sources"]
        ]
        st.markdown(result["answer"])
        render_sources(sources)

    st.session_state.messages.append({"role": "assistant", "content": result["answer"], "sources": sources})
