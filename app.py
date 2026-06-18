import os
import hashlib
import tempfile
import streamlit as st
from dotenv import load_dotenv
from src.document_loader import load_document, chunk_text
from src.vector_store import VectorStore
from src.rag_chain import stream_answer

load_dotenv()

st.set_page_config(
    page_title="RAG Document Assistant",
    page_icon="📄",
    layout="wide",
)

st.title("📄 RAG Document Assistant")
st.caption("Upload documents and chat with them using AI — powered by Claude + ChromaDB")


@st.cache_resource
def get_vector_store():
    return VectorStore(persist_dir="chroma_db")


vector_store = get_vector_store()

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "indexed_docs" not in st.session_state:
    st.session_state.indexed_docs = []


with st.sidebar:
    st.header("Upload Documents")
    uploaded_files = st.file_uploader(
        "Supported: PDF, DOCX, TXT, MD",
        type=["pdf", "docx", "txt", "md"],
        accept_multiple_files=True,
    )

    if uploaded_files:
        for uploaded_file in uploaded_files:
            file_bytes = uploaded_file.read()
            doc_id = hashlib.md5(file_bytes).hexdigest()

            if doc_id not in st.session_state.indexed_docs:
                with st.spinner(f"Indexing {uploaded_file.name}..."):
                    suffix = os.path.splitext(uploaded_file.name)[1]
                    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                        tmp.write(file_bytes)
                        tmp_path = tmp.name

                    try:
                        raw_text = load_document(tmp_path)
                        chunks = chunk_text(raw_text)
                        vector_store.add_document(doc_id, chunks, uploaded_file.name)
                        st.session_state.indexed_docs.append(doc_id)
                        st.success(f"Indexed: {uploaded_file.name} ({len(chunks)} chunks)")
                    except Exception as e:
                        st.error(f"Failed to index {uploaded_file.name}: {e}")
                    finally:
                        os.unlink(tmp_path)

    st.divider()

    if st.button("Clear All Documents & Chat", type="secondary"):
        vector_store.clear()
        st.session_state.chat_history = []
        st.session_state.indexed_docs = []
        st.rerun()

    if st.session_state.indexed_docs:
        st.success(f"{len(st.session_state.indexed_docs)} document(s) indexed")
    else:
        st.info("No documents indexed yet.")


for message in st.session_state.chat_history:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])


if not os.getenv("ANTHROPIC_API_KEY"):
    st.warning("Set ANTHROPIC_API_KEY in your .env file to enable chat.")
elif not st.session_state.indexed_docs:
    st.info("Upload at least one document from the sidebar to start chatting.")
else:
    if prompt := st.chat_input("Ask anything about your documents..."):
        st.session_state.chat_history.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            response_placeholder = st.empty()
            full_response = ""

            for chunk in stream_answer(
                query=prompt,
                vector_store=vector_store,
                chat_history=st.session_state.chat_history[:-1],
            ):
                full_response += chunk
                response_placeholder.markdown(full_response + "▌")

            response_placeholder.markdown(full_response)

        st.session_state.chat_history.append({"role": "assistant", "content": full_response})
