import io, datetime, os
import streamlit as st
from studymate.pdf_utils import extract_text_from_pdf
from studymate.chunking import chunk_text
from studymate.retriever import Retriever
from studymate.watsonx_client import get_best_client
from studymate.rag import answer_question

st.set_page_config(page_title="StudyMate", layout="wide")

st.title("StudyMate — Document Q&A (Demo)")
st.write("Upload a PDF, index it, then ask questions. This starter app uses a local sentence-transformers index and a pluggable LLM client (OpenAI / IBM watsonx.ai / dummy).")

if "docs" not in st.session_state:
    st.session_state.docs = []
if "history" not in st.session_state:
    st.session_state.history = []

uploaded = st.file_uploader("Upload a PDF to index", type=["pdf"])
if uploaded is not None:
    data = uploaded.read()
    text = extract_text_from_pdf(data)
    chunks = chunk_text(text, chunk_size=400, overlap=80)
    docs = [{"id": c["id"], "text": c["text"], "meta": {"source": uploaded.name, "start": c['start'], "end": c['end']}} for c in chunks]
    st.session_state.docs = docs
    st.success(f"Indexed {len(docs)} chunks from {uploaded.name}")

if st.session_state.docs:
    st.subheader("Ask a question")
    question = st.text_input("Question", "")
    if st.button("Get Answer"):
        retriever = Retriever(st.session_state.docs)
        llm = get_best_client()
        answer, contexts = answer_question(question, retriever, llm)
        st.markdown("**Answer:**")
        st.write(answer)
        st.markdown("**Top contexts:**")
        for c in contexts:
            st.write(f"- (score: {c.get('score'):.4f}) {c['text'][:400]}...")
        # save history
        st.session_state.history.insert(0, {"q": question, "a": answer, "ts": datetime.datetime.now().isoformat()})
    if st.session_state.history:
        st.subheader("Recent Q&A")
        for item in st.session_state.history[:5]:
            st.write(f"Q: {item['q']}")
            st.write(f"A: {item['a']}")
