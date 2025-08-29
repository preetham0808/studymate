# StudyMate – PDF Q&A (RAG) Starter

A minimal, copy‑paste friendly implementation of the **StudyMate** project: upload one or more PDFs, ask questions in natural language, get grounded answers with cited source chunks — all in Streamlit.

## 1) Setup

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
cp .env.example .env
# Then open .env and fill IBM_API_KEY + IBM_PROJECT_ID (+ IBM_URL if needed)
```

## 2) Run
```bash
streamlit run streamlit_app.py
```

## 3) What’s inside
- `studymate/pdf_utils.py` – fast PDF → text (PyMuPDF)
- `studymate/chunking.py` – 500-word chunks with 100-word overlap
- `studymate/embeddings_index.py` – SentenceTransformers + FAISS (cosine)
- `studymate/retriever.py` – simple retrieval wrapper
- `studymate/watsonx_client.py` – IBM watsonx.ai client (Mixtral-8x7B-Instruct)
- `studymate/rag.py` – prompt builder + answer pipeline
- `streamlit_app.py` – polished UI with history + transcript download

## 4) Notes
- If FAISS install fails on some systems, try: `pip install faiss-cpu --only-binary :all:`
- If your IBM SDK version differs, see inline comments in `watsonx_client.py` and adjust the Model invocation accordingly.
- To use another LLM provider, replace `WatsonxClient` with your own class, keeping the same `.generate(prompt)` method.
