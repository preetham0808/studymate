# Lightweight package exports. Import heavy modules lazily in user code.
from .pdf_utils import extract_text_from_pdf
from .chunking import chunk_text
from .rag import build_prompt, answer_question
from .watsonx_client import get_best_client
# Note: To use Retriever or EmbeddingIndex import them explicitly: from studymate.retriever import Retriever
