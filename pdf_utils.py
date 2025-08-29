import fitz  # PyMuPDF
from typing import Union

def extract_text_from_pdf(file_bytes: Union[bytes, bytearray]) -> str:
    """Extract all visible text from a PDF byte stream, preserving reading order."""
    text_parts = []
    with fitz.open(stream=file_bytes, filetype="pdf") as doc:
        for page in doc:
            text_parts.append(page.get_text("text"))
    return "\n".join(text_parts)
