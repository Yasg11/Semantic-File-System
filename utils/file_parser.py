import os
from pypdf import PdfReader
from docx import Document

def extract_text(file_path: str) -> str:
    """
    Extract text from supported file types.
    Supports: .txt, .pdf, .docx
    """
    _, extension = os.path.splitext(file_path)
    extension = extension.lower()

    if extension == ".txt":
        with open(file_path, "r", encoding="utf-8") as file:
            return file.read()

    elif extension == ".pdf":
        reader = PdfReader(file_path)
        text = ""
        for page in reader.pages:
            text += page.extract_text() or ""
        return text

    elif extension == ".docx":
        doc = Document(file_path)
        return "\n".join([para.text for para in doc.paragraphs])

    else:
        raise ValueError(f"Unsupported file type: {extension}")