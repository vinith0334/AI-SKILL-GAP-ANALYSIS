"""
Module 1: Resume Parser
-----------------------
Extracts clean text from uploaded PDF resumes using PyMuPDF.
Handles invalid files, empty PDFs, password-protected PDFs, and scanned PDFs.
"""

import re
from typing import Any, Dict

try:
    import pymupdf as fitz  # Preferred import in modern PyMuPDF
except ImportError:
    import fitz  # Fallback for older PyMuPDF versions


def clean_extracted_text(raw_text: str) -> str:
    """
    Clean raw PDF text by normalizing spaces and excessive blank lines
    while keeping line structure readable for display and context snippets.
    """
    if not raw_text:
        return ""

    # Replace Windows/Mac line endings with standard newline
    text = raw_text.replace("\r\n", "\n").replace("\r", "\n")

    # Replace tabs and multiple horizontal spaces with a single space
    text = re.sub(r"[ \t]+", " ", text)

    # Collapse 3 or more consecutive newlines into 2 newlines
    text = re.sub(r"\n{3,}", "\n\n", text)

    # Trim spaces at the start and end of each line
    lines = [line.strip() for line in text.split("\n")]
    return "\n".join(lines).strip()


def extract_text_from_pdf(uploaded_file: Any) -> Dict[str, Any]:
    """
    Extract text from a Streamlit UploadedFile object or a binary file-like object.

    Returns a dictionary:
        {
            "success": bool,
            "text": str,
            "page_count": int,
            "word_count": int,
            "error": str
        }
    """
    if uploaded_file is None:
        return {
            "success": False,
            "text": "",
            "page_count": 0,
            "word_count": 0,
            "error": "No file was uploaded. Please upload a PDF resume.",
        }

    # Check filename extension if available (Streamlit UploadedFile has .name)
    file_name = getattr(uploaded_file, "name", "")
    if file_name and not file_name.lower().endswith(".pdf"):
        return {
            "success": False,
            "text": "",
            "page_count": 0,
            "word_count": 0,
            "error": f"Invalid file format ('{file_name}'). Please upload a '.pdf' file.",
        }

    try:
        # Reset pointer if possible, then read bytes
        if hasattr(uploaded_file, "seek"):
            uploaded_file.seek(0)
        file_bytes = uploaded_file.read()
    except Exception as exc:
        return {
            "success": False,
            "text": "",
            "page_count": 0,
            "word_count": 0,
            "error": f"Could not read the uploaded file: {exc}",
        }

    return extract_text_from_pdf_bytes(file_bytes)


def extract_text_from_pdf_bytes(file_bytes: bytes) -> Dict[str, Any]:
    """
    Extract text directly from PDF bytes using PyMuPDF.
    """
    if not file_bytes or len(file_bytes) == 0:
        return {
            "success": False,
            "text": "",
            "page_count": 0,
            "word_count": 0,
            "error": "The uploaded PDF file is empty (0 bytes).",
        }

    # Basic check for PDF header signature
    if not file_bytes.lstrip().startswith(b"%PDF"):
        return {
            "success": False,
            "text": "",
            "page_count": 0,
            "word_count": 0,
            "error": "Invalid PDF file. The file does not appear to be a valid PDF document.",
        }

    try:
        with fitz.open(stream=file_bytes, filetype="pdf") as pdf_doc:
            if pdf_doc.needs_pass:
                return {
                    "success": False,
                    "text": "",
                    "page_count": len(pdf_doc),
                    "word_count": 0,
                    "error": "This PDF is password-protected. Please upload an unlocked PDF resume.",
                }

            page_count = len(pdf_doc)
            if page_count == 0:
                return {
                    "success": False,
                    "text": "",
                    "page_count": 0,
                    "word_count": 0,
                    "error": "The PDF has no pages.",
                }

            pages_text = []
            for page in pdf_doc:
                page_text = page.get_text("text")
                if page_text:
                    pages_text.append(page_text)

            combined_text = clean_extracted_text("\n".join(pages_text))

            if not combined_text:
                return {
                    "success": False,
                    "text": "",
                    "page_count": page_count,
                    "word_count": 0,
                    "error": (
                        "No selectable text was found in this PDF. "
                        "It may be a scanned image PDF. Please upload a text-based PDF resume."
                    ),
                }

            word_count = len(combined_text.split())
            return {
                "success": True,
                "text": combined_text,
                "page_count": page_count,
                "word_count": word_count,
                "error": "",
            }

    except Exception as exc:
        return {
            "success": False,
            "text": "",
            "page_count": 0,
            "word_count": 0,
            "error": f"Failed to parse PDF file: {exc}",
        }


def extract_text_from_pdf_path(pdf_path: str) -> Dict[str, Any]:
    """
    Helper function to extract text from a local PDF file path (useful for testing/sample mode).
    """
    try:
        with open(pdf_path, "rb") as file_obj:
            file_bytes = file_obj.read()
        return extract_text_from_pdf_bytes(file_bytes)
    except FileNotFoundError:
        return {
            "success": False,
            "text": "",
            "page_count": 0,
            "word_count": 0,
            "error": f"File not found: {pdf_path}",
        }
    except Exception as exc:
        return {
            "success": False,
            "text": "",
            "page_count": 0,
            "word_count": 0,
            "error": f"Error reading PDF file: {exc}",
        }
