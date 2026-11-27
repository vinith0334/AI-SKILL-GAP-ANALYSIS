"""
resume_parser.py
----------------
Module for extracting and cleaning text from PDF resumes.
Uses PyMuPDF (pymupdf / fitz) for fast and reliable PDF text extraction.
"""

import re

# Import PyMuPDF safely supporting both modern 'pymupdf' and legacy 'fitz'
try:
    import pymupdf as fitz
except ImportError:
    try:
        import fitz
    except ImportError:
        raise ImportError("PyMuPDF is not installed. Please run: pip install pymupdf")


def extract_text_from_pdf(pdf_source) -> str:
    """
    Extracts plain text from a PDF resume.
    
    Parameters:
        pdf_source: Can be a file path (str), a bytes object,
                    or a Streamlit UploadedFile object.
                    
    Returns:
        str: Extracted plain text from all pages combined.
    """
    if pdf_source is None:
        return ""

    doc = None
    extracted_text = []

    try:
        # Check if input is a Streamlit UploadedFile (has .read() method)
        if hasattr(pdf_source, "read"):
            file_bytes = pdf_source.read()
            # Reset pointer in case it needs to be read again
            if hasattr(pdf_source, "seek"):
                pdf_source.seek(0)
            doc = fitz.open(stream=file_bytes, filetype="pdf")
        elif isinstance(pdf_source, bytes):
            doc = fitz.open(stream=pdf_source, filetype="pdf")
        elif isinstance(pdf_source, str):
            doc = fitz.open(pdf_source)
        else:
            raise ValueError("Unsupported PDF input type.")

        # Iterate through every page in the document
        for page_num in range(len(doc)):
            page = doc.load_page(page_num)
            text = page.get_text("text")
            if text:
                extracted_text.append(text)

        full_text = "\n".join(extracted_text)
        return clean_text(full_text)

    except Exception as e:
        print(f"Error parsing PDF: {e}")
        return ""
    finally:
        if doc is not None:
            doc.close()


def clean_text(text: str) -> str:
    """
    Normalizes extracted text by removing extraneous whitespace, non-printable
    characters, and unifying line breaks, while preserving skill symbols
    such as C++, C#, .NET, Node.js, and CI/CD.
    
    Parameters:
        text (str): Raw input text.
        
    Returns:
        str: Cleaned and normalized text.
    """
    if not text:
        return ""

    # Replace tabs and carriage returns with single spaces
    text = text.replace("\r", " ").replace("\t", " ")

    # Remove non-printable / control characters except newlines
    text = re.sub(r"[^\x20-\x7E\n]", " ", text)

    # Normalize multiple newlines into a single newline
    text = re.sub(r"\n\s*\n+", "\n", text)

    # Normalize multiple consecutive spaces into a single space
    text = re.sub(r"[ ]{2,}", " ", text)

    return text.strip()


if __name__ == "__main__":
    sample_text = "Experienced in Python, C++, and Machine Learning.\n\nWorked with SQL & AWS."
    print("Cleaned text preview:")
    print(clean_text(sample_text))
