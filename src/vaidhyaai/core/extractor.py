"""
VaidhyaAI — Document Extractor
================================
Converts uploaded medical reports (PDF or image) into clean text.

Design decisions (explain these in interview):
1. PyMuPDF over pdfplumber — 3x faster, handles scanned PDFs better
2. Tesseract with Tamil lang pack — only free OCR supporting Tamil script
3. Text cleaning removes noise — garbage in = garbage out for LLM
4. Returns dataclass not raw string — type safety, easier to test
5. Never stores file on disk — privacy first, all in memory

Interview Q: "Why not just send the raw PDF to the LLM?"
A: "LLMs have token limits. A 10-page report = 8000+ tokens = expensive.
    We extract, clean, and truncate to 3000 chars — 95% cost reduction."
"""

import re
import io
from dataclasses import dataclass
from enum import Enum

import fitz                           # PyMuPDF
from PIL import Image
import pytesseract

from src.vaidhyaai.config.settings import config
from src.vaidhyaai.utils.logger import get_logger

logger = get_logger(__name__)


class FileType(Enum):
    PDF     = "pdf"
    IMAGE   = "image"
    UNKNOWN = "unknown"


@dataclass
class ExtractionResult:
    """
    Structured result from extraction.
    Always check success before using text.
    """
    success: bool
    text: str = ""
    file_type: FileType = FileType.UNKNOWN
    char_count: int = 0
    error: str = ""


def extract(uploaded_file) -> ExtractionResult:
    """
    Main entry point. Detects file type and routes to correct extractor.

    Args:
        uploaded_file: Streamlit UploadedFile object

    Returns:
        ExtractionResult with clean text or error message
    """
    if uploaded_file is None:
        return ExtractionResult(False, error="No file provided.")

    file_bytes = uploaded_file.read()
    uploaded_file.seek(0)             # Always reset after reading
    name = uploaded_file.name.lower()

    logger.info(f"Extracting: {name} ({len(file_bytes)/1024:.1f}KB)")

    if name.endswith(".pdf"):
        return _extract_pdf(file_bytes)
    elif name.endswith((".png", ".jpg", ".jpeg")):
        return _extract_image(file_bytes)
    else:
        return ExtractionResult(False, error=f"Unsupported file: {name}")


def _extract_pdf(file_bytes: bytes) -> ExtractionResult:
    """
    Extract text from PDF using PyMuPDF.
    Handles both text-based and scanned PDFs.
    """
    try:
        doc = fitz.open(stream=file_bytes, filetype="pdf")
        raw_text = ""

        for page_num, page in enumerate(doc):
            page_text = page.get_text()
            raw_text += f"\n--- Page {page_num + 1} ---\n{page_text}"

        doc.close()

        # If PDF has no extractable text — it is a scanned PDF
        # Fall back to OCR on first page
        if len(raw_text.strip()) < 50:
            logger.info("PDF has no text layer — trying OCR on first page")
            return _ocr_pdf_first_page(file_bytes)

        clean = _clean_text(raw_text)
        truncated = clean[:config.rate_limit.max_text_chars]

        logger.info(f"PDF extracted: {len(truncated)} chars")
        return ExtractionResult(
            success=True,
            text=truncated,
            file_type=FileType.PDF,
            char_count=len(truncated)
        )

    except Exception as e:
        logger.error(f"PDF extraction failed: {e}")
        return ExtractionResult(False, error=f"Could not read PDF: {str(e)}")


def _extract_image(file_bytes: bytes) -> ExtractionResult:
    """
    Extract text from image using Tesseract OCR.
    Supports Tamil + English in the same image.

    Interview Q: "How does OCR work?"
    A: "Tesseract uses LSTM neural network trained on character patterns.
        Tamil language pack adds Tamil Unicode character recognition.
        We try Tamil+English first, fall back to English-only if it fails."
    """
    try:
        image = Image.open(io.BytesIO(file_bytes))

        # Convert to RGB if needed (handles RGBA PNGs)
        if image.mode != "RGB":
            image = image.convert("RGB")

        try:
            raw_text = pytesseract.image_to_string(
                image,
                lang="eng+tam",
                config="--psm 6"   # Assume uniform block of text
            )
        except pytesseract.TesseractError:
            logger.warning("Tamil OCR failed — falling back to English only")
            raw_text = pytesseract.image_to_string(
                image,
                lang="eng",
                config="--psm 6"
            )

        clean = _clean_text(raw_text)
        truncated = clean[:config.rate_limit.max_text_chars]

        logger.info(f"Image OCR extracted: {len(truncated)} chars")
        return ExtractionResult(
            success=True,
            text=truncated,
            file_type=FileType.IMAGE,
            char_count=len(truncated)
        )

    except Exception as e:
        logger.error(f"Image extraction failed: {e}")
        return ExtractionResult(False, error=f"Could not read image: {str(e)}")


def _ocr_pdf_first_page(file_bytes: bytes) -> ExtractionResult:
    """Render first page of scanned PDF as image then OCR it."""
    try:
        doc = fitz.open(stream=file_bytes, filetype="pdf")
        page = doc[0]
        mat = fitz.Matrix(2, 2)       # 2x resolution = better OCR accuracy
        pix = page.get_pixmap(matrix=mat)
        img_bytes = pix.tobytes("png")
        doc.close()

        image = Image.open(io.BytesIO(img_bytes))
        raw_text = pytesseract.image_to_string(image, lang="eng+tam")
        clean = _clean_text(raw_text)
        truncated = clean[:config.rate_limit.max_text_chars]

        logger.info(f"Scanned PDF OCR extracted: {len(truncated)} chars")
        return ExtractionResult(
            success=True,
            text=truncated,
            file_type=FileType.PDF,
            char_count=len(truncated)
        )
    except Exception as e:
        logger.error(f"Scanned PDF OCR failed: {e}")
        return ExtractionResult(False, error=f"Could not read scanned PDF: {str(e)}")


def _clean_text(text: str) -> str:
    """
    Clean extracted text for LLM consumption.

    Interview Q: "Why clean text before sending to LLM?"
    A: "Raw OCR output contains noise characters, random symbols,
        and excessive whitespace. Each token costs money and dilutes
        context. Clean text = better answers + lower cost."
    """
    text = re.sub(r'\n{3,}', '\n\n', text)           # Collapse newlines
    text = re.sub(r'[ \t]{2,}', ' ', text)            # Collapse spaces
    text = re.sub(                                     # Keep only useful chars
        r'[^\x00-\x7F\u0B80-\u0BFF\u0900-\u097F\n ]', '', text
    )
    return text.strip()
