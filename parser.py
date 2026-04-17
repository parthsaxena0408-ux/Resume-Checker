from pdfminer.high_level import extract_text
import pytesseract
from pdf2image import convert_from_path

def extract_text_from_pdf(file_path):
    try:
        text = extract_text(file_path)

        if text and len(text.strip()) > 50:
            return text

        print("Using OCR fallback...")
        images = convert_from_path(file_path)

        ocr_text = ""
        for img in images:
            ocr_text += pytesseract.image_to_string(img)

        return ocr_text

    except Exception as e:
        print("Error:", e)
        return ""