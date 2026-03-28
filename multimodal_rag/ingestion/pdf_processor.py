import fitz
import re
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from ingestion.image_processing import image_to_text, image_to_caption
from utils.helpers import extract_sections_with_hierarchy, extract_page_number

splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)

def process_pdf(file_path):
    doc = fitz.open(file_path)

    all_docs = []
    all_texts = []

    for i, page in enumerate(doc):

        text = page.get_text()
        real_page = extract_page_number(text, i)

        if not text.strip():
            continue

        sections = extract_sections_with_hierarchy(text)

        for sec in sections:
            chunks = splitter.split_text(sec["content"])

            for idx, chunk_text in enumerate(chunks):
                if len(chunk_text) < 50:
                    continue

                all_docs.append(Document(
                    page_content=chunk_text,
                    metadata={
                        "page": real_page,
                        "type": "text",
                        "section_id": sec["section_id"],
                        "parent_section": sec["parent"],
                        "chunk_id": idx
                    }
                ))

                all_texts.append(chunk_text)

        for img in page.get_images(full=True):
            try:
                base_image = doc.extract_image(img[0])
                image_bytes = base_image["image"]

                ocr_text = image_to_text(image_bytes)
                caption = image_to_caption(image_bytes)

                match = re.search(
                    r'(figure|fig|diagram|table)\s*\.?\s*([A-Z]?\.\d+(?:[\.\-]\d+)+|\d+(?:[\.\-]\d+)+)',
                    ocr_text.lower()
                )

                content_id = match.group(2) if match else None
                content_type = match.group(1) if match else None

                combined_text = f"""
[IMAGE CONTENT]

This is a technical visual from NASA handbook.

Possible references:
Figure {content_id}
Table {content_id}
Diagram {content_id}

Detected type: {content_type}

OCR:
{ocr_text}

DESCRIPTION:
{caption}
"""

                all_docs.append(Document(
                    page_content=combined_text,
                    metadata={
                        "page": real_page,
                        "type": "image",
                        "content_id": content_id,
                        "content_type": content_type
                    }
                ))

                all_texts.append(combined_text)

            except:
                pass

    doc.close()
    return all_docs, all_texts