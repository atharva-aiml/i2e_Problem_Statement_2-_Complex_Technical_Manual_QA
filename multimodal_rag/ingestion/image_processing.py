import io
import base64
import re
from PIL import Image
import pytesseract
from config.settings import client

def image_to_text(image_bytes):
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    return pytesseract.image_to_string(image).strip()

def image_to_caption(image_bytes):
    base64_img = base64.b64encode(image_bytes).decode("utf-8")

    response = client.chat.completions.create(
        model="gpt-4.1",
        messages=[{
            "role": "user",
            "content": [
                {"type": "text", "text": "Describe this image in a technical and detailed way. Extract any visible data, charts, labels, and meaning."},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{base64_img}"}}
            ]
        }]
    )

    return response.choices[0].message.content.strip()

def extract_diagram_from_query(query):
    match = re.search(r'([A-Z]?\.\d+(?:[\.\-]\d+)+|\d+(?:[\.\-]\d+)+)', query)
    return match.group(1) if match else None