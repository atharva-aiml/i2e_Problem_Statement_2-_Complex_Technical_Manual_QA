import re

section_stack = []

def extract_page_number(text, fallback):
    lines = text.strip().split("\n")
    for line in lines[:5]:
        match = re.search(r'\b\d{1,4}\b', line.strip())
        if match:
            return int(match.group())
    return fallback + 1

def expand_cross_references(docs, all_docs):
    expanded = list(docs)

    for d in docs:
        text = d.page_content.lower()
        matches = re.findall(r'section (\d+(\.\d+)*)', text)

        for m in matches:
            section_id = m[0]
            for doc in all_docs:
                if doc.metadata.get("section_id") == section_id:
                    expanded.append(doc)

    return expanded

def extract_sections_with_hierarchy(text):
    pattern = r'(?m)^\s*(?:Section\s*)?(\d+(?:\.\d+)*)(?:[\.\-\)]?)\s+([A-Z][^\n]+)'
    matches = list(re.finditer(pattern, text))

    sections = []

    for i, match in enumerate(matches):
        section_id = match.group(1)
        title = match.group(2)

        start = match.start()
        end = matches[i+1].start() if i+1 < len(matches) else len(text)
        content = text[start:end]

        level = section_id.count(".")

        while len(section_stack) > level:
            section_stack.pop()

        section_stack.append(section_id)

        parent = section_stack[-2] if len(section_stack) > 1 else None

        sections.append({
            "section_id": section_id,
            "title": title,
            "content": content,
            "parent": parent
        })

    if not sections:
        match = re.search(r'(\d+(?:\.\d+)*)', text)
        fallback_id = match.group(1) if match else "unknown"

        sections.append({
            "section_id": fallback_id,
            "title": "inferred",
            "content": text,
            "parent": None
        })

    return sections