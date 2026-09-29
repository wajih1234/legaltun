import pdfplumber
from langchain_text_splitters import RecursiveCharacterTextSplitter

def load_pdf(file_path, skip_pages=2):
    
    text = ""
    with pdfplumber.open(file_path) as pdf:
        for i, page in enumerate(pdf.pages):
            if i < skip_pages:
                continue  

            page_text = page.extract_text() or ""
            text += page_text + "\n"

            tables = page.extract_tables()
            for table in tables:
                for row in table:
                    row_clean = [cell or "" for cell in row]
                    text += " | ".join(row_clean) + "\n"

    return text


def split_into_chunks(text, source_name, chunk_size=1000, overlap=200):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=overlap,
        separators=["\n\n", "\n", ".", " "]
    )

    chunks = splitter.split_text(text)

    result = []
    for i, chunk in enumerate(chunks):
        result.append({
            "text": chunk,
            "source": source_name,
            "chunk_id": i
        })

    return result


def load_and_chunk_pdf(file_path, skip_pages=2):
    import os
    source_name = os.path.basename(file_path)

    print(f"[loader] Lecture de {source_name} (skip {skip_pages} pages)...")
    text = load_pdf(file_path, skip_pages=skip_pages)
    print(f"[loader] {len(text)} caractères extraits")

    chunks = split_into_chunks(text, source_name)
    print(f"[loader] {len(chunks)} chunks créés")

    return chunks


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        skip = int(sys.argv[2]) if len(sys.argv) > 2 else 2
        chunks = load_and_chunk_pdf(sys.argv[1], skip_pages=skip)
        print(f"\nPremier chunk:")
        print(chunks[0]["text"][:300])
    else:
        print("Usage: python document_loader.py documents/JORT_3_03_2026.pdf [skip_pages]")