from qdrant_client import QdrantClient

client = QdrantClient(host="localhost", port=6333)

points, _ = client.scroll(
    collection_name="jort_docs",
    limit=10000,
    with_payload=True
)

pdfs = set()

for p in points:
    payload = p.payload
    if "source" in payload:
        pdfs.add(payload["source"])
    elif "filename" in payload:
        pdfs.add(payload["filename"])
    elif "pdf" in payload:
        pdfs.add(payload["pdf"])

print("PDF indexés :")
for pdf in sorted(pdfs):
    print(pdf)