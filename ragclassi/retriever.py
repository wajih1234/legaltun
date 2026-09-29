
import os
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient

COLLECTION_NAME = "jort_docs"
EMBEDDING_MODEL = "OrdalieTech/Solon-embeddings-large-0.1"
QDRANT_HOST = os.environ.get("QDRANT_HOST", "localhost")

model = SentenceTransformer(EMBEDDING_MODEL)
def get_client():
    """
    Connexion a Qdrant via Docker
    """
    return QdrantClient(host=QDRANT_HOST, port=6333, check_compatibility=False)

def retrieve(question, top_k=3):
   

    # Etape 1 : convertir la question en vecteur
    print(f"[retriever] Question : {question}")
   
    question_vector = model.encode(question).tolist()
    print(f"[retriever] Vecteur créé ({len(question_vector)} dimensions)")

    # Etape 2 : chercher dans Qdrant
    client = get_client()
  
    results = client.query_points(
    collection_name=COLLECTION_NAME,
    query=question_vector,
    limit=top_k,
    with_payload=True,
    score_threshold=0.3
    ).points

    # Etape 3 : formater les résultats
    chunks = []
    for r in results:
        chunks.append({
            "text":     r.payload["text"],
            "source":   r.payload["source"],
            "chunk_id": r.payload["chunk_id"],
            "score":    round(r.score, 4)
        })

    print(f"[retriever] {len(chunks)} chunks trouvés")
    return chunks


# Test
if __name__ == "__main__":
    question = "Je suis fonctionnaire au ministère de l'agriculture — quels cadres ont obtenu la classe exceptionnelle à l'emploi de chef de service dans la direction des affaires administratives ??"
    results = retrieve(question)

    print("\n=== RESULTATS ===")
    for i, chunk in enumerate(results):
        print(f"\n--- Chunk {i+1} ---")
        print(f"Score  : {chunk['score']}")
        print(f"Source : {chunk['source']}")
        print(f"Texte  : {chunk['text'][:200]}...")