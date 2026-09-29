import os
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

client = OpenAI(
    api_key=os.getenv("OPENROUTER_API_KEY"),
    base_url="https://openrouter.ai/api/v1"
)

MODEL = "meta-llama/llama-3.3-70b-instruct"


def generate_answer(question, chunks):

    # Etape 1 : construire le contexte depuis les chunks
    if not chunks:
        return "Aucune information trouvée dans les documents."

    context = ""
    for i, chunk in enumerate(chunks):
        context += f"[Source: {chunk['source']} | Score: {chunk['score']}]\n"
        context += chunk['text'] + "\n\n"

    # Etape 2 : construire le prompt
    system_prompt = """Tu es un assistant juridique tunisien.
Tu réponds aux questions en te basant UNIQUEMENT sur le contexte fourni.
Si la réponse n'est pas dans le contexte, dis-le clairement.
Réponds toujours en français, de manière concise et précise."""

    user_prompt = f"""Contexte extrait du Journal Officiel de la République Tunisienne:

{context}

Question: {question}

Réponds en te basant uniquement sur le contexte ci-dessus."""

    # Etape 3 : appel OpenRouter
    print(f"[generator] Génération de la réponse...")
    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        temperature=0.1,
        max_tokens=500
    )

    answer = response.choices[0].message.content
    print(f"[generator] Réponse générée")
    return answer