FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu

# Télécharger le modèle au moment du build (pas au runtime)
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('OrdalieTech/Solon-embeddings-large-0.1')"

COPY . .

ARG PORT=5002
EXPOSE ${PORT}

CMD ["python", "app.py"]