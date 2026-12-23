# ⚖️ LexTN — AI Legal Assistant for Tunisian Official Journal (JORT)

LexTN is a French-language legal chatbot that answers questions about documents published in the **Journal Officiel de la République Tunisienne (JORT)**. It compares two retrieval approaches side by side:

- **Classical RAG**: vector search over JORT PDF chunks (Qdrant) + LLM generation
- **GraphRAG**: knowledge graph (Neo4j) queried through LLM-generated Cypher (text-to-Cypher)

Built as my engineering final project (PFE) at **ENSTAB**, carried out in the R&D department of **MajestEYE**.

---

## ✨ Features

- Ask questions in natural language about nominations, competition rules (concours), decrees, dates, decision numbers, etc.
- Two interchangeable retrieval pipelines (classical RAG and GraphRAG) for benchmarking
- Flask REST API with rate limiting (Flask-Limiter) and input validation
- React frontend served through Nginx
- Fully containerized with Docker Compose

---

### System (Docker Compose)

```mermaid
flowchart LR
    U[User] --> F["Frontend: React + Nginx"]
    F --> B["Backend: Flask, port 5002<br/>rate limiting + input validation"]
    B -->|"embed question"| S["Solon embeddings<br/>1024 dimensions"]
    S --> Q[("Qdrant<br/>cosine similarity")]
    Q -->|"top 5 chunks, threshold 0.3"| B
    B -->|"question + chunks"| L["Groq: LLaMA 3.3 70B<br/>temperature 0.1"]
    L --> B
    B --> F
```

### Two pipelines compared

```mermaid
flowchart TD
    P[JORT PDFs] --> C["PDFPlumber + manual cleaning"]
    C --> K["Chunking: 1000 characters, 200 overlap"]
    K --> E["Solon embeddings"]
    E --> Q[("Qdrant")]
    C --> T["Triplet extraction: Kimi K2"]
    T --> N[("Neo4j AuraDB<br/>knowledge graph")]

    subgraph CR [Classical RAG]
        Q1[Question] --> Q2[Vector search] --> Q3[LLaMA 3.3 70B]
    end
    subgraph GR [GraphRAG]
        G1[Question] --> G2["Text-to-Cypher, few-shot"] --> G3[Cypher query] --> G4[LLaMA 3.3 70B]
    end
    Q -.-> Q2
    N -.-> G3
```

### Classical RAG pipeline
1. Text extraction from JORT PDFs with **pdfplumber** (page numbers and cover pages removed)
2. Chunking: **1000 characters, 200 overlap**
3. Embeddings: [`OrdalieTech/Solon-embeddings-large-0.1`] (1024 dims)
4. Storage and retrieval in **Qdrant** (cosine distance, similarity threshold , top-k )
5. Answer generation with **llama-3.3-70b-versatile** (temperature 0.1, max_tokens 500) via Groq

### GraphRAG pipeline
1. Triplet extraction from the corpus with `moonshotai/kimi-k2-instruct-0905`
2. Free graph schema: `(entity1 {name, type}) -[verb in infinitive]-> (entity2 {name, type})`
3. Stored in **Neo4j AuraDB** (~43,500 nodes / ~43,700 relations)
4. Natural language → Cypher through few-shot prompting covering 8 relation types: `nommer`, `charger`, `fixer`, `représenter`, `bénéficier`, `modifier`, `décider`, `être`

---

## 📊 Results

Benchmark on **117 LLM-generated questions** (factual + relational), answers judged manually:

| Approach | Hit Rate |
|---|---|
| **Classical RAG** | **76.9 %** |
| GraphRAG | 43.6 % |

Embedding model selection (six candidates compared: MiniLM-L12, mpnet-base, E5-small, CamemBERT, SPLADE variants). **Solon-embeddings-large** performed best:

| Metric | Value (threshold 0.20) |
|---|---|
| Hit Rate | 90 % |
| MRR | 0.739 |
| P@1 | 0.629 |

The main weakness of GraphRAG observed was mismatches between relation names in generated Cypher queries and the actual relation names in the graph.

---

## 🧰 Tech Stack

| Layer | Technologies |
|---|---|
| Backend | Python 3.11, Flask 3.1.3, Flask-Limiter |
| Retrieval | Qdrant (`qdrant-client` 1.18.0), Neo4j (`neo4j` 6.1.0) |
| NLP / ML | sentence-transformers 5.5.1, transformers 4.47.0, torch 2.7.0 (CPU) |
| LLM | Groq API (`groq` 1.1.2) — LLaMA 3.3 70B, Kimi K2 |
| PDF parsing | pdfplumber 0.11.9 |
| Frontend | React, served by Nginx |
| DevOps | Docker, Docker Compose |

---

## 🚀 Getting Started

### Prerequisites
- Docker and Docker Compose
- A [Groq](https://console.groq.com) API key
- A Neo4j AuraDB instance (for GraphRAG)



Three services are started: the **React/Nginx frontend**, the **Flask backend** (port `5002`) and **Qdrant**. Qdrant data is persisted in a named Docker volume.

### Environment variables

Adapt the names below to your `.env.example`:

```env
GROQ_API_KEY=your_groq_api_key
NEO4J_URI=neo4j+s://<your-instance>.databases.neo4j.io
NEO4J_USERNAME=neo4j
NEO4J_PASSWORD=your_password
QDRANT_HOST=qdrant
QDRANT_PORT=6333
```

### Pre-built images

```bash
docker pull wajih670/lextn-backend:latest
docker pull wajih670/lextn-frontend:latest
```

The backend image (~4.17 GB, reduced from ~10 GB with a `.dockerignore`) already contains the embedding model, so no download happens at startup.

### Run the backend locally (without Docker)

```bash
cd backend
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt

# Qdrant must be reachable, e.g.:
docker run -p 6333:6333 qdrant/qdrant

python app.py
```

> When running outside Docker, set `QDRANT_HOST=localhost` — the `qdrant` hostname only resolves inside the Compose network.

---

## 📁 Project Structure

Adjust to match your repository:

```
.
├── backend/            # Flask API, GraphRAG (text-to-Cypher), 
├── ragclassi/          # Classical RAG pipeline 
├── frontend/           # React application
├── docker-compose.yml
└── README.md
```

---

## 🔒 Security

- Rate limiting on the API (Flask-Limiter)
- Input validation on user queries
- No user-facing PDF upload: the corpus is editorially controlled to guarantee source quality

---

## 🗺️ Roadmap

- [ ] Display sources alongside answers
- [ ] Automatic corpus updates through JORT web scraping
- [ ] Arabic language support (currently French only)
- [ ] Hybrid approach combining vector search and graph traversal

---

## ⚠️ Disclaimer

LexTN is an academic prototype. Its answers are **not legal advice** and may be incorrect or incomplete. Always check the original JORT publication.

---

## 👤 Author

**Wajih** — Engineering graduate, ENSTAB (Advanced Technologies)


---

## 📄 License

Add your license here (e.g. MIT).
