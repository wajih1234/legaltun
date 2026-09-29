
import os 
from flask import Flask, request, jsonify
from flask_cors import CORS
from pipeline import rag_pipeline
from flask_limiter import Limiter
from flask_limiter.util import get_remote_address
app = Flask(__name__)
CORS(app)
limiter = Limiter(
    get_remote_address,
    app=app,
    default_limits=["200 per day", "50 per hour"],
    storage_uri="memory://",
)

@app.route("/api/naive/query", methods=["POST"])
@limiter.limit("10 per minute")
def query():
    
    data = request.get_json()
    question = data.get("question", "")

    if not question:
        return jsonify({"error": "question is required"}), 400

    result = rag_pipeline(question)

    return jsonify({
        "question": result["question"],
        "answer": result["answer"],
        "sources": result["sources"],
        "nb_chunks": result["nb_chunks"],
        "chunks": result["chunks"]
    })


@app.route("/api/naive/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "service": "RAG Classique"})

port = int(os.environ.get("PORT", 5002))  

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=port, debug=False)