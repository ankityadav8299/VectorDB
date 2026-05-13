# main.py

```python
from flask import Flask, request, jsonify, send_from_directory, Response
from flask_cors import CORS
import numpy as np
import requests
import math
import time
import json
import threading
import random
from sklearn.decomposition import PCA
import hnswlib

# ============================================================
# CONFIG
# ============================================================

PORT = 8080
EMBED_MODEL = "nomic-embed-text"
GEN_MODEL = "llama3.2"
OLLAMA_URL = "http://localhost:11434"
DIMS = 768

app = Flask(__name__, static_folder=".")
CORS(app)

# ============================================================
# VECTOR ITEM
# ============================================================

class VectorItem:
    def __init__(self, item_id, metadata, category, emb):
        self.id = item_id
        self.metadata = metadata
        self.category = category
        self.emb = emb


# ============================================================
# DISTANCE METRICS
# ============================================================


def euclidean(a, b):
    return float(np.linalg.norm(np.array(a) - np.array(b)))


def cosine(a, b):
    a = np.array(a)
    b = np.array(b)
    return float(1 - np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def manhattan(a, b):
    return float(np.sum(np.abs(np.array(a) - np.array(b))))


def get_dist_fn(metric):
    if metric == "cosine":
        return cosine
    if metric == "manhattan":
        return manhattan
    return euclidean


# ============================================================
# BRUTE FORCE
# ============================================================

class BruteForce:
    def __init__(self):
        self.items = []

    def insert(self, item):
        self.items.append(item)

    def remove(self, item_id):
        self.items = [x for x in self.items if x.id != item_id]

    def knn(self, query, k, dist_fn):
        result = []

        for item in self.items:
            d = dist_fn(query, item.emb)
            result.append((d, item))

        result.sort(key=lambda x: x[0])
        return result[:k]


# ============================================================
# KD TREE
# ============================================================

class KDNode:
    def __init__(self, item, axis=0):
        self.item = item
        self.axis = axis
        self.left = None
        self.right = None


class KDTree:
    def __init__(self, dims):
        self.root = None
        self.dims = dims
        self.items = []

    def build(self, items, depth=0):
        if not items:
            return None

        axis = depth % self.dims

        items.sort(key=lambda x: x.emb[axis])

        mid = len(items) // 2

        node = KDNode(items[mid], axis)

        node.left = self.build(items[:mid], depth + 1)
        node.right = self.build(items[mid + 1:], depth + 1)

        return node

    def rebuild(self):
        self.root = self.build(self.items)

    def insert(self, item):
        self.items.append(item)
        self.rebuild()

    def remove(self, item_id):
        self.items = [x for x in self.items if x.id != item_id]
        self.rebuild()

    def knn(self, query, k, dist_fn):
        result = []

        for item in self.items:
            d = dist_fn(query, item.emb)
            result.append((d, item))

        result.sort(key=lambda x: x[0])
        return result[:k]


# ============================================================
# HNSW
# ============================================================

class HNSWIndex:
    def __init__(self, dims=768):
        self.dims = dims
        self.index = hnswlib.Index(space='cosine', dim=dims)
        self.index.init_index(max_elements=10000, ef_construction=200, M=16)
        self.index.set_ef(50)
        self.count = 0
        self.items = {}

    def insert(self, item):
        vec = np.array(item.emb, dtype=np.float32)
        self.index.add_items([vec], [item.id])
        self.items[item.id] = item
        self.count += 1

    def remove(self, item_id):
        if item_id in self.items:
            del self.items[item_id]

    def knn(self, query, k):
        labels, distances = self.index.knn_query(np.array(query), k=k)

        result = []

        for i in range(len(labels[0])):
            item_id = int(labels[0][i])
            dist = float(distances[0][i])

            if item_id in self.items:
                result.append((dist, self.items[item_id]))

        return result


# ============================================================
# GLOBAL DATABASES
# ============================================================

bf = BruteForce()
kd = KDTree(768)
hnsw = HNSWIndex(768)

next_id = 1

# ============================================================
# OLLAMA HELPERS
# ============================================================


def embed_text(text):
    response = requests.post(
        f"{OLLAMA_URL}/api/embeddings",
        json={
            "model": EMBED_MODEL,
            "prompt": text
        }
    )

    data = response.json()

    return data["embedding"]



def generate_answer(prompt):
    response = requests.post(
        f"{OLLAMA_URL}/api/generate",
        json={
            "model": GEN_MODEL,
            "prompt": prompt,
            "stream": False
        }
    )

    data = response.json()

    return data["response"]


# ============================================================
# DEMO DATA
# ============================================================

categories = ["CS", "Math", "Food", "Sports"]

for i in range(20):
    emb = np.random.rand(768).tolist()

    item = VectorItem(
        i,
        f"Demo Vector {i}",
        random.choice(categories),
        emb
    )

    bf.insert(item)
    kd.insert(item)
    hnsw.insert(item)


# ============================================================
# ROUTES
# ============================================================

@app.route("/")
def home():
    return send_from_directory(".", "index.html")


@app.route("/items")
def items():
    out = []

    for item in bf.items:
        out.append({
            "id": item.id,
            "metadata": item.metadata,
            "category": item.category,
            "embedding": item.emb[:8]
        })

    return jsonify(out)


@app.route("/search")
def search():
    metric = request.args.get("metric", "cosine")
    algo = request.args.get("algo", "hnsw")
    k = int(request.args.get("k", 5))

    vec = request.args.get("v")

    query = [float(x) for x in vec.split(",")]

    dist_fn = get_dist_fn(metric)

    start = time.time()

    if algo == "bruteforce":
        result = bf.knn(query, k, dist_fn)

    elif algo == "kdtree":
        result = kd.knn(query, k, dist_fn)

    else:
        result = hnsw.knn(query, k)

    latency = (time.time() - start) * 1000

    output = []

    for dist, item in result:
        output.append({
            "id": item.id,
            "metadata": item.metadata,
            "category": item.category,
            "distance": dist
        })

    return jsonify({
        "latency_ms": latency,
        "results": output
    })


@app.route("/insert", methods=["POST"])
def insert():
    global next_id

    data = request.json

    item = VectorItem(
        next_id,
        data["metadata"],
        data["category"],
        data["embedding"]
    )

    bf.insert(item)
    kd.insert(item)
    hnsw.insert(item)

    next_id += 1

    return jsonify({"status": "inserted"})


@app.route("/delete/<int:item_id>", methods=["DELETE"])
def delete(item_id):
    bf.remove(item_id)
    kd.remove(item_id)
    hnsw.remove(item_id)

    return jsonify({"status": "deleted"})


@app.route("/stats")
def stats():
    return jsonify({
        "vectors": len(bf.items),
        "dimensions": 768,
        "algorithms": ["HNSW", "KDTree", "BruteForce"]
    })


# ============================================================
# DOCUMENT INSERT
# ============================================================

@app.route("/doc/insert", methods=["POST"])
def doc_insert():
    global next_id

    data = request.json

    title = data["title"]
    text = data["text"]

    chunks = []

    words = text.split()

    chunk_size = 250

    for i in range(0, len(words), chunk_size):
        chunks.append(" ".join(words[i:i + chunk_size]))

    inserted = []

    for chunk in chunks:
        emb = embed_text(chunk)

        item = VectorItem(
            next_id,
            chunk,
            title,
            emb
        )

        bf.insert(item)
        kd.insert(item)
        hnsw.insert(item)

        inserted.append(next_id)

        next_id += 1

    return jsonify({
        "status": "ok",
        "chunks": len(inserted)
    })


# ============================================================
# RAG ASK
# ============================================================

@app.route("/doc/ask", methods=["POST"])
def ask_ai():
    data = request.json

    question = data["question"]
    k = data.get("k", 3)

    qemb = embed_text(question)

    results = hnsw.knn(qemb, k)

    context = "\n\n".join([x[1].metadata for x in results])

    prompt = f"""
Answer the question using ONLY the context below.

Context:
{context}

Question:
{question}
"""

    answer = generate_answer(prompt)

    return jsonify({
        "answer": answer,
        "context": context
    })


# ============================================================
# BENCHMARK
# ============================================================

@app.route("/benchmark")
def benchmark():
    vec = request.args.get("v")

    query = [float(x) for x in vec.split(",")]

    metric = request.args.get("metric", "cosine")

    dist_fn = get_dist_fn(metric)

    results = {}

    start = time.time()
    bf.knn(query, 5, dist_fn)
    results["bruteforce"] = (time.time() - start) * 1000

    start = time.time()
    kd.knn(query, 5, dist_fn)
    results["kdtree"] = (time.time() - start) * 1000

    start = time.time()
    hnsw.knn(query, 5)
    results["hnsw"] = (time.time() - start) * 1000

    return jsonify(results)


# ============================================================
# STATUS
# ============================================================

@app.route("/status")
def status():
    try:
        response = requests.get(f"{OLLAMA_URL}/api/tags")

        if response.status_code == 200:
            return jsonify({
                "ollama": "online",
                "embed_model": EMBED_MODEL,
                "gen_model": GEN_MODEL
            })

    except:
        pass

    return jsonify({"ollama": "offline"})


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":
    print("=== VectorDB Engine ===")
    print(f"http://localhost:{PORT}")
    print("20 demo vectors | HNSW + KDTree + BruteForce")
    print(f"Ollama: {OLLAMA_URL}")

    app.run(host="0.0.0.0", port=PORT, debug=True)
```

---

# requirements.txt

```txt
flask
flask-cors
numpy
requests
scikit-learn
hnswlib
```

---

# README.md

````md
# VectorDB Python Version

Full Python conversion of the original C++ Vector Database project.

Features:
- HNSW vector search
- KDTree search
- Brute force search
- Ollama integration
- RAG pipeline
- Embedding generation
- Document chunking
- Benchmarking
- REST API
- Web UI

---

# Install Python

Install Python 3.11+

Check version:

```bash
python --version
````

---

# Install Ollama

Download:
[https://ollama.com](https://ollama.com)

Install required models:

```bash
ollama pull nomic-embed-text
ollama pull llama3.2
```

---

# Install Python Packages

```bash
pip install -r requirements.txt
```

---

# Project Structure

```text
project/
│
├── main.py
├── index.html
├── requirements.txt
├── README.md
```

---

# Run Ollama

Do NOT run this if Ollama is already running.

```bash
ollama serve
```

---

# Run Server

```bash
python main.py
```

Expected output:

```text
=== VectorDB Engine ===
http://localhost:8080
20 demo vectors | HNSW + KDTree + BruteForce
```

---

# Open Browser

```text
http://localhost:8080
```

---

# API

## Search

```http
GET /search?v=0.1,0.2,...&k=5&metric=cosine&algo=hnsw
```

Algorithms:

* hnsw
* bruteforce
* kdtree

Metrics:

* cosine
* euclidean
* manhattan

---

## Insert Document

```http
POST /doc/insert
```

Body:

```json
{
  "title": "Operating Systems",
  "text": "your large text here"
}
```

---

## Ask AI

```http
POST /doc/ask
```

Body:

```json
{
  "question": "What is virtual memory?",
  "k": 3
}
```

---

# Important

Keep `index.html` in the same folder as `main.py`.

The frontend from the C++ project works directly with this Python backend.

```
```
