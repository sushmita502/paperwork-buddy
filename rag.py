import os
import faiss
import ollama
from sentence_transformers import SentenceTransformer
import re
from rank_bm25 import BM25Okapi

CHUNK_SIZE = 1000
CUTOFF = 2.5
TOP_K = 3

STOPWORDS = {"can", "the", "and", "for", "get", "how", "what", "who",
             "does", "do", "is", "are", "my", "non", "with", "from"}

def tokenize(text):
    return [w for w in re.findall(r"\w+", text.lower())
            if len(w) > 2 and w not in STOPWORDS]

# ---------- 1. Load and chunk the documents ----------
def load_chunks(folder="docs"):
    chunks = []
    for filename in os.listdir(folder):
        with open(os.path.join(folder, filename), encoding="utf-8") as f:
            lines = f.read().split("\n")
        source = lines[0].replace("SOURCE: ", "")
        current = ""
        for line in lines[1:]:
            current += line + " "
            if len(current) > CHUNK_SIZE:
                chunks.append((current, source))
                current = line + " "          # overlap: start with the last line
        if current:
            chunks.append((current, source))
    return chunks

# ---------- 2. Build the prompt ----------
def build_prompt(question, results):
    prompt = """Answer the question using only the text below.
If the answer is not in the text, say "I don't know".

Text:
"""
    for chunk, source in results:
        prompt += chunk + "\n"
        prompt += "Source: " + source + "\n\n"
    prompt += "Question: " + question + "\n"
    prompt += "Answer in English, using only the text above. If the text gives a list of conditions or cases, list each one. Only use text that is relevant to the question. Translate every French word into English. End with: Source: <link>"
    return prompt

# ---------- 3. Load everything once, at start ----------
chunks = load_chunks()
model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
embeddings = model.encode([c[0] for c in chunks])
index = faiss.IndexFlatL2(embeddings.shape[1])
index.add(embeddings)

bm25 = BM25Okapi([tokenize(c[0]) for c in chunks])


def hybrid_search(question, k=TOP_K, pool=10):
    q_emb = model.encode([question])
    D, I = index.search(q_emb, pool)
    vec_rank = list(I[0])

    scores = bm25.get_scores(tokenize(question))
    bm25_rank = sorted(range(len(chunks)), key=lambda i: scores[i], reverse=True)[:pool]
    bm25_rank = [i for i in bm25_rank if scores[i] > 0]
    rrf = {}
    for rank, i in enumerate(vec_rank):
        rrf[i] = rrf.get(i, 0) + 1 / (60 + rank)
    for rank, i in enumerate(bm25_rank):
        rrf[i] = rrf.get(i, 0) + 1 / (60 + rank)

    return sorted(rrf, key=rrf.get, reverse=True)[:k]
# ---------- 4. The main function ----------
def ask(question):
    q_emb = model.encode([question])
    #D, I = index.search(q_emb, TOP_K)
    top_ids = hybrid_search(question)
    # squared distance, same as FAISS IndexFlatL2
    dists = [((embeddings[i] - q_emb[0]) ** 2).sum() for i in top_ids]
    best = min(dists)
    #best = D[0][0]
    results = []
    for dist, i in zip(dists,top_ids):
        if dist <= best + CUTOFF:
            results.append(chunks[i])

    prompt = build_prompt(question, results)
    response = ollama.chat(
        model="llama3.2",
        messages=[
            {"role": "system", "content": "Always answer in English. Translate any French text you use into English."},
            {"role": "user", "content": prompt},
        ],
        options={"temperature": 0},
    )

    sources = list(set(source for chunk, source in results))
    return {"answer": response["message"]["content"], "sources": sources}