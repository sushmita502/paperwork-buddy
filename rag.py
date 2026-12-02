import os
import faiss
import ollama
from sentence_transformers import SentenceTransformer

CHUNK_SIZE = 1000
CUTOFF = 2.5
TOP_K = 3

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

# ---------- 4. The main function ----------
def ask(question):
    q_emb = model.encode([question])
    D, I = index.search(q_emb, TOP_K)

    best = D[0][0]
    results = []
    for dist, i in zip(D[0], I[0]):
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