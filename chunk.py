
import os
from sentence_transformers import SentenceTransformer
import faiss
import ollama

chunks = []

for filename in os.listdir("docs"):

    with open(os.path.join("docs", filename), encoding="utf-8") as f:
        lines = f.read().split("\n")

    # Extract source from first line
    source = lines[0].replace("SOURCE: ", "")

    # Temporary chunk
    current = ""

    # Skip first line and process document text
    for line in lines[1:]:

        # Add line to current chunk
        current += line + " "

        # Check whether chunk exceeds 1000 characters
        if len(current) > 1000:

            # Save chunk with source
            chunks.append((current, source))

            #Start the next chunk with the last line (overlap)
            current = line + " "

    # Save remaining text
    if current:
        chunks.append((current, source))

print(len(chunks), "chunks")


def build_prompt(question, results):
    # results is a list of (chunk, source) pairs
    prompt = """Answer the question using only the text below.
Answer in the same language as the question.
If the answer is not in the text, say "I don't know".
Mention the source link you used.

Text:
"""
    for chunk, source in results:
        prompt += chunk + "\n"
        prompt += "Source: " + source + "\n\n"

    prompt += "Question: " + question + "\n"
    prompt += "Answer in English, using only the text above. If the text gives a list of conditions or cases, list each one. Only use text that is relevant to the question. Translate every French word into English. End with: Source: <link>"
    return prompt


model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")

texts = [c[0] for c in chunks]
embeddings = model.encode(texts)

index = faiss.IndexFlatL2(embeddings.shape[1])
index.add(embeddings)


questions = [
    "Can a non-EU student get housing aid?",
    "What documents do I need to request the droit au compte?",
    "I'm a non-EU student. Where do I register for health insurance?",
    "How much money do I need to show for a student residence permit?",
    "I'm an EU student with a European Health Insurance Card (CEAM). Do I need to register on etudiant-etranger.ameli.fr?",
    "How long do I have to contact the bank named by the Banque de France?",
]

for n, question in enumerate(questions, start=1):
    # search
    q_emb = model.encode([question])
    D, I = index.search(q_emb, 3)
        # keep only chunks close to the best match
    best = D[0][0]
    results = [chunks[i] for dist, i in zip(D[0], I[0]) if dist <= best + 2.5]

    # ask the model
    prompt = build_prompt(question, results)
    response = ollama.chat(
        model="llama3.2",
            messages=[
                {"role": "system", "content": "Always answer in English. Translate any French text you use into English"},
                {"role": "user", "content": prompt},
            ],
        options={"temperature": 0},
    )

    # show the result
    print("=" * 60)
    print(f"Q{n}: {question}")
    print("Retrieved from:", [source for chunk, source in results])
    print("ANSWER:")
    print(response["message"]["content"])


