from rag import ask

questions = []
with open("eval.txt", encoding="utf-8") as f:
    for line in f:
        if line.startswith("Q") and ":" in line:
            questions.append(line.split(":", 1)[1].strip())

for n, q in enumerate(questions, 1):
    result = ask(q)
    print(f"===== Q{n}: {q}")
    print(result["answer"])
    print("Sources:", result["sources"])
    print()