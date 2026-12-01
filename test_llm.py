import ollama

reply = ollama.chat(
    model="llama3.2",
    messages=[{"role": "user", "content": "Say hello in one short sentence."}]
)
print(reply["message"]["content"])