from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from rag import ask
import time
from db import log_query

app = FastAPI(title="Paperwork Assistant")

# What the user sends
class Question(BaseModel):
    question: str

# What the API sends back
class Answer(BaseModel):
    answer: str
    sources: list[str]

@app.post("/ask", response_model=Answer)
def ask_endpoint(q: Question):
    if not q.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty")

    start = time.perf_counter()
    result = ask(q.question)
    response_ms = int((time.perf_counter() - start) * 1000)

    try:
        log_query(q.question, result["answer"], ", ".join(result["sources"]), response_ms)
    except Exception as e:
        print("Logging failed:", e)

    return result

