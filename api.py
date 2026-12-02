from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from rag import ask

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
    return ask(q.question)