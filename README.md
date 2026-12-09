# Paperwork Buddy

A local AI assistant that answers international students' questions about French admin paperwork (residence permit, housing aid, bank account, health insurance), using only official service-public.fr and ameli.fr pages, and always gives the source link.

Everything runs locally: no paid API, no data sent anywhere.

## How it works

1. **Ingest** (`ingest.py`): downloads official French admin pages and saves the main text in `docs/`, with the source URL on the first line.
2. **Chunk and embed** (`rag.py`): splits the text into chunks of about 1000 characters with a one-line overlap, and embeds them with a multilingual model (`paraphrase-multilingual-MiniLM-L12-v2`), so English questions can match French text.
3. **Search**: finds the 3 closest chunks with FAISS, and drops chunks that are much further away than the best match (a relative distance cut-off).
4. **Answer**: Llama 3.2 (through Ollama, temperature 0) answers in English using only the retrieved text, translates French terms, and ends with the source link. If the documents don't cover the question, it says it doesn't know.
5. **API** (`api.py`): a FastAPI `/ask` endpoint with Pydantic models. Empty questions return 400.

## Database (PostgreSQL)

Every question is saved with its answer, sources and response time.

**Setup on Mac:**

```bash
brew install postgresql@16
brew services start postgresql@16
createdb paperwork
psql paperwork -f schema.sql
```

**See the latest questions:**

```bash
psql paperwork -c "SELECT id, question, response_ms, created_at FROM queries ORDER BY id DESC LIMIT 10;"
```

## Evaluation

I wrote 6 test questions with answers checked by hand against the source pages (`eval.txt`), and ran them after every change.

| Run | Result |
|-----|--------|
| 1 | 4 pass, 2 partial |
| 2 | 4 pass, 1 partial, 1 fail |
| 3 | 5 pass, 1 fail |
| 4 | 6 pass |

What the tests caught:

* A chunk boundary cutting a list of conditions in half, so the answer missed some cases.
* The test file sitting inside `docs/`, so the assistant was "reading the answers".
* An off-topic chunk getting into the context and confusing the answer.

## How to run

Requirements: Python 3, and [Ollama](https://ollama.com) with the model pulled:

```
ollama pull llama3.2
```

Then:

```
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt

python ingest.py              # download the documents (already included in docs/)
python test_rag.py            # ask one question from the terminal
uvicorn api:app --reload      # start the API
```

Open http://127.0.0.1:8000/docs and try `POST /ask` with:

```json
{"question": "Can a non-EU student get housing aid?"}
```

## Run with Docker

Ollama and PostgreSQL run on your machine. The app runs in a container.

```bash
docker build -t paperwork-buddy .
docker run --rm -p 8000:8000 \
  -e OLLAMA_HOST=http://host.docker.internal:11434 \
  -e DATABASE_URL="host=host.docker.internal dbname=paperwork user=YOUR_USER" \
  paperwork-buddy
```

## Query logging

Every call to `/ask` is saved in PostgreSQL (table `queries`): the question, answer, sources and response time in ms. Create the table with:

```bash
psql paperwork -f schema.sql
```

## Next steps

* Hybrid search (BM25 + embeddings): for one question the right page is only ranked 2nd
* Bigger test set

## Sources

Official pages from service-public.gouv.fr and ameli.fr. This is a learning project, not legal advice.
