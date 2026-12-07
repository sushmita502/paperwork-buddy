CREATE TABLE IF NOT EXISTS queries (
    id SERIAL PRIMARY KEY,
    question TEXT NOT NULL,
    answer TEXT NOT NULL,
    sources TEXT,
    response_ms INTEGER,
    created_at TIMESTAMPTZ DEFAULT now()
);