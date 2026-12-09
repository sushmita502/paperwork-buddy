import psycopg
import os
DB_URL = os.getenv("DATABASE_URL", "dbname=paperwork")
def log_query(question,answer, sources,response_ms):
    with psycopg.connect(DB_URL) as conn:
        conn.execute(
            "INSERT INTO queries(question,answer,sources,response_ms)"
            "VALUES(%s, %s, %s, %s)",
            (question,answer, sources,response_ms),
            
        )



        
        
