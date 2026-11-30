from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

from retrieve import Retriever
from ask import answer, stream_answer

retriever = None

@asynccontextmanager
async def lifespan(app):
    global retriever
    retriever = Retriever()
    yield

app = FastAPI(lifespan=lifespan)

@app.get("/")
def serve_frontend():
    return FileResponse("index.html")

class AskBody(BaseModel):
    # Validation: question cannot be empty, k must be between 1 and 10
    question: str = Field(..., min_length=1, max_length=500)
    k: int = Field(default=3, ge=1, le=10)

@app.get("/search")
def search(q: str, k: int = 3):
    return retriever.search(q, k)

@app.post("/ask")
def ask(body: AskBody):
    """Non-streaming endpoint (kept for eval tests)."""
    return answer(body.question, retriever, body.k)

@app.post("/ask/stream")
def ask_stream(body: AskBody):
    """Streaming endpoint for the frontend."""
    return StreamingResponse(
        stream_answer(body.question, retriever, body.k), 
        media_type="application/x-ndjson"
    )