# server.py
from fastapi import FastAPI
from pydantic import BaseModel
import uuid
from coordinator import Coordinator

app = FastAPI()
coord = Coordinator()

class AskRequest(BaseModel):
    session_id: str | None = None
    question: str

@app.post("/ask")
async def ask(req: AskRequest):
    session_id = req.session_id or str(uuid.uuid4())
    res = coord.handle_question(req.question, session_id=session_id)
    return {"session_id": session_id, **res}

@app.get("/trace/{session_id}")
def get_trace(session_id: str):
    import os
    p = os.path.join("outputs", f"trace_{session_id}.json")
    if not os.path.exists(p):
        return {"error": "trace not found"}
    with open(p, "r", encoding="utf-8") as f:
        return {"trace": f.read()}
