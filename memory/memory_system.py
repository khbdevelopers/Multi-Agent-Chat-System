# memory/memory_system.py
import sqlite3
import time
import json
from pathlib import Path
from typing import List, Dict, Optional, Any
import pickle
import threading

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

BASE_DIR = Path(__file__).resolve().parents[1]
DB_PATH = BASE_DIR / "memory.db"
VECTORS_PATH = BASE_DIR / "tfidf_vectors.pkl"

DB_SCHEMA = """
CREATE TABLE IF NOT EXISTS facts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    topic TEXT,
    summary TEXT,
    full_text TEXT,
    source TEXT,
    agent TEXT,
    confidence REAL,
    provenance TEXT,
    ts REAL
);

CREATE TABLE IF NOT EXISTS conversations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT,
    role TEXT,
    content TEXT,
    ts REAL
);

CREATE TABLE IF NOT EXISTS agent_state (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT,
    agent TEXT,
    task TEXT,
    result TEXT,
    metadata TEXT,
    ts REAL
);
"""

_lock = threading.Lock()

class MemorySystem:
    def __init__(self, db_path: Optional[str] = None, vectors_path: Optional[str] = None):
        self.db_path = str(db_path or DB_PATH)
        self.vectors_path = str(vectors_path or VECTORS_PATH)
        self.conn = sqlite3.connect(self.db_path, check_same_thread=False)
        with self.conn:
            self.conn.executescript(DB_SCHEMA)
        # Vector store internals
        self._load_vector_index()

    # -----------------------
    # Vector index persistence
    # -----------------------
    def _load_vector_index(self):
        try:
            with open(self.vectors_path, "rb") as f:
                data = pickle.load(f)
                self.vectorizer = data["vectorizer"]
                self.doc_ids = data["doc_ids"]
                self.docs = data["docs"]
                self.matrix = data["matrix"]
            if not hasattr(self, "vectorizer") or self.vectorizer is None:
                raise Exception("incomplete vector store")
        except Exception:
            self.vectorizer = TfidfVectorizer()
            self.doc_ids: List[str] = []
            self.docs: List[str] = []
            self.matrix = None

    def _persist_vector_index(self):
        data = {
            "vectorizer": self.vectorizer,
            "doc_ids": self.doc_ids,
            "docs": self.docs,
            "matrix": self.matrix,
        }
        with open(self.vectors_path, "wb") as f:
            pickle.dump(data, f)

    def _add_to_vector_index(self, doc_id: str, text: str):
        with _lock:
            self.doc_ids.append(doc_id)
            self.docs.append(text)
            # rebuild matrix (simple for small KB)
            self.matrix = self.vectorizer.fit_transform(self.docs)
            self._persist_vector_index()

    def vector_search(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        if not self.docs or self.matrix is None:
            return []
        qv = self.vectorizer.transform([query])
        sims = cosine_similarity(qv, self.matrix)[0]
        idxs = np.argsort(sims)[::-1][:top_k]
        results = []
        for i in idxs:
            results.append({
                "doc_id": self.doc_ids[i],
                "score": float(sims[i]),
                "text": self.docs[i]
            })
        return results

    # -----------------------
    # Facts / Knowledge Base
    # -----------------------
    def store_fact(self, topic: str, summary: str, full_text: str, source: str, agent: str, confidence: float, provenance: Dict) -> int:
        ts = time.time()
        prov_s = json.dumps(provenance)
        with self.conn:
            cur = self.conn.execute(
                "INSERT INTO facts (topic,summary,full_text,source,agent,confidence,provenance,ts) VALUES (?,?,?,?,?,?,?,?)",
                (topic, summary, full_text, source, agent, confidence, prov_s, ts),
            )
            fact_id = cur.lastrowid
        # add summary+fulltext to vector index for semantic search
        doc_id = f"fact:{fact_id}"
        text = (summary or "") + "\n" + (full_text or "")
        try:
            self._add_to_vector_index(doc_id, text)
        except Exception:
            pass
        return fact_id

    def search_facts_by_keyword(self, keyword: str, limit: int = 10) -> List[Dict]:
        kw = f"%{keyword}%"
        cur = self.conn.execute("SELECT id,topic,summary,full_text,source,agent,confidence,provenance,ts FROM facts WHERE topic LIKE ? OR summary LIKE ? OR full_text LIKE ? ORDER BY ts DESC LIMIT ?",
                                (kw, kw, kw, limit))
        rows = cur.fetchall()
        results = []
        for r in rows:
            results.append({
                "id": r[0],
                "topic": r[1],
                "summary": r[2],
                "full_text": r[3],
                "source": r[4],
                "agent": r[5],
                "confidence": r[6],
                "provenance": json.loads(r[7]) if r[7] else {},
                "ts": r[8],
            })
        return results

    def search_facts_semantic(self, query: str, top_k: int = 5) -> List[Dict]:
        hits = self.vector_search(query, top_k=top_k)
        results = []
        for h in hits:
            doc_id = h["doc_id"]
            if doc_id.startswith("fact:"):
                fid = int(doc_id.split("fact:")[1])
                cur = self.conn.execute("SELECT id,topic,summary,full_text,source,agent,confidence,provenance,ts FROM facts WHERE id=?", (fid,))
                r = cur.fetchone()
                if r:
                    results.append({
                        "id": r[0],
                        "topic": r[1],
                        "summary": r[2],
                        "full_text": r[3],
                        "source": r[4],
                        "agent": r[5],
                        "confidence": r[6],
                        "provenance": json.loads(r[7]) if r[7] else {},
                        "ts": r[8],
                        "score": h["score"]
                    })
        return results

    # -----------------------
    # Conversation memory
    # -----------------------
    def add_conversation(self, session_id: str, role: str, content: str):
        ts = time.time()
        with self.conn:
            self.conn.execute(
                "INSERT INTO conversations (session_id,role,content,ts) VALUES (?,?,?,?)",
                (session_id, role, content, ts),
            )

    def get_conversation(self, session_id: str) -> List[Dict]:
        cur = self.conn.execute("SELECT id,session_id,role,content,ts FROM conversations WHERE session_id=? ORDER BY ts", (session_id,))
        rows = cur.fetchall()
        return [{"id": r[0], "session_id": r[1], "role": r[2], "content": r[3], "ts": r[4]} for r in rows]

    # -----------------------
    # Agent state memory
    # -----------------------
    def store_agent_state(self, session_id: str, agent: str, task: str, result: str, metadata: Dict = None):
        ts = time.time()
        meta_s = json.dumps(metadata or {})
        with self.conn:
            self.conn.execute(
                "INSERT INTO agent_state (session_id,agent,task,result,metadata,ts) VALUES (?,?,?,?,?,?)",
                (session_id, agent, task, result, meta_s, ts),
            )

    def get_agent_state(self, session_id: str) -> List[Dict]:
        cur = self.conn.execute("SELECT id,session_id,agent,task,result,metadata,ts FROM agent_state WHERE session_id=? ORDER BY ts", (session_id,))
        rows = cur.fetchall()
        return [{"id": r[0], "session_id": r[1], "agent": r[2], "task": r[3], "result": r[4], "metadata": json.loads(r[5]) if r[5] else {}, "ts": r[6]} for r in rows]
