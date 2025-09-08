# agents/memory_agent.py
from typing import List, Dict, Any, Optional
from memory.memory_system import MemorySystem

class MemoryAgent:
    def __init__(self):
        self.mem = MemorySystem()

    def store_fact(self, session_id: str, topic: str, summary: str, full_text: str, source: str, agent: str, confidence: float, provenance: Dict) -> int:
        fact_id = self.mem.store_fact(topic, summary, full_text, source, agent, confidence, provenance)
        # record agent state
        self.mem.store_agent_state(session_id=session_id, agent=agent, task=f"store_fact:{topic}", result=str(fact_id), metadata={"confidence": confidence})
        return fact_id

    def retrieve_best(self, topic_or_text: str, top_k: int = 5) -> Optional[Dict[str, Any]]:
        # keyword then semantic
        kw_hits = self.mem.search_facts_by_keyword(topic_or_text, limit=top_k)
        if kw_hits:
            return kw_hits[0]
        sem = self.mem.search_facts_semantic(topic_or_text, top_k=top_k)
        if sem:
            return sem[0]
        return None

    def add_conversation(self, session_id: str, role: str, content: str):
        self.mem.add_conversation(session_id, role, content)

    def get_conversation(self, session_id: str):
        return self.mem.get_conversation(session_id)

    def store_agent_state(self, session_id: str, agent: str, task: str, result: str, metadata: Dict = None):
        self.mem.store_agent_state(session_id, agent, task, result, metadata or {})
