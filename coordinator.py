# coordinator.py
import uuid
import time
import json
from datetime import datetime
from typing import Dict, Any, List, Optional
import os

from agents.research_agent import ResearchAgent
from agents.analysis_agent import AnalysisAgent
from agents.memory_agent import MemoryAgent

OUTPUTS_DIR = "outputs"
os.makedirs(OUTPUTS_DIR, exist_ok=True)

class Coordinator:
    def __init__(self):
        self.research = ResearchAgent()
        self.analysis = AnalysisAgent()
        self.memory = MemoryAgent()

    def _new_session_id(self) -> str:
        return str(uuid.uuid4())

    def _trace_path(self, session_id: str) -> str:
        return os.path.join(OUTPUTS_DIR, f"trace_{session_id}.json")

    def _persist_trace(self, trace: Dict[str, Any], session_id: str):
        path = self._trace_path(session_id)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(trace, f, indent=2)

    def normalize_topic(self, query: str) -> str:
        q = query.lower()
        if "neural network" in q or "neural networks" in q:
            return "neural networks"
        if "transformer" in q:
            return "transformers"
        if "optimization" in q or "optimizer" in q:
            return "optimizers"
        if "reinforcement learning" in q or "rl" in q:
            return "reinforcement learning"
        if "machine learning" in q or "ml approaches" in q:
            return "ml approaches"
        toks = q.split()
        return " ".join(toks[:4])

    def handle_question(self, question: str, session_id: Optional[str] = None) -> Dict[str, Any]:
        """Main entry point. If session_id is None, a new one is created.
        Returns dict: {answer, confidence, trace_path}"""
        if session_id is None:
            session_id = self._new_session_id()

        start = time.time()
        trace = {
            "session_id": session_id,
            "user_query": question,
            "decomposition": [],
            "agents": [],
            "memory_reads": [],
            "memory_writes": [],
            "final_answer": None,
            "final_confidence": None,
            "start_ts": start,
            "end_ts": None,
            "duration_ms": None
        }

        # record conversation
        self.memory.add_conversation(session_id, "user", question)

        qlow = question.lower()

        # memory lookup queries
        if any(p in qlow for p in ["what did we discuss", "what did we learn", "earlier", "recall", "what did we"]):
            topic = self.normalize_topic(question)
            trace["decomposition"].append("memory_lookup")
            mem = self.memory.retrieve_best(topic, top_k=5)
            trace["memory_reads"].append({"query": topic, "result": mem})
            if mem:
                answer = mem.get("summary") or mem.get("full_text")
                conf = mem.get("confidence", 0.6)
                trace["final_answer"] = answer
                trace["final_confidence"] = conf
                self.memory.add_conversation(session_id, "manager", answer)
                trace["end_ts"] = time.time()
                trace["duration_ms"] = int((trace["end_ts"] - start) * 1000)
                self._persist_trace(trace, session_id)
                return {"answer": answer, "confidence": conf, "trace_path": self._trace_path(session_id)}
            # else continue to research

        needs_analysis = any(k in qlow for k in ["compare", "analyze", "trade-off", "tradeoffs", "efficiency", "methodology", "methodologies", "which ones", "recommend", "most effective"])
        needs_research = any(k in qlow for k in ["what are", "types", "find", "research", "papers", "recent", "optimization", "neural network", "transformer", "reinforcement learning", "optimizer", "machine learning"])

        topic = self.normalize_topic(question)
        mem_existing = self.memory.retrieve_best(topic, top_k=3)
        if mem_existing:
            trace["memory_reads"].append({"query": topic, "result": mem_existing})
            if mem_existing.get("confidence", 0.0) >= 0.9:
                answer = mem_existing.get("summary") or mem_existing.get("full_text")
                conf = mem_existing.get("confidence", 0.9)
                self.memory.add_conversation(session_id, "manager", answer)
                trace["final_answer"] = answer
                trace["final_confidence"] = conf
                trace["end_ts"] = time.time()
                trace["duration_ms"] = int((trace["end_ts"] - start) * 1000)
                self._persist_trace(trace, session_id)
                return {"answer": answer, "confidence": conf, "trace_path": self._trace_path(session_id)}

        tasks = []
        if needs_research:
            tasks.append("research")
        if needs_analysis:
            tasks.append("analysis")
        if not tasks:
            tasks.append("research")

        trace["decomposition"] = tasks

        research_results = None
        if "research" in tasks:
            # semantic check first
            sem_hits = self.memory.mem.search_facts_semantic(question, top_k=3)
            if sem_hits:
                trace["memory_reads"].append({"semantic_hits": sem_hits})
                top = sem_hits[0]
                if top.get("confidence", 0.0) >= 0.95:
                    research_results = top.get("summary") or top.get("full_text")
            if research_results is None:
                research_results = self.research.handle(question)
                self.memory.store_agent_state(session_id, "ResearchAgent", f"research:{question}", research_results, metadata={})
                trace["agents"].append({"name": "ResearchAgent", "input": question, "output": research_results, "ts": time.time()})

        analysis_results = None
        if "analysis" in tasks:
            analysis_input = research_results or question
            analysis_results = self.analysis.handle(f"Analyze: {analysis_input}")
            self.memory.store_agent_state(session_id, "AnalysisAgent", f"analyze:{question}", analysis_results, metadata={})
            trace["agents"].append({"name": "AnalysisAgent", "input": analysis_input, "output": analysis_results, "ts": time.time()})

        if analysis_results:
            final = f"Research Findings: {research_results}\nAnalysis: {analysis_results}"
            conf = 0.75
        else:
            final = research_results
            conf = 0.6 if research_results else 0.4

        prov = {"tasks": tasks, "timestamp": time.time()}
        fact_id = self.memory.store_fact(session_id=session_id, topic=topic, summary=final, full_text=final, source="coordinator", agent="Coordinator", confidence=conf, provenance=prov)
        trace["memory_writes"].append({"fact_id": fact_id, "topic": topic, "summary": final})
        self.memory.add_conversation(session_id, "manager", final)

        trace["final_answer"] = final
        trace["final_confidence"] = conf
        trace["end_ts"] = time.time()
        trace["duration_ms"] = int((trace["end_ts"] - start) * 1000)
        self._persist_trace(trace, session_id)

        return {"answer": final, "confidence": conf, "trace_path": self._trace_path(session_id)}
