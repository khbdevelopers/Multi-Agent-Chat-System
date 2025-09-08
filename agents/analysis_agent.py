# agents/analysis_agent.py
class AnalysisAgent:
    def __init__(self):
        pass

    def handle(self, query: str) -> str:
        """Mock analysis that tailors output by keywords in the query."""
        print(f"[AnalysisAgent] Handling query: {query}")
        q = query.lower()
        if "optimization" in q or "optimizer" in q:
            return ("Adam and RMSProp often converge faster and more robustly than vanilla SGD. "
                    "Adam adapts per-parameter learning rates; RMSProp helps with non-stationary objectives.")
        if "transformer" in q:
            return ("Transformers are highly parallelizable and perform well on large datasets. "
                    "Trade-off: attention gives O(n^2) memory/compute, increasing cost for long sequences.")
        if "reinforcement learning" in q or "rl" in q:
            return ("Common RL methodologies: policy gradients, value-based (Q-learning), actor-critic. "
                    "Common challenges: sample inefficiency, instability, and generalization to new environments.")
        if "compare" in q or "recommend" in q:
            return ("Supervised learning is recommended for labeled datasets; "
                    "unsupervised learning for pattern discovery; RL for interactive environments. "
                    "For most business cases with labeled data, supervised learning is typically the best starting point.")
        return "Performed analysis on the provided material."
