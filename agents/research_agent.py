# agents/research_agent.py
class ResearchAgent:
    def __init__(self):
        pass

    def handle(self, query: str) -> str:
        """Mock research over a small KB (rule-based)."""
        print(f"[ResearchAgent] Handling query: {query}")
        q = query.lower()
        if "types of neural network" in q or "main types of neural networks" in q or "neural network" in q:
            return "Feedforward (FNN), Convolutional (CNN), Recurrent (RNN), Transformer"
        if "transformer" in q:
            return "Transformers (BERT/GPT/ViT) — use self-attention; parallelizable; attention has O(n^2) memory/cost."
        if "reinforcement learning" in q or "recent papers" in q or "rl" in q:
            return "Recent RL topics: policy gradients, actor-critic, model-based RL; common concerns: sample efficiency and stability."
        if "optimization" in q or "optimizer" in q:
            return "Gradient Descent (SGD), Adam, RMSProp"
        if "machine learning approaches" in q or "approaches" in q:
            return "Supervised learning, Unsupervised learning, Reinforcement learning"
        # fallback
        return "General ML methods: regression, classification, clustering"
