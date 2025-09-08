# main.py
from coordinator import Coordinator
import uuid
import asyncio

def run_cli():
    coord = Coordinator()
    print("Multi-Agent Chat System CLI. Type 'exit' to quit.")
    session_id = str(uuid.uuid4())
    while True:
        try:
            q = input("User: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break
        if not q:
            continue
        if q.lower() in ("exit", "quit"):
            break
        res = coord.handle_question(q, session_id=session_id)
        print("---")
        print("Answer:\n", res.get("answer"))
        print("Confidence:", res.get("confidence"))
        print("Trace saved to:", res.get("trace_path"))
        print("---")

if __name__ == "__main__":
    run_cli()
