# Multi-Agent Chat System

This project implements a minimal multi-agent chat system with a Coordinator (Manager) agent and three specialized worker agents (Research, Analysis, and Memory).

## Features
- Coordinator orchestrates agent collaboration
- Research agent simulates retrieval from knowledge base
- Analysis agent performs reasoning and comparisons
- Memory agent provides long-term storage with vector search
- Tracing of inter-agent communication
- Supports CLI, REST API (FastAPI), and Docker

## Project Structure
- `agents/`: Contains all agent class definitions
- `memory/`: Structured memory system with vector search
- `coordinator.py`: Coordinator logic
- `main.py`: CLI entry point
- `server.py`: FastAPI-based HTTP server
- `Dockerfile`: Container definition
- `docker-compose.yaml`: Compose setup
- `outputs/`: Sample scenario logs

## How to Run
### Install requirements

### Run via CLI
```bash
python main.py
```

### 3Run via HTTP Server
```bash
uvicorn server:app --reload
```

### Run via Docker
```bash
docker-compose up --build
```

## Test Scenarios
Logs for the five required scenarios are in the `outputs/` folder.

