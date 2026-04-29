# ARMZ Autonomous AI Core

This service is the dedicated intelligence layer for ARMZ.
It provides a production-grade autonomous loop for:

- real-time inference
- hybrid rule-based and reinforcement learning decision-making
- event-driven feedback processing
- prediction and optimization
- memory management and adaptive tuning

## Architecture

- `decision_engine/` — context-aware action ranking and recommendation
- `learning_engine/` — reinforcement learning experience pipeline
- `prediction_engine/` — forecast user behavior and system load
- `optimization_engine/` — auto-tuning for cache, capacity, and UX
- `feedback_processor/` — collects success/failure signals from backend and frontend
- `memory/` — active session caching, long-term storage, and vector search
- `event_bus.py` — Redis streams for event ingestion

## Run locally

```bash
cd ai-core
pip install -r requirements.txt
uvicorn server:app --host 0.0.0.0 --port 8097
```
