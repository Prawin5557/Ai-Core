from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Any, Dict, List, Optional

from decision_engine.engine import DecisionEngine
from event_bus import EventBus
from feedback_processor.collector import FeedbackProcessor
from learning_engine.pipeline import LearningEngine
from optimization_engine.tuner import OptimizationEngine
from prediction_engine.forecast import PredictionEngine
from memory.vector_memory import VectorMemory

app = FastAPI(
    title="ARMZ Autonomous AI Core",
    description="AI core service for autonomous decision-making, learning, and optimization.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)

memory = VectorMemory()
event_bus = EventBus()
feedback_processor = FeedbackProcessor(store=event_bus)
learning_engine = LearningEngine(store=event_bus)
prediction_engine = PredictionEngine()
optimization_engine = OptimizationEngine()
engine = DecisionEngine(
    store=event_bus,
    memory=memory,
    learning_engine=learning_engine,
    prediction_engine=prediction_engine,
    optimization_engine=optimization_engine,
)


class InferRequest(BaseModel):
    sample: Dict[str, Any] = Field(default_factory=dict)
    history: List[Dict[str, Any]] = Field(default_factory=list)
    candidates: Optional[List[str]] = None
    context: Optional[Dict[str, Any]] = Field(default_factory=dict)


class FeedbackRequest(BaseModel):
    sample: Dict[str, Any] = Field(default_factory=dict)
    action: str
    reward: float
    outcome: Optional[Dict[str, Any]] = Field(default_factory=dict)


@app.get("/health")
async def health() -> Dict[str, Any]:
    return {
        "status": "ok",
        "service": "armz-ai-core",
        "version": "1.0.0",
    }


@app.post("/infer")
async def infer(payload: InferRequest) -> Dict[str, Any]:
    try:
        recommendation = engine.infer(
            sample=payload.sample,
            history=payload.history,
            candidates=payload.candidates,
            context=payload.context,
        )
        event_bus.publish_event(
            "ai.inference.request",
            {
                "payload": payload.dict(),
                "recommendation": recommendation,
            },
        )
        return recommendation
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/feedback")
async def feedback(payload: FeedbackRequest) -> Dict[str, Any]:
    try:
        feedback_processor.record_feedback(
            sample=payload.sample,
            action=payload.action,
            reward=payload.reward,
            outcome=payload.outcome,
        )
        learning_engine.ingest_feedback(payload.sample, payload.action, payload.reward)
        return {"status": "accepted"}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/train")
async def train(batch_size: int = 32, epochs: int = 2) -> Dict[str, Any]:
    try:
        history_size = learning_engine.bootstrap_history()
        learning_engine.train(batch_size=batch_size, epochs=epochs)
        return {"status": "trained", "history_size": history_size}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/optimize")
async def optimize() -> Dict[str, Any]:
    try:
        tuning = optimization_engine.auto_tune()
        return {"status": "optimized", "tuning": tuning}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))
