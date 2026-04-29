import logging
import time
from typing import Any, Dict, List, Optional

from decision_engine.engine import DecisionEngine
from event_bus import EventBus
from feedback_processor.collector import FeedbackProcessor
from learning_engine.pipeline import LearningEngine
from memory.memory import ShortTermMemory, VectorMemory
from optimization_engine.tuner import OptimizationEngine
from prediction_engine.forecast import PredictionEngine

logger = logging.getLogger("ai_core.loop")


class ControlLoop:
    def __init__(
        self,
        interval_seconds: int = 15,
        max_iterations: int = 0,
        redis_url: Optional[str] = None,
    ):
        self.event_bus = EventBus(redis_url=redis_url)
        self.short_term_memory = ShortTermMemory(store=self.event_bus.store)
        self.vector_memory = VectorMemory(store=self.event_bus.store)
        self.learning_engine = LearningEngine(store=self.event_bus.store)
        self.prediction_engine = PredictionEngine()
        self.optimization_engine = OptimizationEngine()
        self.decision_engine = DecisionEngine(
            store=self.event_bus.store,
            memory=self.vector_memory,
            learning_engine=self.learning_engine,
            prediction_engine=self.prediction_engine,
            optimization_engine=self.optimization_engine,
        )
        self.feedback_processor = FeedbackProcessor(store=self.event_bus)
        self.interval_seconds = max(5, interval_seconds)
        self.max_iterations = max_iterations

    def observe_system_state(self) -> Dict[str, Any]:
        samples = self.event_bus.get_recent_stream("events", count=10)
        state = {
            "sample": samples[-1] if samples else {},
            "history": [entry.get("payload") for entry in samples if entry.get("payload")],
        }
        return state

    def execute_cycle(self) -> Dict[str, Any]:
        state = self.observe_system_state()
        sample = state.get("sample") or {}
        history = state.get("history") or []
        if isinstance(sample, dict) and sample.get("payload"):
            sample = sample["payload"]
        recommendation = self.decision_engine.infer(sample=sample, history=history)
        self.event_bus.publish_decision(recommendation)
        if recommendation.get("recommended_actions"):
            self.feedback_processor.record_feedback(
                sample=sample,
                action=recommendation["recommended_actions"][0],
                reward=0.0,
                outcome={"observation": recommendation},
            )
        optimization = self.optimization_engine.auto_tune(sample, type("Anon", (), {"is_anomaly": False, "details": {}}), recommendation.get("forecast", {}))
        logger.info("Autonomy cycle completed", extra={"recommendation": recommendation, "optimization": optimization})
        return recommendation

    def run(self) -> None:
        iteration = 0
        while self.max_iterations <= 0 or iteration < self.max_iterations:
            try:
                self.execute_cycle()
            except Exception as exc:
                logger.exception("Control loop cycle failed: %s", exc)
            iteration += 1
            time.sleep(self.interval_seconds)
