from typing import Any, Dict, List, Optional, Sequence

from backend.config.autonomous_ai import AIAnomalyEngine, AdaptiveDecisionEngine
from backend.config.autonomous_ops import RedisStore
from learning_engine.pipeline import LearningEngine
from optimization_engine.tuner import OptimizationEngine
from prediction_engine.forecast import PredictionEngine
from memory.memory import VectorMemory


class DecisionEngine:
    def __init__(
        self,
        *,
        store: Optional[RedisStore] = None,
        memory: Optional[VectorMemory] = None,
        learning_engine: Optional[LearningEngine] = None,
        prediction_engine: Optional[PredictionEngine] = None,
        optimization_engine: Optional[OptimizationEngine] = None,
    ):
        self.store = store or RedisStore()
        self.anomaly_engine = AIAnomalyEngine(store=self.store)
        self.decision_engine = AdaptiveDecisionEngine(store=self.store)
        self.memory = memory or VectorMemory(store=self.store)
        self.learning_engine = learning_engine
        self.prediction_engine = prediction_engine or PredictionEngine()
        self.optimization_engine = optimization_engine or OptimizationEngine()

    def infer(
        self,
        sample: Dict[str, Any],
        history: Sequence[Dict[str, Any]],
        candidates: Optional[List[str]] = None,
        context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        history_samples = [item for item in history if isinstance(item, dict)]
        anomaly = self.anomaly_engine.evaluate(sample, history_samples)
        self.memory.save_recent_event("inference_sample", sample)
        self.memory.save_recent_event("inference_anomaly", anomaly.details)

        candidates = candidates or [
            "scale_backend_capacity",
            "scale_frontend_capacity",
            "restart_backend_deployment",
            "clear_dashboard_cache",
            "reroute_traffic",
            "trigger_failover",
            "publish_alertmanager_alert",
            "tune_cache_ttl",
        ]

        ranked_actions = self.decision_engine.rank_actions(
            anomaly_type=anomaly.anomaly_type,
            anomaly_score=anomaly.score,
            sample={**sample, "anomaly_score": anomaly.score},
            candidates=candidates,
        )

        forecast = self.prediction_engine.forecast(sample, history_samples)
        tuning = self.optimization_engine.auto_tune(sample, anomaly, forecast)

        result = {
            "anomaly_score": anomaly.score,
            "anomaly_type": anomaly.anomaly_type,
            "is_anomaly": anomaly.is_anomaly,
            "confidence": anomaly.confidence,
            "details": anomaly.details,
            "recommended_actions": ranked_actions[:6],
            "forecast": forecast,
            "tuning": tuning,
            "strategy": {
                "policy_version": self.decision_engine.decision_engine.rl_policy.version,
                "active_policy": self.decision_engine.decision_engine.rl_policy.active_policy,
            },
        }
        if self.learning_engine is not None:
            self.learning_engine.observe_sample(sample, anomaly, ranked_actions)
        return result
