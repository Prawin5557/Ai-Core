from typing import Any, Dict, List, Optional

from backend.config.autonomous_ai import AdaptiveDecisionEngine, DecisionFeedbackLoop
from backend.config.autonomous_ops import RedisStore


class LearningEngine:
    def __init__(self, *, store: Optional[RedisStore] = None):
        self.store = store or RedisStore()
        self.decision_engine = AdaptiveDecisionEngine(store=self.store)
        self.feedback_loop = DecisionFeedbackLoop(store=self.store, policy=self.decision_engine)

    def bootstrap_history(self, limit: int = 120) -> int:
        history = self.store.get_history(self.decision_engine.state_history_key, limit=limit)
        return len(history)

    def ingest_feedback(self, sample: Dict[str, Any], action: str, reward: float) -> None:
        self.feedback_loop.register_actions(
            anomaly_type=str(sample.get("anomaly_type", "general")),
            sample_before=sample,
            action_names=[action],
            cooldown_seconds=int(self.store.get_json("autonomy:ai:feedback:cooldown", default=75) or 75),
        )
        self.decision_engine.apply_feedback(anomaly_type=str(sample.get("anomaly_type", "general")), sample=sample, action=action, reward=reward)

    def train(self, batch_size: int = 32, epochs: int = 2) -> None:
        self.decision_engine.rl_policy.train(batch_size=batch_size, epochs=epochs)
        self.decision_engine.rl_policy.evaluate_ab_testing()

    def observe_sample(self, sample: Dict[str, Any], anomaly: Any, ranked_actions: List[str]) -> None:
        self.store.push_history("autonomy:ai:observation:sample", {"sample": sample, "anomaly": anomaly.details, "actions": ranked_actions})
