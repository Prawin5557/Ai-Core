from typing import Any, Dict, Optional

from event_bus import EventBus


class FeedbackProcessor:
    def __init__(self, *, store: Optional[EventBus] = None):
        self.store = store or EventBus()

    def record_feedback(self, *, sample: Dict[str, Any], action: str, reward: float, outcome: Dict[str, Any]) -> None:
        payload = {
            "sample": sample,
            "action": action,
            "reward": reward,
            "outcome": outcome,
        }
        self.store.publish_outcome(payload)

    def summarize_feedback(self, event_count: int = 15) -> Dict[str, Any]:
        records = self.store.get_recent_stream("outcomes", count=event_count)
        rewards = [float(record.get("payload", "0")) for record in records if record.get("payload")]
        return {
            "feedback_events": len(records),
            "average_reward": sum(rewards) / max(1, len(rewards)) if rewards else 0.0,
        }
