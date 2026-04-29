import json
import logging
import os
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, Optional

from backend.config.autonomous_ops import RedisStore

logger = logging.getLogger("ai_core.event")


def _utc_iso() -> str:
    return datetime.now(tz=timezone.utc).isoformat()


class EventBus:
    stream_prefix = "ai-core:stream:"

    def __init__(self, redis_url: Optional[str] = None):
        self.store = RedisStore(redis_url=redis_url)
        self.client = self.store.client

    def publish_event(self, event_type: str, payload: Dict[str, Any], stream: str = "events") -> None:
        client = self.client
        if client is None:
            return
        record = {
            "id": str(uuid.uuid4()),
            "event_type": event_type,
            "timestamp": _utc_iso(),
            "payload": json.dumps(payload, default=str),
        }
        try:
            client.xadd(f"{self.stream_prefix}{stream}", record, maxlen=5000, approximate=True)
        except Exception as exc:
            logger.warning("Unable to publish event %s: %s", event_type, exc)

    def publish_session(self, session_id: str, payload: Dict[str, Any]) -> None:
        self.publish_event("session.update", {"session_id": session_id, **payload}, stream="sessions")

    def publish_decision(self, decision: Dict[str, Any]) -> None:
        self.publish_event("decision.recorded", decision, stream="decisions")

    def publish_outcome(self, outcome: Dict[str, Any]) -> None:
        self.publish_event("outcome.recorded", outcome, stream="outcomes")

    def get_recent_stream(self, stream: str, count: int = 20):
        client = self.client
        if client is None:
            return []
        try:
            entries = client.xrevrange(f"{self.stream_prefix}{stream}", count=count)
            return [{"id": entry[0], **entry[1]} for entry in entries]
        except Exception:
            return []
