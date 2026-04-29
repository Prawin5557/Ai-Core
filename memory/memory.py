import json
import logging
import os
from typing import Any, Dict, List, Optional

from backend.config.autonomous_ops import RedisStore

logger = logging.getLogger("ai_core.memory")


class ShortTermMemory:
    def __init__(self, *, store: Optional[RedisStore] = None, ttl_seconds: int = 900):
        self.store = store or RedisStore()
        self.ttl_seconds = ttl_seconds

    def save_session(self, session_id: str, payload: Dict[str, Any]) -> None:
        if not session_id:
            return
        self.store.set_json(f"ai_core:session:{session_id}", payload, ttl=self.ttl_seconds)

    def load_session(self, session_id: str) -> Dict[str, Any]:
        return self.store.get_json(f"ai_core:session:{session_id}", default={})


class VectorMemory:
    def __init__(self, *, store: Optional[RedisStore] = None, namespace: str = "ai_core:vector"):
        self.store = store or RedisStore()
        self.namespace = namespace

    def _vector_key(self, key: str) -> str:
        return f"{self.namespace}:{key}"

    def embed(self, text: str) -> List[float]:
        try:
            from sklearn.feature_extraction.text import TfidfVectorizer
            import numpy as np
        except ImportError:
            return [float(len(text))]

        if not text:
            return [0.0]

        model = TfidfVectorizer(max_features=32, stop_words="english")
        vector = model.fit_transform([text]).toarray()[0]
        return [float(v) for v in vector]

    def save_vector(self, key: str, text: str, metadata: Dict[str, Any]) -> None:
        vector = self.embed(text)
        self.store.set_json(self._vector_key(key), {"text": text, "vector": vector, "metadata": metadata})

    def query_similar(self, text: str, k: int = 4) -> List[Dict[str, Any]]:
        try:
            import numpy as np
        except ImportError:
            return []

        sample_vector = self.embed(text)
        records = []
        for key in self.store.scan_keys(f"{self.namespace}:*"):
            record = self.store.get_json(key, default=None)
            if not isinstance(record, dict) or "vector" not in record:
                continue
            records.append(record)

        if not records:
            return []

        distances = []
        for record in records:
            vector = record.get("vector", [])
            if not vector:
                continue
            try:
                dist = float(np.linalg.norm(np.array(sample_vector) - np.array(vector)))
            except Exception:
                continue
            distances.append((dist, record))

        distances.sort(key=lambda item: item[0])
        return [item[1] for item in distances[:k]]

    def save_recent_event(self, event_key: str, payload: Dict[str, Any]) -> None:
        content = payload.get("detail") or payload
        text = json.dumps(content, default=str)
        self.save_vector(event_key, text, payload)
