from typing import Any, Dict


class OptimizationEngine:
    def auto_tune(self, sample: Dict[str, Any], anomaly: Any, forecast: Dict[str, Any]) -> Dict[str, Any]:
        tuning = {
            "cache_ttl": 60,
            "scale_decision": "hold",
            "ui_experiment": "control",
            "api_retry_suggestion": "standard",
        }

        if anomaly.is_anomaly or sample.get("error_rate", 0.0) > 0.03 or sample.get("latency_ms", 0.0) > 800:
            tuning["cache_ttl"] = 30
            tuning["scale_decision"] = "scale_up" if forecast.get("forecasted_request_rate", 0.0) > sample.get("request_rate", 0.0) else "stabilize"
            tuning["ui_experiment"] = "adaptive_flow"
            tuning["api_retry_suggestion"] = "aggressive"
        elif sample.get("request_rate", 0.0) < 120 and sample.get("error_rate", 0.0) < 0.02:
            tuning["cache_ttl"] = 180
            tuning["scale_decision"] = "scale_down"
            tuning["ui_experiment"] = "engagement_boost"
            tuning["api_retry_suggestion"] = "economical"

        if forecast.get("projected_conversion_lift", 0.0) > 0.2:
            tuning["ui_experiment"] = "conversion_priority"

        return tuning
