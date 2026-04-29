from typing import Any, Dict, List
import math


class PredictionEngine:
    def forecast(self, sample: Dict[str, Any], history: List[Dict[str, Any]]) -> Dict[str, Any]:
        request_rate = float(sample.get("request_rate", 0.0))
        recent = [float(item.get("request_rate", 0.0)) for item in history[-12:] if isinstance(item, dict)]
        if len(recent) < 2:
            trend = 0.0
        else:
            x = list(range(len(recent)))
            x_mean = float(sum(x)) / len(x)
            y_mean = float(sum(recent)) / len(recent)
            numerator = sum((xi - x_mean) * (yi - y_mean) for xi, yi in zip(x, recent))
            denominator = sum((xi - x_mean) ** 2 for xi in x) or 1.0
            trend = numerator / denominator

        forecasted_requests = max(request_rate, request_rate + trend * 1.5)
        capacity_gap = max(0.0, forecasted_requests - request_rate)
        conversion_lift = 0.0
        if float(sample.get("active_users", 0.0)) > 0:
            conversion_lift = min(0.35, float(sample.get("new_leads", 0.0)) / max(1.0, float(sample.get("active_users", 1.0))))

        return {
            "forecasted_request_rate": round(forecasted_requests, 2),
            "trend_per_interval": round(trend, 4),
            "capacity_gap": round(capacity_gap, 2),
            "projected_conversion_lift": round(conversion_lift, 4),
            "confidence": round(min(0.99, max(0.0, 0.5 + abs(trend) * 0.1)), 4),
        }
