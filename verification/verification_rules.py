"""Independent verification rules: recalculation, consistency, benchmark, and insight checks."""

from typing import Any, Dict, List, Optional


def recalculate_avg_price(unit_rows: List[Dict[str, Any]]) -> Optional[float]:
    """Independent path to recompute average unit price, deduplicating by unit_id."""
    seen = set()
    prices: List[float] = []
    for u in unit_rows:
        uid = str(u.get("unit_id", "")).strip()
        if not uid or uid in seen:
            continue
        seen.add(uid)
        try:
            p = float(u.get("price", 0))
            if p > 0:
                prices.append(p)
        except (TypeError, ValueError):
            continue
    return round(sum(prices) / len(prices), 2) if prices else None


def check_insight_contradiction(metrics: Dict[str, float], insight_text: str) -> List[str]:
    """Detect contradictions between numeric metrics and natural-language insights."""
    issues: List[str] = []
    text = insight_text.lower()
    price_chg = metrics.get("mom_price_change_pct")
    if price_chg is not None:
        if price_chg > 0 and any(w in text for w in ("declining", "falling", "dropping")):
            issues.append(
                f"Insight contradiction: price change is +{price_chg}%, but insight claims prices are declining."
            )
        elif price_chg < 0 and any(w in text for w in ("increasing", "rising", "growing")):
            issues.append(
                f"Insight contradiction: price change is {price_chg}%, but insight claims prices are increasing."
            )
    return issues

