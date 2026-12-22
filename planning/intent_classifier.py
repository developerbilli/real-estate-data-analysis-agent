"""Intent classification for real estate analytical questions."""

from typing import List

SUPPORTED_INTENTS = [
    "Inventory analysis",
    "Pricing analysis",
    "Location comparison",
    "Developer comparison",
    "Market trends",
    "Risk detection",
    "Benchmark comparison",
    "Opportunity analysis",
    "General exploratory analysis",
]


class IntentClassifier:
    """Classifies natural-language questions into one or more supported intents."""

    def classify(self, question: str) -> List[str]:
        q = question.lower()
        intents: List[str] = []

        if any(k in q for k in ("inventory", "available", "unsold", "units", "projects exist")):
            intents.append("Inventory analysis")
        if any(k in q for k in ("price", "expensive", "cheapest", "affordable", "sqft")):
            intents.append("Pricing analysis")
        if any(k in q for k in ("area", "locality", "location", "compare")):
            intents.append("Location comparison")
        if any(k in q for k in ("developer", "builder")):
            intents.append("Developer comparison")
        if any(k in q for k in ("increasing", "declining", "trend", "absorption", "historical")):
            intents.append("Market trends")
        if any(k in q for k in ("risk", "unsold", "delayed", "accumulating")):
            intents.append("Risk detection")
        if any(k in q for k in ("benchmark", "external", "industry")):
            intents.append("Benchmark comparison")
        if any(k in q for k in ("opportunity", "low competition", "launch", "focus")):
            intents.append("Opportunity analysis")

        if not intents:
            intents.append("General exploratory analysis")
        return intents

