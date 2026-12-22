"""Risk Agent: detects high unsold inventory, oversupply, and developer concentration risks."""

from collections import defaultdict
from typing import Any, Dict, List

from .models import ProjectRecord


class RiskAgent:
    """Identifies business risks while contextualizing unsold inventory by project status."""

    def analyze_risks(self, records: List[ProjectRecord]) -> Dict[str, Any]:
        risks: List[str] = []

        # 1. Area + property_type unsold inventory risk
        grouped: Dict[tuple, List[ProjectRecord]] = defaultdict(list)
        for r in records:
            grouped[(r.area, r.property_type)].append(r)

        high_unsold_segments = []
        for (area, ptype), items in grouped.items():
            total_u = sum(r.total_units for r in items)
            avail_u = sum(r.available_units for r in items)
            if total_u == 0:
                continue
            unsold_pct = (avail_u / total_u) * 100
            completed_count = sum(1 for r in items if r.project_status == "Completed")
            if unsold_pct >= 60.0 and len(items) >= 3:
                high_unsold_segments.append({
                    "area": area,
                    "property_type": ptype,
                    "unsold_pct": round(unsold_pct, 2),
                    "projects": len(items),
                    "completed_projects": completed_count,
                })
                risks.append(
                    f"{ptype} properties in {area} have {unsold_pct:.1f}% unsold inventory "
                    f"across {len(items)} projects ({completed_count} already Completed)."
                )

        # 2. Developer concentration / upcoming backlog
        dev_upcoming: Dict[str, int] = defaultdict(int)
        for r in records:
            if r.project_status == "Upcoming":
                dev_upcoming[r.developer] += 1

        for dev, count in sorted(dev_upcoming.items(), key=lambda x: x[1], reverse=True)[:3]:
            if count >= 25:
                risks.append(
                    f"Developer '{dev}' has {count} Upcoming projects; monitor execution capacity "
                    f"and possession timelines."
                )

        return {
            "high_unsold_segments": high_unsold_segments,
            "risk_flags": risks,
        }

