"""Generate a realistic 1,250-project real estate inventory dataset with intentional anomalies."""

import csv
import random
from pathlib import Path

AREAS = [
    "Area A", "Area B", "Area C", "Area D", "Area E", "Area F",
    "Area G", "Area H", "Area I", "Area J", "Area K", "Area L",
    "Area M", "Area N", "Area O", "Area P", "Area Q", "Area R",
]

DEVELOPERS = [
    "Apex Builders", "Skyline Realty", "UrbanNest Group", "Prestige Homes",
    "MetroSpace Infra", "GreenField Developers", "Horizon Estates", "Crown Constructions",
]

STATUSES = ["Active", "Completed", "Upcoming"]


def generate_dataset(output_path: Path, seed: int = 42) -> Path:
    """Create a 1,250-row CSV dataset (780 Residential, 470 Commercial) with test anomalies."""
    rng = random.Random(seed)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "project_id",
        "project_name",
        "property_type",
        "area",
        "price",
        "price_per_sqft",
        "total_units",
        "available_units",
        "sold_units",
        "project_status",
        "possession_date",
        "developer",
    ]

    # Area base price_per_sqft (in INR)
    area_base_ppsf = {
        area: rng.randint(3500, 10500) for area in AREAS
    }

    rows = []
    # 780 Residential + 470 Commercial = 1,250 projects
    types = ["Residential"] * 780 + ["Commercial"] * 470
    rng.shuffle(types)

    for idx, prop_type in enumerate(types, start=1):
        area = rng.choice(AREAS)
        status = rng.choices(STATUSES, weights=[0.5, 0.3, 0.2], k=1)[0]
        developer = rng.choice(DEVELOPERS)

        base_ppsf = area_base_ppsf[area]
        if prop_type == "Commercial":
            ppsf = int(base_ppsf * rng.uniform(1.15, 1.55))
        else:
            ppsf = int(base_ppsf * rng.uniform(0.85, 1.15))

        sqft = rng.randint(650, 2400) if prop_type == "Residential" else rng.randint(400, 3500)
        price = ppsf * sqft

        total_units = rng.randint(40, 220)
        if status == "Completed":
            sold_ratio = rng.uniform(0.82, 1.0)
        elif status == "Active":
            sold_ratio = rng.uniform(0.35, 0.85)
        else:
            sold_ratio = rng.uniform(0.05, 0.35)

        # Make Area A commercial have higher unsold inventory for risk demo
        if area == "Area A" and prop_type == "Commercial":
            sold_ratio = rng.uniform(0.15, 0.30)

        sold_units = int(total_units * sold_ratio)
        available_units = total_units - sold_units

        year = rng.choice([2025, 2026, 2027, 2028])
        month = rng.randint(1, 12)
        possession_date = f"{year}-{month:02d}-01"

        rows.append({
            "project_id": f"PRJ-{idx:04d}",
            "project_name": f"{area} {prop_type[:3]} Tower {idx}",
            "property_type": prop_type,
            "area": area,
            "price": price,
            "price_per_sqft": ppsf,
            "total_units": total_units,
            "available_units": available_units,
            "sold_units": sold_units,
            "project_status": status,
            "possession_date": possession_date,
            "developer": developer,
        })

    # Inject intentional anomalies for Data Profiling & Self-Correction demo:
    # 1. Available units (500) > Total units (400)
    rows[0]["total_units"] = 400
    rows[0]["available_units"] = 500
    rows[0]["sold_units"] = 100

    # 2. Missing price
    rows[1]["price"] = ""

    # 3. Duplicate project_id
    rows[2]["project_id"] = rows[3]["project_id"]

    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    return output_path


if __name__ == "__main__":
    out = Path(__file__).parent / "real_estate_inventory.csv"
    generate_dataset(out)
    print(f"Generated {out}")

