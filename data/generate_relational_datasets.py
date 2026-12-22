"""Generate relational real estate datasets: projects.csv, units.csv, transactions.csv."""

import csv
import random
from pathlib import Path

LOCALITIES = [
    ("Satellite", "Ahmedabad"),
    ("Prahlad Nagar", "Ahmedabad"),
    ("Bopal", "Ahmedabad"),
    ("SG Highway", "Ahmedabad"),
    ("Gota", "Ahmedabad"),
    ("Thaltej", "Ahmedabad"),
]

DEVELOPERS = ["DEV-01", "DEV-02", "DEV-03", "DEV-04", "DEV-05"]
STATUSES = ["Upcoming", "Active", "Completed"]


def generate_relational_datasets(output_dir: Path, seed: int = 42) -> None:
    rng = random.Random(seed)
    output_dir.mkdir(parents=True, exist_ok=True)

    projects = []
    units = []
    transactions = []

    unit_counter = 1
    txn_counter = 1

    for p_idx in range(1, 31):
        pid = f"PRJ-{p_idx:03d}"
        prop_type = "Residential" if p_idx <= 20 else "Commercial"
        locality, city = rng.choice(LOCALITIES)
        dev_id = rng.choice(DEVELOPERS)
        status = rng.choices(STATUSES, weights=[0.2, 0.5, 0.3], k=1)[0]
        launch_year = rng.choice([2022, 2023, 2024])
        poss_year = launch_year + rng.choice([2, 3])
        launch_date = f"{launch_year}-{rng.randint(1, 12):02d}-01"
        possession_date = f"{poss_year}-{rng.randint(1, 12):02d}-01"

        projects.append({
            "project_id": pid,
            "project_name": f"{locality} {'Residency' if prop_type == 'Residential' else 'Square'} {p_idx}",
            "developer_id": dev_id,
            "property_type": prop_type,
            "locality": locality,
            "city": city,
            "project_status": status,
            "launch_date": launch_date,
            "possession_date": possession_date,
        })

        num_units = rng.randint(8, 15)
        for _ in range(num_units):
            uid = f"UNIT-{unit_counter:04d}"
            unit_counter += 1
            if prop_type == "Residential":
                utype = rng.choice(["1BHK", "2BHK", "3BHK"])
                sqft = rng.randint(700, 1900)
                ppsf = rng.randint(4200, 8500)
            else:
                utype = rng.choice(["office", "shop"])
                sqft = rng.randint(450, 2500)
                ppsf = rng.randint(6500, 12500)

            price = sqft * ppsf
            avail = rng.choices(["Available", "Sold", "Reserved"], weights=[0.4, 0.5, 0.1], k=1)[0]
            floor = rng.randint(1, 14)

            units.append({
                "unit_id": uid,
                "project_id": pid,
                "unit_type": utype,
                "area_sqft": sqft,
                "price": price,
                "availability_status": avail,
                "floor_number": floor,
            })

            if avail == "Sold":
                discount = rng.choice([0, 50000, 100000, 150000])
                txn_price = max(price - discount, 100000)
                txn_date = f"{rng.choice([2024, 2025, 2026])}-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}"
                transactions.append({
                    "transaction_id": f"TXN-{txn_counter:04d}",
                    "unit_id": uid,
                    "transaction_date": txn_date,
                    "transaction_price": txn_price,
                    "discount": discount,
                })
                txn_counter += 1

    # Inject intentional anomalies for Phase 3 validation testing:
    # 1. Possession before launch
    projects[0]["launch_date"] = "2025-06-01"
    projects[0]["possession_date"] = "2024-01-01"
    # 2. Invalid price (0) and invalid area (-100)
    units[0]["price"] = 0
    units[1]["area_sqft"] = -100
    # 3. Duplicate unit_id
    units[2]["unit_id"] = units[3]["unit_id"]
    # 4. Orphan unit referencing nonexistent project_id
    units[4]["project_id"] = "PRJ-999"

    def _write(name: str, fieldnames: list, data: list) -> None:
        with (output_dir / name).open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            w.writerows(data)

    _write("projects.csv", list(projects[0].keys()), projects)
    _write("units.csv", list(units[0].keys()), units)
    _write("transactions.csv", list(transactions[0].keys()), transactions)


if __name__ == "__main__":
    out = Path(__file__).parent
    generate_relational_datasets(out)
    print(f"Generated projects.csv, units.csv, transactions.csv in {out}")

