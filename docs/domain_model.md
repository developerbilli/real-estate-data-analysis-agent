# Real Estate Domain Model

## Core Entities
- **Property Project (`projects.csv`)**: A development (e.g., *Green Valley Residency*) with `project_id`, `project_name`, `developer_id`, `property_type` (Residential/Commercial), `locality`, `city`, `project_status` (Upcoming/Active/Completed), `launch_date`, and `possession_date`.
- **Individual Property / Unit (`units.csv`)**: A sellable unit belonging to a project (`unit_id`, `project_id`, `unit_type`, `area_sqft`, `price`, `availability_status` [Available/Sold/Reserved], `floor_number`).
- **Transaction / Sale (`transactions.csv`)**: Historical sale record (`transaction_id`, `unit_id`, `transaction_date`, `transaction_price`, `discount`).
- **Developer / Builder**: Identified by `developer_id`.
- **Location / Locality**: `locality` and `city`.
- **Inventory**: Derived from unit `availability_status` without double-counting project-level aggregates.
- **Price History**: Derived from `transactions.csv` over `transaction_date`.

## Project-Level vs. Unit-Level Distinction
Project-level averages and counts must not be computed by naively averaging repeated project rows across `units.csv`, which would disproportionately weight larger projects. Always aggregate units per `project_id` first or query `projects.csv` for project-level attributes.

