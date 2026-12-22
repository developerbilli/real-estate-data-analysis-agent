# Initial Acceptance Criteria (v1)

1. Correctly load supported CSV and Excel files with format, size, and encoding validation.
2. Calculate agreed KPIs accurately without project/unit double-counting.
3. Identify data-quality issues (missing IDs, duplicates, invalid prices/areas, inventory mismatches, orphan units, invalid dates).
4. Produce traceable metric results linked to dataset IDs and versions.
5. Flag known test anomalies without silently modifying source datasets.
6. Reject unsupported benchmark claims when external/comparability data is unavailable.
7. Stop execution when independent verification fails.
8. Never perform an unauthorized action (e.g., modifying source datasets).

