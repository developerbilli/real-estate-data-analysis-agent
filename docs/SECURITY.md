# Security & Governance Controls

1. **File Upload Security**: Extension whitelist (`.csv`, `.xlsx`, `.xls`), 50 MB size limit, encoding validation, and `secure_filename` sanitization.
2. **Formula-Injection Protection**: All exported CSV cells starting with `=`, `+`, `-`, `@`, `\t`, or `\r` are prefixed with `'` via `sanitize_csv_cell()`.
3. **Dataset Isolation & Immutability**: Source files are stored immutably with SHA-256 checksums; cleaning operations never mutate original files.
4. **Backend Approval Enforcement**: `ApprovalManager.enforce()` blocks unauthorized actions regardless of frontend state or LLM-generated claims.
5. **Prompt Injection Defense**: Untrusted dataset text is never executed as code; deterministic Python calculators compute all KPIs.
6. **Audit Logging**: Every human approval/rejection is logged with actor, action, and UTC timestamp.

