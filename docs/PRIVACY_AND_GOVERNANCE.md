# Privacy, Data Governance & Deployment Readiness

## Data Governance & Privacy (DPDP Act, 2023 Alignment)
- **Data Retention**: Uploaded datasets are retained for 90 days unless marked for archival; temporary analysis caches expire on dataset version change.
- **User Access & Ownership**: Every uploaded dataset is bound to an `owner`; non-admin users cannot access another user's datasets (`authorize_action`).
- **Deletion Procedures**: Dataset deletion removes stored versions, derived caches, and checkpoints while preserving anonymized audit-log entries.
- **Export Permissions**: CSV exports require `export_csv` role permission and apply formula-injection sanitization (`sanitize_csv_cell`).
- **Backup & Encryption**: Production backups must use AES-256 encryption at rest and TLS 1.2+ in transit.
- **Audit-Log Retention & Masking**: Audit logs are retained for 365 days; raw PII (owner names, phone numbers, emails) is masked/excluded from operational traces.

