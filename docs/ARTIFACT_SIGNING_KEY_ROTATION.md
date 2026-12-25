# Artifact Signing Key Management & Rotation Guide (SEC-02)

AutoSage separates internal model/split provenance signing (`ARTIFACT_SIGNING_KEY`) from both JWT signing (`SECRET_KEY`) and database credential encryption (`ENCRYPTION_KEY`) in `services/core-engine/services/artifact_security.py`.

---

## 1. Generate a Dedicated Key

```bash
python -c "import secrets; print('ARTIFACT_SIGNING_KEY=' + secrets.token_urlsafe(48))"
```

Never reuse `SECRET_KEY` or `ENCRYPTION_KEY`. Production startup rejects missing, weak, placeholder, or duplicate keys.

---

## 2. Migrating Legacy `SECRET_KEY`-Signed Artifacts

Artifacts signed before `ARTIFACT_SIGNING_KEY` separation used `autosage-artifact-provenance-v1:` derived from `SECRET_KEY`.

1. Back up object storage (`S3_BUCKET_MODELS` / `LOCAL_STORAGE_DIR`) and database metadata.
2. Deploy with:
   - `SECRET_KEY=<existing-jwt-secret>`
   - `ARTIFACT_SIGNING_KEY=<new-dedicated-signing-key>`
   - `ALLOW_LEGACY_SECRET_KEY_ARTIFACT_VERIFY=true`
   New training runs sign strictly with `ARTIFACT_SIGNING_KEY`, while legacy artifacts continue verifying cleanly.
3. Re-sign trusted internal stored artifacts (`artifact_format in ('joblib', 'torch_state')`, plus `eval_split.joblib`) using `artifact_security.resign_artifact_bytes(...)` in a maintenance script (never re-sign external `framework == 'custom'` uploads).
4. Set `ALLOW_LEGACY_SECRET_KEY_ARTIFACT_VERIFY=false` once migration completes.

---

## 3. Zero-Downtime `ARTIFACT_SIGNING_KEY` Rotation

1. Generate `<new-artifact-signing-key>`.
2. Set `ARTIFACT_SIGNING_KEY=<new-artifact-signing-key>` and `ARTIFACT_SIGNING_FALLBACK_KEYS=<old-artifact-signing-key>`.
3. Re-sign stored internal model artifacts using `artifact_security.resign_artifact_bytes(...)`.
4. Remove `<old-artifact-signing-key>` from `ARTIFACT_SIGNING_FALLBACK_KEYS`.
