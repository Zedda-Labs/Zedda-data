# Encryption Key Management & Zero-Downtime Rotation Guide

AutoSage Core Engine separates **JWT signing** (`SECRET_KEY`) from **at-rest credential encryption** (`ENCRYPTION_KEY`) using a `MultiFernet` keyring (`services/core-engine/services/auth_service.py`).

Encrypted database columns protected by this keyring:
- `data_connections.encrypted_config`
- `alert_channels.encrypted_url`
- `org_provider_keys.encrypted_api_key`

---

## 1. Generate Strong Keys

Generate a dedicated 32-byte Fernet `ENCRYPTION_KEY` and a distinct JWT `SECRET_KEY`:

```bash
python -c "from cryptography.fernet import Fernet; print('ENCRYPTION_KEY=' + Fernet.generate_key().decode())"
python -c "import secrets; print('SECRET_KEY=' + secrets.token_urlsafe(48))"
```

Never reuse the same value for `SECRET_KEY` and `ENCRYPTION_KEY`. Production startup fails fast if `ENCRYPTION_KEY` is missing, weak, placeholder, or identical to `SECRET_KEY`.

---

## 2. Migrating From Legacy `SECRET_KEY`-Derived Ciphertext

Prior versions derived the Fernet key directly from `SECRET_KEY`. To migrate an existing database without downtime:

1. Back up your PostgreSQL database before making key changes.
2. Deploy with:
   - `SECRET_KEY=<existing-jwt-secret>`
   - `ENCRYPTION_KEY=<new-fernet-key>`
   - `ALLOW_LEGACY_SECRET_KEY_DECRYPTION=true`
   New writes encrypt with `ENCRYPTION_KEY`, while legacy rows still decrypt via the keyring fallback.
3. Run the controlled re-encryption helper inside an authenticated maintenance window / one-off job:
   ```python
   import asyncio, database
   from services.auth_service import rotate_all_encrypted_records

   async def main():
       async with database.AsyncSessionLocal() as db:
           counts = await rotate_all_encrypted_records(db)
           await db.commit()
           print("Rotated:", counts)

   asyncio.run(main())
   ```
4. Verify connectors, alert channels, and LLM provider keys decrypt normally.
5. Set `ALLOW_LEGACY_SECRET_KEY_DECRYPTION=false` and optionally rotate `SECRET_KEY` independently.

---

## 3. Rotating `ENCRYPTION_KEY` in Production

1. Generate `<new-fernet-key>`.
2. Set `ENCRYPTION_KEY=<new-fernet-key>` and `ENCRYPTION_FALLBACK_KEYS=<old-fernet-key>` (comma-separated if multiple).
3. Run `rotate_all_encrypted_records(db)` so all stored ciphertexts are re-encrypted under `<new-fernet-key>`.
4. Remove `<old-fernet-key>` from `ENCRYPTION_FALLBACK_KEYS` on the next deploy.
