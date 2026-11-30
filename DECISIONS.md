# Architecture & Trading Decisions Log

## Phase 0 — Project Skeleton & Safety Foundations
- **Decision:** Enforce `mode: Literal["paper"]` and hard risk caps inside `src/config.py` using Pydantic.
- **Why:** Prevents accidental live execution or misconfigured risk parameters from ever running.
- **Decision:** Add `SecretRedactingFilter` to `src/logger.py`.
- **Why:** Ensures API keys and Telegram tokens can never leak into GitHub Actions logs.
