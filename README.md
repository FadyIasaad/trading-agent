# Trading Agent MVP (Paper Only)

A small, reliable, long-only daily ETF paper trading bot running on GitHub Actions.

## Quick Start (Phase 0)

1. Create a **Private** GitHub repository named `trading-agent`.
2. Upload all files from this folder into the repository.
3. Add GitHub Secrets (`Settings -> Secrets and variables -> Actions`):
   - `TELEGRAM_BOT_TOKEN`
   - `TELEGRAM_CHAT_ID`
4. Go to **Actions -> Trading Agent Daily Run -> Run workflow**.
5. Verify the run turns green in under 1 minute and you receive a Telegram message.

## Emergency Stop (HALT)
Create an empty file named `state/HALT` and commit it. The bot will stop taking any actions and send a HALT alert until you delete `state/HALT`.
