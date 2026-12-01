# Project instructions — Forex-orb

## Communication

Caveman mode **ultra** is always active in this workspace (enabled 2026-12-01 by
the user). Terse technical answers; all technical substance, code, commit
messages, error strings and exact measurements stay normal. Drop the style for
security warnings and irreversible-action confirmations, then resume.

Levels: `/caveman lite|full|ultra|wenyan-*`. Off: "stop caveman" / "normal mode".

## Ground rules this repo already enforces

- Never read or print `.env` values (API keys, Telegram token). Probe shape only.
- pytest is not installed. Test suites are standalone: `python tests/test_x.py`
  printing `[PASS]/[FAIL]` and exiting non-zero on failure.
- `python -c` with multiple lines breaks under pyenv-win on Git Bash — write a
  scratch file in `logs/` (gitignored) instead, and delete it before the commit.
- Push only when asked.
