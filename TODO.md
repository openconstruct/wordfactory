# Wordfactory TODO

- [~] (Data side done: `run_status` now reports state, done/pending/percent, unresolved failures, failures by reason, retries, checkpoint and proposals paths. Still TODO: a dedicated TUI panel instead of the JSON dump.) Make long repair runs easy to track in the TUI: show completed, pending, and failed counts; distinguish running, paused, and complete states; show where per-example checkpoints live; and expose `proposed.jsonl` plus the next review/revalidation actions when ready. Keep the repair run separate from the Finished pool until the user approves it.
- [ ] Give runs readable, collision-safe display names based on dataset, stage, and example count, with a short unique suffix. Keep the current filesystem run ID stable; defer this until the active repair finishes.
- [ ] Add richer TUI summaries for each role's Domicile tool phase, workspace, and tool-call log location.
- [ ] (Rook, 2026-11-03; build while no run is active) Tokenizer options in the TUI. Menu actions for the four CLI commands: import tokenizer (HF repo id or folder, show the probe warnings), count tokens on a chosen file (show the report.md), mix (pick finished items, enter shares and budget, write and keep the spec under metadata/, then run), and tokenize (choose an export, show the result). The overview shows the active tokenizer and max_len from config.json, and lets you edit them.

## Release prep (Rook, 2026-11-06; Jerry will clean a copy for distribution, so these apply to that copy)

Blockers
- [~] (.gitignore covers *.key and .env; still TODO: move mercury.key and nebius.key to ~/.config/wordfactory/ and update ~/.bashrc) Secrets: mercury.key lives in the project folder. Keep it out of the release copy; add .gitignore and a secret/private-name scan to the release check (resonant-mind style) before any git init.
- [x] Add a LICENSE file (Apache-2.0 suggested, matches the rest of the ecosystem).
- [x] (done in the working copy; re-check the release copy) Grep the release copy for hardcoded /home/jerr, Victus paths and Liliputian project names (code, pyproject, tests, configs).
- [~] (git init done, nothing committed yet; .github/workflows/tests.yml runs with and without the tokenize extras once a remote exists) Git history plus CI that runs the test suite on push.
- [x] State clearly in the README what the bundled Domicile/ folder is (stripped copy: inference, providers, tools) vs what is a dependency.

Budget-researcher goal (Jerry: mid-run provider switching is a must)
- [x] Pre-flight check: one 1-token call to the chosen provider before launching workers; fail fast with the provider name and error.
- [ ] Automatic failover: ranked provider list per run (e.g. Mercury -> opencode -> DeepSeek); on usage_cap, log the switch and continue with pending items.
- [ ] Warn on confirm screens when the run snapshot provider differs from the project profile.
- [ ] Verify fully local operation: runs against a local OpenAI-compatible endpoint (llama.cpp), no key, no internet. Untested.
- [ ] First-run experience: sample project plus tiny example source that runs end to end on a free or local model; README quickstart that shows a result in ~10 minutes.

Quality and trust
- [ ] Audit extraction: run one short source through extraction, read the truths against the text (the builder report is a claim, not a receipt).
- [ ] One source of truth for ban lists vs validate_new.py rules.
- [ ] Dedicated TUI panel for repair progress (data side already done in run_status).
