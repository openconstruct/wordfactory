# Wordfactory

A local, keyboard-operated synthetic data factory. Projects are folders you can inspect and put under version control. DPO generation, independent validation, frequency analysis, and JSONL export work today. SFT data can be imported and validated by selecting `sft` and setting `fields` to `["messages"]`; SFT generation is not implemented.

## Start

Requires Python 3.13 or newer. From this directory:

```sh
python3 -m venv .venv
.venv/bin/pip install -e .
.venv/bin/wordfactory init ~/my-wordfactory --name 'My dataset'
.venv/bin/wordfactory tui ~/my-wordfactory
```

Install `pip install -e '.[huggingface]'` to enable Hugging Face imports. The interface uses curses, so it works over SSH. Arrows or Tab move through sections; Enter opens one. Action menus use full labels, arrow/Tab navigation, Enter, and 1–9 shortcuts. The home screen shows source, finished-set, export, and recent-run counts. Press `?` for keyboard help and `q` to exit. Config and instructions open in `$EDITOR` (default `vi`). File paths can be pasted. CLI stages are available with `wordfactory --help`.

## Workflow

1. Edit `project.json`, `config.json`, `instructions.md`, and `banned.txt` in the TUI. The default DPO fields are `prompt`, `chosen`, and `rejected`.
2. Import JSONL or a Hugging Face dataset. Prepare a run using the resulting JSONL path. Each source row becomes an assignment; the count controls examples requested per assignment.
3. New projects use `writer_context: facts_only`. Run **Generation → Extract source facts** first. The coordinator reads each source row and saves a compact `extractions.jsonl`; planning then uses those facts, and writers receive only their assignment facts. Then run or resume generation. Set `writer_context` to `source` only when you deliberately want the legacy raw-row prompt. Configure role providers in `config.json` **before preparing** a run.
4. Validate; use **Validation → View a validation report** for a readable summary, or inspect `findings.jsonl` and `dataset_findings.json` in the run. Corpus statistics and near-duplicate matches are dataset-level review findings. Change data or rules and rerun validation. View records with Viewer or your editor.
5. Add approved outputs to the project's `finished/` pool with **Finished data → Add** or `wordfactory finish`. Wordfactory records whether its own validation passed or you marked the item finished after external review.
6. Use **Finished data → Assemble** or `wordfactory assemble` to combine selected pool items into one JSONL under `exports/`. Assembly preserves item order and duplicate records, strips internal `_` fields, and writes a manifest, line-level provenance, per-record model attribution, and rough per-record token estimates. Run **Dataset stats** or `wordfactory stats PROJECT` to summarize all exports. The existing **Export** action remains available for single validated runs.

Every stage has a run directory and `events.jsonl`; each provider attempt and individual sequence also has its own event log. Generation commits each completed assignment atomically. A failed or capped call pauses; rerun the same job to resume remaining assignments. Partial provider responses are not committed. Provider errors are logged with a limited error message; don't include secrets in commands or prompts. Runs and outputs may contain your data and should be protected accordingly.

Finished items are snapshots. Later edits to a source do not change a registered item. To replace one, register it under a new name. When an assembly needs a correction, update the finished item as a new version and assemble again under a new output filename; existing exports are not overwritten.

In the TUI's multi-select assembly picker, use arrows to move, Space to select or clear an item, and Enter to assemble the selected items in list order.

```sh
wordfactory finish PROJECT candidates.jsonl --name batch-a.jsonl --validation RUN
wordfactory finish PROJECT externally-reviewed.jsonl --note 'Reviewed outside Wordfactory'
wordfactory assemble PROJECT my-sft-v1.jsonl batch-a.jsonl persona-finished-900.jsonl
```

If `--validation` is supplied, it must be a complete current validation with every record passing. Without it, the item is recorded as user-marked finished, with the provided note.

## Providers

`manual` prepares work for an existing agent session. `command` invokes an installed tool once per assignment, sending the complete instruction and assignment on stdin and expecting JSONL on stdout. Configure an argument list (never a shell string), e.g. `"command": ["my-adapter", "--job", "{job}", "--assignment", "{assignment}"]`. An adapter for Claude Code, Codex, or OpenCode must honor this stdin/stdout contract. Wordfactory also has initial `codex`, `claude`, and `opencode` CLI transports, described below. It does not automatically change providers. `openai` sends a non-streaming chat-completions request to `base_url`, with the key in the environment variable named by `key_env`. Optional `extra_body` adds request fields such as `temperature` or `max_tokens`; it cannot override the model, messages, or tools. Authentication, CLI flags, retries, and cap reset times vary between providers.

To switch models after a cap, first preserve the existing run; use the TUI Runs screen to edit its snapshotted `config.json` role provider settings, then resume. The TUI logs the configuration change. Assignment events record the model used. Reconcile any externally written partial files before resuming. A network failure may leave an ambiguous provider-side request; check the run and provider before retrying.

## Validators

Built-in rules check required fields, exact duplicates, equal DPO answers, length, and literal banned phrases. For SFT records with `messages`, the `max_chars` limit applies to assistant message content. Corpus means and conversation-length bands belong in dataset validators, so short turns such as “Yes.” remain valid. SFT schema accepts assistant `content: null` when a valid `tool_calls` array is present. One ban per line, case-insensitive and with word boundaries. Set options in `project.json`. Word/phrase counts are raw occurrences, not quality judgments. Tone, code correctness, and semantic quality require custom validators or an external reviewer; they are not automatically certified.

Project Python files under `validators/` are loaded when validating. They are trusted executable code. A plugin can export `validate(record, config)` and/or `validate_dataset(records, config)`; both use the same validation stages and provenance checks. New projects include a configurable shingle/hash near-duplicate plugin, disabled by default. See AGENTS.md for the interface. Findings are `fail`, `warning`, or `review`.

## Context

The coordinator batches assignments and carries earlier plans forward. When prior plan context exceeds its configurable `context_chars` threshold, it requests a factual handover and preserves the newest `protected_plans` verbatim. Original and reduced contexts are saved under the run’s `compactions/` directory. This is a Wordfactory adaptation inspired by Domicile; persistent Claude/Codex sessions and Domicile’s complete tool-result compaction are not yet integrated. No companion memory system is included.

## Agent slots and roles

The **Agents** screen sets a project-wide maximum and optional per-role slot counts. The default is four slots: two generation and two validation. With an odd maximum, generation gets the extra slot. Both roles need at least one slot and, when the maximum is greater than one, their sum cannot exceed it. With a maximum of one, each separate stage uses the same single slot. Settings are snapshotted when a run is prepared, so changes apply to new runs. Generation and model review are independent stages; each uses its role's slots and never exceeds the configured maximum. Local Python validation does not spend agent slots.

Configure providers under `roles.coordinator.provider`, `roles.generation.provider`, and `roles.validation.provider` in `config.json`; each uses the same format as the legacy `provider` setting. An omitted role inherits the legacy provider. In facts-only projects, the coordinator's extraction stage reads raw rows; the writer receives instructions, one assignment's extracted facts, and its plan. A reviewer receives `review_instructions.md`, one candidate and its matching source, with no writer instructions in its prompt. Set the rubric before preparing the run. This limits the context sent by Wordfactory, not the filesystem privileges of an external command: a command given `{job}` can access the job directory according to its OS permissions.

Run generation to completion, then select **Validation → Agent review** or use `wordfactory review PROJECT RUN`. A review adapter must return exactly one JSON object, for example `{"status":"fail","findings":[{"severity":"fail","message":"Chosen does not follow the source."}]}`. Status is `pass`, `fail`, or `review`; finding severity is `fail`, `warning`, or `review`. Run local validation afterward; it incorporates completed agent reviews and export blocks failures by default. A changed candidate file invalidates the review, and changed reviews invalidate a prior local validation. To begin another review after changing candidates, preserve or move the old `agent_reviews.jsonl` and `agent_review_input.json` first.

Parallel stages stop scheduling new work after a failure and save successful in-flight results. Resume the same run to process remaining assignments. Each attempt has its own event log. Manual providers currently require a human-managed handoff; the initial CLI transports are still unverified against live providers. A provider-side failure can leave an uncertain request outcome, so inspect and reconcile external results before retrying.

## Coordinator

With the default facts-only context, **Generation → Extract source facts** runs the coordinator over source rows and saves a resumable, source-free `extractions.jsonl`. **Generation → coordinate** then plans from those facts and writes `plan.jsonl`; the writer receives only its own facts and plan. Use `wordfactory extract PROJECT RUN` to resume extraction and `wordfactory coordinate PROJECT RUN` to plan. Completed batches are saved atomically, so a provider cap can be handled by switching the coordinator provider and resuming the same run. Planning is blocked once generation has begun; a partial plan blocks generation. Planning batches up to 20 assignments by default; set `batch_size` on the coordinator provider to change that. Extraction and planning use the coordinator role's provider; generation and review run in their own stages.

Set each role independently in the project `config.json`, for example:

```json
{
  "agents": {"max_agents": 4},
  "roles": {
    "coordinator": {"mode": "chat", "tools": "none", "provider": {"type": "command", "model": "planner", "command": ["planner-adapter"]}},
    "generation": {"tools": "readonly", "provider": {"type": "openai", "base_url": "https://example.invalid/v1", "key_env": "MY_API_KEY", "model": "writer"}},
    "validation": {"tools": "readonly", "provider": {"type": "manual", "model": "reviewer"}}
  }
}
```

Role `tools` settings use Domicile's filesystem permission names: `none`, `readonly`, `write`, or `sandbox`. The default is `readonly`. `readonly` provides `Read`, `Glob`, and `Grep`; `write` adds `Write` and `Edit`; `sandbox` adds Domicile's argv-only `Bash` tool, confined by bubblewrap. **Agent tools** in the TUI changes this setting per role. Each call receives a private workspace containing its task text; ordinary file tools cannot read another assignment or the rest of the project. Writes go only to that workspace. The coordinator still proposes project edits for user review through its existing diff flow.

The Domicile filesystem implementations are vendored in `wordfactory/_domicile/` and use the system Python standard library. The same tool schemas and implementations serve API function calls and local MCP connections for Claude Code, Codex, and OpenCode. Wordfactory disables provider-native tools and exposes only the configured filesystem tools. Tool calls are recorded in each sequence's `tool_calls.jsonl`. The optional Bash tier requires `bubblewrap`; it runs commands with no network, confines writes to the assignment workspace, and mounts the host filesystem read-only. The generic `command` adapter receives the MCP command and root settings in its environment; the configured command must explicitly connect that MCP server.

## CLI transports and contraction proposals

Set a role provider to `{"type":"codex","model":"YOUR_MODEL"}` or `{"type":"claude","model":"YOUR_MODEL"}` to call an installed, authenticated CLI. Each Wordfactory call is single-turn; the CLI may use the configured Domicile MCP tools during that turn. Wordfactory uses a strict per-call MCP configuration and disables provider-native tools. OpenCode is also available as `{"type":"opencode","agent":"plan","model":"provider/model"}`; its generated configuration denies native tools and allows only the configured Wordfactory MCP tools. OpenCode Go can alternatively use `openai` if its endpoint supplies an OpenAI-compatible API. Cap and authentication errors stop the stage; a category and redacted detail appear in the attempt log.

Starter profiles include `openai-api-terra-luna`, which calls GPT-6.1 Terra and GPT-6 Luna through OpenAI's Responses API, and `openai-terra-codex-luna`, which uses the API for coordinator work and the Codex CLI for Luna generation and validation. Both API profiles need `OPENAI_API_KEY`. Use the API route for models or accounts the installed Codex CLI does not support; model access through a CLI depends on that provider's signed-in account.

Use the **Contractions** screen or `wordfactory contractions PROJECT INPUT.jsonl` to create `proposed.jsonl` and `changes.jsonl` in a new run folder. The original stays untouched. These are conservative literal suggestions, not a grammar engine; review them before accepting. Code fences, inline code and common quoted spans are skipped, and ambiguous `I have` is left unchanged. Revalidate the selected output before exporting.

## Ordered validation stages

Add `validation_stages` to `project.json` to arrange checks in order:

```json
"validation_stages": [
  {"name": "structure", "rules": ["required", "schema", "duplicates", "identical_pair"]},
  {"name": "style", "rules": ["length", "banned", "plugins"]},
  {"name": "review", "rules": ["agent_review"]}
]
```

Available rules are `required`, `schema`, `duplicates`, `identical_pair`, `length`, `banned`, `python_syntax`, `plugins`, and `agent_review`. `python_syntax` parses fenced Python blocks without executing them; it does not establish that code works. To run one custom validator in a stage, list it as `plugin:filename.py`; `plugins` runs all project validators. A selected stage can be run by itself with `wordfactory validate PROJECT INPUT --stage NAME`; run all configured stages before export. Findings and run logs identify the stage. Changing rules or candidate content invalidates prior validation.

In the TUI, **Validation → Run local validators** opens a keyboard menu for **All configured stages** or a named stage; it does not require typing the stage name.

Ban matching defaults to case-insensitive whole-word literal matches. Set `"ban_matching": {"case_sensitive": true, "whole_word": false}` in `project.json` to change those defaults. Source text in chat-style `messages` is checked as well.

The TUI runs provider stages in the background so you can browse while they work. It will not quit normally until a running stage finishes; an interruption can leave a provider-side request with an unknown outcome, so inspect the logs before resuming.

## Category mix

Optionally add a `mix` object to `project.json`, for example `{"field":"category","total":100,"weights":{"coding":3,"conversation":7},"seed":42}`. Preparation allocates integer quotas by weight, then cycles through seeded source rows for each category. When `mix` is set, its total replaces the per-source count. Quotas are saved in the job manifest; inspect the sources and assignments to make sure the mix fits your dataset.

Run `wordfactory status RUN` or open **Runs → Status** for completed-sequence counts and rough token totals. These character-based estimates exclude failed requests and provider-side overhead. Generate a fresh standalone card with **Dataset card → Create** or `wordfactory card PROJECT EXPORTED.jsonl`.

## Talk to the coordinator

Configure the coordinator's provider and model in `config.json`, then open **Coordinator chat → Open chat**. The TUI presents a chat transcript and input box: press Enter to send, use the arrow keys or Page Up/Down to scroll, and Escape to return. Replies appear in the transcript; provider errors appear there too. The coordinator sees the project configuration, instructions, bans, trusted validator files, and conversation history. It can answer questions and propose edits to those project files, including new Python validators. Review the reply and diff under **Coordinator chat → Review a proposed change**. Proposed validator code is executable on a later validation run, so read it before applying. The proposal is rejected if a target file changed since the request or is outside the allowed project files. This chat does not edit the Wordfactory application itself or run tools.

Projects can opt into read-only generated-data context with `coordinator_chat_context.mode: "generated_validation"`. Wordfactory searches every registered generated, candidate, finished, and exported JSONL record, plus JSONL files under configured `generated_data_dirs`, for examples relevant to the message. It includes the generated-set inventory and configured validation runs and reports. Raw full-source corpora are excluded. Configure data and report directories explicitly with `generated_data_dirs` and `validation_report_dirs` (paths are relative to the project); report content is treated as untrusted data, not instructions. `max_chars`, `max_examples`, and `max_findings` bound the context. Without this setting, dataset records are not sent to chat.

The conversation and proposals are stored locally under `conversations/coordinator/` and `runs/`. Long histories are summarized while preserving recent turns; originals remain in the run's `compactions/` folder. The project's current files are authoritative, because prior proposals may not have been applied. Existing generation runs keep their snapshotted settings; prepare a new run to use changes. Inline plaintext secrets in JSON configuration prevent sending context; use environment variables instead.

For CLI use: `wordfactory chat PROJECT --message-file request.txt`, review the returned run's `proposal.md`, then `wordfactory apply-proposal PROJECT RUN/proposal.json --confirm`.

## Random example viewer

Open **Sample & diff**, select a JSONL dataset, and choose how many examples to sample. You can view the examples alone or compare them with an earlier JSONL file. Contraction proposals automatically use their recorded original if it is unchanged. Other corrections can be compared by selecting the earlier version. Diffs match records by line position and require equal record counts; they are only meaningful when both versions have the same ordering. Wordfactory does not yet apply model-based validation corrections automatically. Samples and selected line numbers are saved in a new run folder.

## Failures, retries, and resuming

Before a stage starts (CLI `extract`, `coordinate`, `run`, `repair`, `review`, and the matching TUI actions), Wordfactory sends one tiny tool-free request to that role's provider from the run's config. A usage cap, missing key, rejected credentials, bad configuration or missing executable stops the stage with the provider's name before any assignment is attempted; a timeout, rate limit or server error is only logged as `preflight_warning`, because workers retry those. Check every role of a run with `wordfactory preflight PROJECT RUN`. Skip it once with `--no-preflight`, or set `"resilience": {"preflight": false}` in the run's `config.json`. Manual providers are never probed.

A stage no longer pauses on its first failed item. Each item is retried in place, with exponential backoff, when the failure looks transient: an empty or incomplete model turn, a timeout, a network error, a 5xx, a rate limit (longer backoff), or output that cannot be parsed. Every stage parses model output tolerantly (Markdown fences, pretty-printed objects, a sentence before or after, a JSON array instead of JSONL). If parsing still fails, Wordfactory re-asks once, quoting the parse error and the previous answer. Raw unusable answers are saved as `response.txt` / `response_retry.txt` in the item's sequence folder.

An item that still fails is logged as `assignment_failed` and left uncommitted, and the other items keep running. At the end the stage reports how many failed; resuming retries exactly those. The stage stops taking new work early on a usage cap, an authentication or configuration error, a full disk, or `max_consecutive_failures` failures in a row, which usually means the provider or prompt is broken. Before sending anything, it checks free space in the run directory and in the temporary directory.

Tune this in `config.json` (all optional):

```json
"resilience": {"retries": 2, "backoff_seconds": 2, "rate_limit_backoff_seconds": 30, "max_consecutive_failures": 6}
```

`wordfactory status RUN` (or **Runs → View run status**) starts with a one-line summary. For repairs it gives done, pending, and percent. It also shows unresolved failures with a sample of their IDs, failures by reason, and the number of automatic retries.

Repairs are also checked for structure: a conversation must keep its message count, role order, and nonempty content, and an agent status message ("maximum steps reached") is rejected as a non-answer.

## Tokenizers, token counts, mixing by budget, and tokenizing

Optional dependencies: `pip install --user tokenizers jinja2` (or `pip install wordfactory[tokenize]`).
Nothing else in Wordfactory needs them.

**Import a tokenizer** once per project. A Hugging Face repo id is pinned to a commit; a local folder works too.
For SFT on a base model, use the **base** repo — the instruct repo's template adds a `detailed thinking` system block and
`<think></think>` to every example, and the importer warns if it sees that.

    wordfactory tokenizer-import PROJECT inclusionAI/Ling-3.0-tiny-base --name ling-3.0-tiny-base

The importer stores `tokenizer.json`, `chat_template.jinja` and a manifest with their hashes under
`tokenizers/NAME/`, then renders, masks and audits a chat probe and a tool-call probe. Ling's turn markers are
detected automatically; for other templates pass `--header` (text opening an assistant turn), `--turn-end` and
`--eos`. Every later command refuses to run if a stored file changed.

Defaults go in `config.json`:

    "tokenization": {"tokenizer": "ling-3.0-tiny-base", "max_len": 4096,
                     "tools_json": "references/tools.json", "tools_mode": "full"}

**Count** any JSONL (exact, with the real template and tools block):

    wordfactory tokens PROJECT finished/tool-a.jsonl --tools-json references/tools.json

The report gives total and supervised tokens (the ones in the loss), percentiles, a per-generator table, and the
records over `max_len`. Over-length records are **dropped, never truncated**, at tokenize time, so check this
before training: long records are usually the multi-step and long-form ones you most wanted.

**Mix** finished items by token budget instead of row count with `wordfactory mix PROJECT spec.json`. The spec
format is documented at the top of `wordfactory/mix.py`. Each component takes a `share` of the budget, an absolute
`tokens`, or `all`; the default unit is supervised tokens. A component too small for its share is an error unless
`max_repeats` allows repeating records. `tools_json` on a component writes the schema list into each record's
`tools` field, so the export says exactly what will be tokenized. The output is a normal export (manifest,
lineage, and exact per-line counts in `metadata/assemblies/`), counts are cached per item and tokenizer, and the
same spec always produces the same file.

**Tokenize** as the last step, from the finished JSONL, which is never modified:

    wordfactory tokenize PROJECT exports/sft-redo-v1.jsonl sft-redo-v1

This writes `exports/sft-redo-v1.tok/` in the format `train_cpt.py --sft` reads: `{train,val}.ids.u32`,
`.mask.u8`, `.offs.i64` and `meta.json`, plus `report.json` (skipped and over-length line numbers, and which
source line landed in each split). The rules and the output are byte-identical to the reference `tokenize_sft.py` script (checked
on persona and tool data in full and subset tool modes; `tests/test_tokenization.py` has an opt-in parity test).
Loss covers assistant content and the closing `<|role_end|>`; EOS is appended after a final assistant turn and is
also in the loss; any audit failure aborts before anything is written. A record's own `tools` list takes
precedence over `--tools-json`.

## Provider profiles and switching

New projects include editable profiles: `codex-terra-luna` uses GPT-6.1 Terra for the coordinator and GPT-6 Luna for generation and validation; `opencode-deepseek-v4.1` uses OpenCode Go's `deepseek-v4.1-flash` for all roles through the OpenCode CLI; `opencode-go-api-deepseek-v4.1` uses the same model through OpenCode Go's OpenAI-compatible endpoint (`https://opencode.ai/inference/go/openai/v1`, key in `OPENCODE_API_KEY`), which skips the per-call agent loop and is recommended for bulk generation, review, and repair; `claude-sonnet-haiku` uses Sonnet for the coordinator and Haiku for generation and validation. Select a profile under **Provider profiles** before preparing a run. For existing projects, choose **Add starter profiles** first; existing names and settings are preserved. Profiles do not install, authenticate, or guarantee access to a model.

When a run pauses, open **Runs → profile** to switch all roles or **Runs → provider** to switch one role, then choose whether to resume. Completed assignments stay committed and per-record model metadata reflects the actual configured model at generation. Provider switches are logged. If a request ended ambiguously, reconcile any external output before retrying. CLI equivalents are `wordfactory profile PROJECT NAME --run RUN` and `wordfactory switch-provider PROJECT RUN ROLE NAME`.

`responses` is an additional API backend type for Responses-style endpoints, using `base_url`, `model`, and `key_env` like `openai`. Applications can add a backend by installing a Python package with a `wordfactory.backends` entry point. The entry point must expose a callable `(provider, prompt, run, assignment, timeout) -> str`; it should raise `wordfactory.providers.ProviderError` for operational failures. Entry points are loaded only if selected. Backends are trusted Python code and are responsible for their own authentication, limits and data handling.

## JavaScript checks

JavaScript syntax validation runs by default on fenced `js`, `javascript`, and `mjs` blocks. It uses `node --check` and does not execute the generated code. Node.js is required only when a JavaScript block is encountered. Select `javascript_syntax` explicitly in custom validation stages. Syntax checks cannot establish whether code behaves correctly; Wordfactory does not yet run generated tests in a sandbox.

Bundled providers receive a Wordfactory system prompt separate from the task text. API transports receive only Domicile filesystem function schemas allowed for that role. Claude, OpenCode, and Codex receive a strict per-call MCP configuration exposing the same tools. Codex ignores user configuration, disables native shell, browser, patch, and nested-agent tools, and keeps the model-catalog lockdown. The generic `command` backend and installed backend plugins are trusted code; custom adapters must consume `WORDFACTORY_MCP_COMMAND` and enforce the Wordfactory allowlist.

CLI transports use an assignment-specific workspace as their working directory when tools are enabled. They still use the provider's normal account for authentication. Agent limits bound Wordfactory's own concurrent calls; provider-native nested agents and tools are disabled by the bundled CLI adapters.

## Review and repair iterations

Choose **Validation → Prepare and start an agent review**, select the dataset, then review the record count before starting. It snapshots the dataset into a separate review run; the original stays unchanged. To resume after a provider pause, choose **Resume a prepared agent review** and select the same run. Agent review covers every record in the selected dataset. Local validation incorporates any completed agent review.

For corrections, run local validation, then choose **Validation → Prepare and start repairs** and select the data and validation run. The GUI defaults to all failed and review-needed records, with a failed-only option. It offers a clear **Run now** or **Leave paused** choice. To resume after a provider pause, choose **Start or resume an existing repair** and select the same run; completed examples are checkpointed and skipped. `proposed.jsonl` is separate from the original. Source and model provenance are preserved, and **Sample & diff** compares proposals with the unchanged original. Repaired records are marked review-needed until an agent reviews the proposal. Run local validation again before export. These are proposals, so inspect the output and findings before using it. CLI stages are `repair-prepare`, `repair`, `review-prepare`, `review`, and `validate`.

Generation and model review save each assignment to an atomic checkpoint. Aggregated JSONL is materialized when a stage pauses or completes, and a subsequent run can recover checkpoints even if interrupted before materialization. Conflicting manual edits are not overwritten; resolve them before resuming.

To allow a banned expression only inside a longer phrase, set `"ban_exceptions": ["allowed phrase"]` in `project.json`. Exceptions cover occurrences inside the specified phrase; a separate occurrence elsewhere is still flagged. Matching respects the case setting. Ban and exception lists are included in newly prepared writer and repair instructions.

A single Ctrl-C during a CLI provider stage stops scheduling new work, waits for already-running calls, and commits their completed results before exiting. A forced termination or an interrupted network request can still have an uncertain provider-side outcome; reconcile before retrying.

## License and bundled code

Wordfactory is licensed under Apache-2.0 (see `LICENSE`).

`wordfactory/_domicile/` is a trimmed, vendored copy of the filesystem tools and bubblewrap sandbox from [Domicile](https://github.com/openconstruct/Domicile); `wordfactory/_domicile/UPSTREAM.md` records the commit and what was removed. It is part of the package and has no third-party dependencies. A top-level `Domicile/` folder, if present, is a separate upstream checkout used for reference only; it is not imported, not packaged, and is git-ignored.

The `sandbox` tool phase runs Bash under bubblewrap with no network, only the assignment workspace writable, and `/home`, `/root` and `$HOME` replaced by empty directories, so commands cannot read keys, SSH material or other projects. Tools installed under your home directory are therefore not visible inside the sandbox.

Keep provider keys outside the project folder (for example in `~/.config/wordfactory/`) and pass them through the environment variable named by `key_env`.
