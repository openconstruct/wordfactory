"""Assemble finished items into one export by TOKEN budget, not row count.

Mixing by rows is how a 32:1 supervised-token imbalance happens without anyone choosing it. Here each component
asks for a share of a token budget (supervised tokens by default, the ones the loss actually sees), and records
are sampled until the share is met. Spec file (JSON):

    {
      "output": "sft-redo-v1",
      "tokenizer": "ling-3.0-tiny-base",        # optional; defaults like the tokens command
      "max_len": 4096,                          # records longer than this are excluded (they'd be dropped later)
      "seed": 7,
      "unit": "supervised",                     # or "tokens" (everything, prompt included)
      "budget": 30000000,
      "components": [
        {"item": "persona-a.jsonl", "share": 0.6},
        {"item": "tool-b.jsonl", "share": 0.4, "tools_json": "references/tools.json",
         "tools_mode": "full", "max_repeats": 1},
        {"item": "longform.jsonl", "tokens": 2000000},
        {"item": "edge-cases.jsonl", "all": true}
      ]
    }

``share`` is of ``budget``; ``tokens`` is an absolute amount in ``unit``; ``all`` takes every eligible record once.
``tools_json`` writes the schema block into each record's ``tools`` field, so the export says exactly what will be
tokenized (``subset`` picks a deterministic per-record subset). ``max_repeats`` > 1 allows a record to appear up
to that many times when a component is too small for its share; the default refuses and says how short it is.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
from collections import Counter
from pathlib import Path

from . import core, finished, tokenization
from .sft_tokenize import norm_messages, pick_tools

UNITS = ("supervised", "tokens")


def _spec(root, path):
    spec = core.read_json(path)
    if not isinstance(spec, dict) or not isinstance(spec.get("components"), list) or not spec["components"]:
        raise ValueError("Mix spec needs a non-empty components list")
    unit = spec.get("unit", "supervised")
    if unit not in UNITS:
        raise ValueError(f"unit must be one of {UNITS}")
    budget = spec.get("budget")
    shares = 0.0
    for c in spec["components"]:
        modes = [k for k in ("share", "tokens", "all") if c.get(k) not in (None, False)]
        if len(modes) != 1:
            raise ValueError(f"component {c.get('item')!r}: give exactly one of share, tokens, all")
        if "share" in modes:
            if not isinstance(c["share"], (int, float)) or c["share"] <= 0:
                raise ValueError(f"component {c.get('item')!r}: share must be positive")
            shares += c["share"]
        if "tokens" in modes and (not isinstance(c["tokens"], int) or c["tokens"] <= 0):
            raise ValueError(f"component {c.get('item')!r}: tokens must be a positive integer")
        mr = c.get("max_repeats", 1)
        if not isinstance(mr, int) or mr < 1:
            raise ValueError(f"component {c.get('item')!r}: max_repeats must be an integer >= 1")
        if c.get("tools_mode", "full") not in ("full", "subset"):
            raise ValueError(f"component {c.get('item')!r}: tools_mode must be full or subset")
    if shares:
        if not isinstance(budget, int) or budget <= 0:
            raise ValueError("Components with share need a positive integer budget")
        if abs(shares - 1.0) > 1e-6:
            raise ValueError(f"shares add up to {shares:g}, not 1")
    return spec, unit


def _tools_fn(root, comp, seed, cfg):
    """Return (tools_for(line, msgs), tools_info). Deterministic per record line, independent of selection."""
    all_tools, info = tokenization.load_tools(root, comp.get("tools_json"))
    if all_tools is None:
        return (lambda line, msgs, row: None), None
    mode = comp.get("tools_mode", "full")
    kmin, kmax = comp.get("subset_min", cfg["subset_min"]), comp.get("subset_max", cfg["subset_max"])
    info = dict(info, mode=mode, subset_min=kmin if mode == "subset" else None, subset_max=kmax if mode == "subset" else None)

    def fn(line, msgs, row):
        if row.get("tools") is not None:  # the record already says what it was written against
            return row["tools"]
        if mode == "full":
            return all_tools
        return pick_tools(msgs, all_tools, "subset", random.Random(f"{seed}:{comp['item']}:{line}"), kmin, kmax)
    return fn, info


def _counts(root, path, meta, enc, man, tools_fn, tools_info, seed):
    """Per-record (tokens, supervised, error), cached next to the finished item per tokenizer+tools setting."""
    key = hashlib.sha256(json.dumps({"item": meta["sha256"], "tok": man["files"]["tokenizer.json"],
                                     "tpl": man["files"]["chat_template.jinja"], "fmt": man["format"],
                                     "tools": tools_info, "seed": seed if (tools_info or {}).get("mode") == "subset" else None},
                                    sort_keys=True).encode()).hexdigest()[:16]
    cache = root / "finished" / "metadata" / f"{path.name}.tokcounts-{key}.jsonl"
    if cache.is_file():
        rows = list(core.rows(cache))
        if len(rows) == meta["records"]:
            return {r["line"]: (r.get("tokens"), r.get("supervised"), r.get("error")) for r in rows}, True
    result, batch = {}, []

    def flush():
        for line, ids, mask, err in enc.encode_many(batch):
            result[line] = (len(ids), sum(mask), err) if ids is not None else (None, None, err)
        batch.clear()

    for line, row in enumerate(core.rows(path), 1):
        try:
            msgs = norm_messages(row)
            batch.append((line, msgs, tools_fn(line, msgs, row)))
        except Exception as e:
            result[line] = (None, None, str(e)[:60])
        if len(batch) >= tokenization.BATCH:
            flush()
    if batch:
        flush()
    core.jsonl(cache, [{"line": k, "tokens": v[0], "supervised": v[1], "error": v[2]} for k, v in sorted(result.items())])
    return result, False


def _select(counts, unit, target, max_repeats, rng_key, take_all, max_len):
    eligible = [ln for ln, (t, s, e) in sorted(counts.items()) if e is None and t is not None and t <= max_len]
    value = {ln: counts[ln][0] if unit == "tokens" else counts[ln][1] for ln in eligible}
    if take_all:
        return [eligible], sum(value.values()), eligible
    passes, acc, reached = [], 0, False
    for p in range(max_repeats):
        if reached or not eligible:
            break
        order = list(eligible)
        random.Random(f"{rng_key}:pass{p}").shuffle(order)
        chosen = []
        for ln in order:
            if acc >= target:
                reached = True
                break
            chosen.append(ln)
            acc += value[ln]
        reached = reached or acc >= target
        # keep the last record only if it lands closer to the target than leaving it out
        if reached and chosen and acc > target and (acc - target) > (target - (acc - value[chosen[-1]])):
            acc -= value[chosen.pop()]
        passes.append(sorted(chosen))
    if not reached:
        available = sum(value.values())
        raise ValueError(f"only {available:,} eligible {unit} tokens ({len(eligible):,} records), need {target:,}"
                         + (f" (max_repeats={max_repeats})" if max_repeats > 1 else "; allow repeats with max_repeats or lower the share"))
    return passes, acc, eligible


def mix(root, spec_path):
    root = finished._project(root)
    spec_path = Path(spec_path).resolve()
    spec, unit = _spec(root, spec_path)
    output_name = finished._jsonl_name(spec.get("output"))
    output = root / "exports" / output_name
    manifest_path = output.with_suffix(".manifest.json")
    tokens_path = root / "metadata" / "assemblies" / (output_name + ".tokens.jsonl")
    lineage_path = root / "metadata" / "assemblies" / (output_name + ".lineage.jsonl")
    if any(p.exists() for p in (output, manifest_path, tokens_path, lineage_path)):
        raise ValueError("An export with this name already exists")
    cfg = tokenization.settings(root, tokenizer=spec.get("tokenizer"), max_len=spec.get("max_len"))
    seed = spec.get("seed", 7)
    enc, man = tokenization.load(root, cfg["tokenizer"])
    paths = finished._finished_paths(root, [c["item"] for c in spec["components"]])
    run = core.new_run(root, "mix")

    def op():
        core.dump(run / "spec.json", spec)
        plans = []
        for comp, path in zip(spec["components"], paths):
            meta = core.read_json(path.with_suffix(".finished.json"))
            if core.file_hash(path) != meta.get("sha256"):
                raise ValueError(f"Finished item changed since it was registered: {path.name}")
            tools_fn, tools_info = _tools_fn(root, comp, seed, cfg)
            counts, cached = _counts(root, path, meta, enc, man, tools_fn, tools_info, seed)
            target = (round(comp["share"] * spec["budget"]) if comp.get("share") else comp.get("tokens") or 0)
            try:
                passes, achieved, eligible = _select(counts, unit, target, comp.get("max_repeats", 1),
                                                     f"{seed}:{path.name}", bool(comp.get("all")), cfg["max_len"])
            except ValueError as e:
                raise ValueError(f"component {path.name}: {e}") from None
            errors = Counter(e for _t, _s, e in counts.values() if e)
            over = sum(1 for t, _s, e in counts.values() if e is None and t is not None and t > cfg["max_len"])
            plans.append((comp, path, meta, tools_fn, tools_info, counts, passes, {
                "item": path.name, "sha256": meta["sha256"], "records_in_item": meta["records"],
                "requested": None if comp.get("all") else target, "achieved": achieved,
                "records": sum(len(p) for p in passes), "unique_records": len({ln for p in passes for ln in p}),
                "passes": len(passes), "eligible_records": len(eligible),
                "excluded_over_max_len": over, "excluded_errors": dict(errors), "counts_cached": cached,
                "tools": tools_info, "validation": meta.get("validation"), "source": meta.get("source"),
                "source_provenance": meta.get("source_provenance")}))
            core.event(run, "mix_component_planned", item=path.name, achieved=achieved, records=plans[-1][-1]["records"],
                       excluded_over_max_len=over)

        output.parent.mkdir(parents=True, exist_ok=True)
        tmps = []
        try:
            fhs = []
            for target in (output, tokens_path, lineage_path):
                target.parent.mkdir(parents=True, exist_ok=True)
                fd, tmp = finished._atomic_text_target(target)
                tmps.append(tmp)
                fhs.append(os.fdopen(fd, "w", encoding="utf-8"))
            out, tok, lin = fhs
            n = 0
            sums = {"tokens": 0, "supervised": 0}
            gens = Counter()
            for comp, path, meta, tools_fn, _ti, counts, passes, info in plans:
                start = n + 1
                origin_map = {}
                lname = meta.get("lineage_file")
                if lname and (root / lname).is_file():
                    origin_map = {r["line"]: r for r in core.rows(root / lname)}
                for p, chosen in enumerate(passes):
                    want = set(chosen)
                    for line, row in enumerate(core.rows(path), 1):
                        if line not in want:
                            continue
                        clean = {k: v for k, v in row.items() if not k.startswith("_")}
                        msgs = norm_messages(row)
                        tools = tools_fn(line, msgs, row)
                        if tools is not None:
                            clean["tools"] = tools
                        out.write(json.dumps(clean, ensure_ascii=False, allow_nan=False) + "\n")
                        n += 1
                        t, s, _e = counts[line]
                        sums["tokens"] += t
                        sums["supervised"] += s
                        origin = origin_map.get(line)
                        model = row.get("_model") or (origin or {}).get("generation_model") or meta.get("generation_model") or "unknown"
                        gens[model] += 1
                        tok.write(json.dumps({"line": n, "tokens": t, "supervised": s}) + "\n")
                        lin.write(json.dumps({"line": n, "finished_item": path.name, "finished_line": line, "pass": p,
                                              "generation_model": model,
                                              "repair_model": row.get("_repair_model") or (origin or {}).get("repair_model"),
                                              "origin": (origin or {}).get("origin")}, ensure_ascii=False) + "\n")
                info["output_lines"] = [start, n]
                if core.file_hash(path) != meta["sha256"]:
                    raise ValueError(f"Finished item changed during mixing: {path.name}")
            for f in fhs:
                f.flush(); os.fsync(f.fileno()); f.close()
            if n == 0:
                raise ValueError("The mix selected no records")
            manifest = {"created": core.stamp(), "kind": "token_budget_mix", "output": str(output),
                        "output_sha256": core.file_hash(tmps[0]), "records": n, "unit": unit, "budget": spec.get("budget"),
                        "tokens": sums["tokens"], "supervised": sums["supervised"],
                        "token_count_method": "exact, imported tokenizer and chat template; see tokenizer",
                        "tokenizer": tokenization.tokenizer_identity(man), "max_len": cfg["max_len"], "seed": seed,
                        "spec": spec, "spec_sha256": core.file_hash(spec_path),
                        "generation_models_by_count": dict(gens),
                        "items": [p[-1] for p in plans],
                        "token_counts_file": str(tokens_path.relative_to(root)),
                        "lineage_file": str(lineage_path.relative_to(root)), "run": str(run)}
            os.replace(tmps[0], output)
            os.replace(tmps[1], tokens_path)
            os.replace(tmps[2], lineage_path)
            core.dump(manifest_path, manifest)
        finally:
            for t in tmps:
                t.unlink(missing_ok=True)
        core.event(run, "mix_complete", output=str(output), records=n, **sums)
        return _summary(manifest)

    return core.finish(run, "mix", op)


def _summary(m):
    total = m[m["unit"]] or 1
    lines = [f"Mixed {m['records']:,} records → {m['output']}",
             f"  {m['tokens']:,} tokens, {m['supervised']:,} supervised; budget unit: {m['unit']}"
             + (f", budget {m['budget']:,}" if m.get("budget") else ""), "",
             "| Item | Requested | Achieved | Share | Records | Passes | Excluded >max_len |", "|---|---:|---:|---:|---:|---:|---:|"]
    for it in m["items"]:
        req = "all" if it["requested"] is None else f"{it['requested']:,}"
        lines.append(f"| {it['item']} | {req} | {it['achieved']:,} | {it['achieved'] / total:.1%} | {it['records']:,} | "
                     f"{it['passes']} | {it['excluded_over_max_len']:,} |")
    warn = [it for it in m["items"] if it["excluded_over_max_len"]]
    for it in warn:
        pct = it["excluded_over_max_len"] / max(it["records_in_item"], 1)
        lines.append(f"\nWARNING: {it['item']}: {it['excluded_over_max_len']:,} records ({pct:.1%}) are over max_len "
                     f"{m['max_len']:,} and were left out. Long examples are often the multi-step ones; run `tokens` on "
                     "the item to see which.")
    return "\n".join(lines)
