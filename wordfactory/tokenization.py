"""Tokenizer import, real token counts, and final tokenization into the trainer's binary format.

Layout inside a project:

    tokenizers/<name>/tokenizer.json, chat_template.jinja, [tokenizer_config.json], manifest.json
    exports/<name>.tok/{train,val}.{ids.u32,mask.u8,offs.i64}, meta.json, report.json

Tokenizing is the last step: it reads a finished or assembled JSONL and never changes it, so the readable
dataset stays the source of truth and can be re-tokenized for another model.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import random
import shutil
import sys
import tempfile
import urllib.error
import urllib.request
from array import array
from collections import Counter, defaultdict
from pathlib import Path

from . import core
from .sft_tokenize import LING, ChatFormat, Encoder, norm_messages, require_deps, tool_name, tools_for_row

DEFAULTS = {"max_len": 4096, "holdout": 1500, "seed": 7, "tools_json": None, "tools_mode": "full",
            "subset_min": 8, "subset_max": 16}
BATCH = 512
HF = "https://huggingface.co"


# ---------------------------------------------------------------- settings

def settings(root, **overrides):
    """Project ``config.json`` → ``tokenization`` block, then CLI overrides (None means 'not given')."""
    root = Path(root)
    path = root / "config.json"
    block = (core.read_json(path).get("tokenization") or {}) if path.is_file() else {}
    out = dict(DEFAULTS)
    out.update({k: v for k, v in block.items() if k in DEFAULTS or k == "tokenizer"})
    out.update({k: v for k, v in overrides.items() if v is not None})
    if out["tools_mode"] not in ("full", "subset"):
        raise ValueError("tools_mode must be full or subset")
    if not isinstance(out["max_len"], int) or out["max_len"] <= 0:
        raise ValueError("max_len must be a positive integer")
    if not out.get("tokenizer"):
        names = list_tokenizers(root)
        if len(names) != 1:
            raise ValueError("Choose a tokenizer (--tokenizer NAME or tokenization.tokenizer in config.json); "
                             f"imported: {', '.join(names) or 'none'}")
        out["tokenizer"] = names[0]
    return out


def _resolve(root, value):
    if value is None:
        return None
    p = Path(value)
    if not p.is_absolute():
        p = Path(root) / p
    return p.resolve()


def load_tools(root, tools_json):
    path = _resolve(root, tools_json)
    if path is None:
        return None, None
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list) or not all(isinstance(t, dict) for t in data):
        raise ValueError(f"{path}: expected a JSON list of tool schemas")
    names = [tool_name(t) for t in data]
    if len(set(names)) != len(names):
        raise ValueError(f"{path}: duplicate tool names")
    return data, {"path": str(path), "sha256": core.file_hash(path), "tools": len(data)}


# ---------------------------------------------------------------- import

def _fetch(url, dest=None):
    req = urllib.request.Request(url, headers={"User-Agent": "wordfactory"})
    token = os.environ.get("HF_TOKEN")
    if token and url.startswith(HF):
        req.add_header("Authorization", "Bearer " + token)
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            if dest is None:
                return r.read()
            with open(dest, "wb") as f:
                shutil.copyfileobj(r, f, 1024 * 1024)
            return dest
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return None
        raise RuntimeError(f"{url}: HTTP {e.code}") from None


def _template_from_config(cfg):
    t = cfg.get("chat_template")
    if isinstance(t, list):  # [{"name": "default", "template": ...}, ...]
        t = next((x.get("template") for x in t if x.get("name") == "default"), None)
    return t if isinstance(t, str) else None


def _detect_format(tok_path, template, header, turn_end, eos):
    if header or turn_end or eos:
        if not (header and turn_end and eos):
            raise ValueError("Give all three of --header, --turn-end and --eos, or none to auto-detect")
        # message text must never contain the markers, or it could forge a turn boundary
        return ChatFormat("custom", header, turn_end, eos, (turn_end, eos, header))
    vocab = json.loads(Path(tok_path).read_text(encoding="utf-8"))
    added = {t["content"] for t in vocab.get("added_tokens", [])}
    if LING.turn_end in added and LING.assistant_header in template:
        return LING
    raise ValueError("Unknown chat format. Pass --header (text that opens an assistant turn), --turn-end "
                     "(single token that closes it) and --eos")


PROBE_TOOLS = [{"type": "function", "function": {"name": "probe_lookup", "description": "Look something up.",
                "parameters": {"type": "object", "properties": {"q": {"type": "string"}}, "required": ["q"]}}}]
PROBES = [
    ("chat", [{"role": "user", "content": "Probe question one?"},
              {"role": "assistant", "content": "Probe answer one."},
              {"role": "user", "content": "Probe question two?"},
              {"role": "assistant", "content": "Probe answer two."}], None),
    ("tool", [{"role": "user", "content": "Probe tool question?"},
              {"role": "assistant", "content": "",
               "tool_calls": [{"type": "function", "function": {"name": "probe_lookup", "arguments": {"q": "x"}}}]},
              {"role": "tool", "content": "probe result"},
              {"role": "assistant", "content": "Probe final answer."}], PROBE_TOOLS),
]


def _probe(enc):
    """Render and audit probe conversations; return renders, supervised text, and warnings."""
    results, warnings = {}, []
    for name, msgs, tools in PROBES:
        (_k, ids, mask, err), = enc.encode_many([(0, msgs, tools)])
        if err:
            raise ValueError(f"probe '{name}' failed: {err}. The format markers do not match this template.")
        text = enc.tpl.render(messages=msgs, tools=tools, add_generation_prompt=False)
        sup = enc.tk.decode([i for i, m in zip(ids, mask) if m], skip_special_tokens=False)
        results[name] = {"rendered": text, "supervised_text": sup, "tokens": len(ids), "supervised": sum(mask)}
        if "think" in text.lower():
            warnings.append(f"probe '{name}': template adds thinking markup the record did not contain "
                            "(an instruct/thinking template?). Check this is the template the model trains with.")
        if "detailed thinking" in text:
            warnings.append(f"probe '{name}': template injects a 'detailed thinking' system block into every example.")
        for m in msgs:
            if m["role"] == "assistant" and m["content"] and m["content"] not in sup:
                raise ValueError(f"probe '{name}': assistant text is not fully supervised")
            if m["role"] == "user" and m["content"] in sup:
                raise ValueError(f"probe '{name}': user text is in the loss")
    return results, warnings


def list_tokenizers(root):
    d = Path(root) / "tokenizers"
    return sorted(p.name for p in d.iterdir() if (p / "manifest.json").is_file()) if d.is_dir() else []


def import_tokenizer(root, source, name=None, revision=None, header=None, turn_end=None, eos=None, template=None):
    """Copy a tokenizer + chat template into the project, pinned and hashed.

    ``source`` is a local folder or a Hugging Face repo id. HF imports resolve ``revision`` (default main) to a
    commit sha so the import is reproducible.
    """
    require_deps()
    root = Path(root).resolve()
    if not (root / "project.json").is_file():
        raise ValueError("Project not found; run wordfactory init first")
    local = Path(source).expanduser()
    is_local = local.exists()
    name = name or (local.resolve().name if is_local else source.rstrip("/").split("/")[-1]).lower()
    if not name or Path(name).name != name or name.startswith("."):
        raise ValueError("Tokenizer name must be a plain folder name")
    target = root / "tokenizers" / name
    if target.exists():
        raise ValueError(f"Tokenizer '{name}' already exists; remove {target} first or pick --name")
    (root / "tokenizers").mkdir(exist_ok=True)
    stage = Path(tempfile.mkdtemp(dir=root / "tokenizers", prefix="." + name + "."))
    try:
        origin = {"source": str(local.resolve()) if is_local else source}
        if is_local:
            for fn in ("tokenizer.json", "chat_template.jinja", "tokenizer_config.json"):
                if (local / fn).is_file():
                    shutil.copyfile(local / fn, stage / fn)
        else:
            if "/" not in source:
                raise ValueError(f"{source}: not a local folder or an org/name Hugging Face repo id")
            rev = revision or "main"
            info = json.loads(_fetch(f"{HF}/api/models/{source}/revision/{rev}") or b"null")
            if not info or not info.get("sha"):
                raise ValueError(f"{source}@{rev}: repo or revision not found")
            sha = info["sha"]
            origin.update({"hub": HF, "repo": source, "revision": rev, "commit": sha})
            for fn in ("tokenizer.json", "chat_template.jinja", "tokenizer_config.json"):
                _fetch(f"{HF}/{source}/resolve/{sha}/{fn}", stage / fn)
                if (stage / fn).is_file() and (stage / fn).stat().st_size == 0:
                    (stage / fn).unlink()
        if not (stage / "tokenizer.json").is_file():
            raise ValueError("tokenizer.json not found (only fast tokenizers are supported)")
        cfg = core.read_json(stage / "tokenizer_config.json") if (stage / "tokenizer_config.json").is_file() else {}
        if template:
            shutil.copyfile(Path(template).expanduser(), stage / "chat_template.jinja")
            origin["template_override"] = str(Path(template).expanduser().resolve())
        elif not (stage / "chat_template.jinja").is_file():
            t = _template_from_config(cfg)
            if not t:
                raise ValueError("No chat template found (chat_template.jinja or tokenizer_config.json); pass --template")
            (stage / "chat_template.jinja").write_text(t, encoding="utf-8")
            origin["template_from"] = "tokenizer_config.json"
        tpl_text = (stage / "chat_template.jinja").read_text(encoding="utf-8")
        fmt = _detect_format(stage / "tokenizer.json", tpl_text, header, turn_end, eos)
        enc = Encoder(stage / "tokenizer.json", tpl_text, fmt)
        probes, warnings = _probe(enc)
        cfg_eos = cfg.get("eos_token")
        cfg_eos = cfg_eos.get("content") if isinstance(cfg_eos, dict) else cfg_eos
        if cfg_eos and cfg_eos != fmt.eos:
            warnings.append(f"tokenizer_config eos_token is {cfg_eos!r}; training appends {fmt.eos!r} after the final "
                            f"turn and the turn itself closes with {fmt.turn_end!r}. Make sure the server stops on these.")
        files = {fn: core.file_hash(stage / fn) for fn in sorted(os.listdir(stage)) if (stage / fn).is_file()}
        manifest = {"name": name, "imported_at": core.stamp(), "origin": origin, "files": files, "format": fmt.as_dict(),
                    "vocab_size": enc.tk.get_vocab_size(), "eos_id": enc.eos_id, "turn_end_id": enc.turn_end_id,
                    "tokenizer_config_eos": cfg_eos, "probes": probes, "warnings": warnings}
        core.dump(stage / "manifest.json", manifest)
        os.replace(stage, target)
    finally:
        if stage.exists():
            shutil.rmtree(stage)
    lines = [f"Imported tokenizer '{name}' → {target}",
             f"  origin: {origin.get('repo', origin['source'])}" + (f" @ {origin['commit'][:12]}" if 'commit' in origin else ""),
             f"  format: {fmt.name} (turn end {fmt.turn_end!r} = {enc.turn_end_id}, eos {fmt.eos!r} = {enc.eos_id})",
             f"  tokenizer.json sha256 {files['tokenizer.json'][:16]}…, template sha256 {files['chat_template.jinja'][:16]}…",
             "  probes: chat and tool conversations rendered, masked and audited OK"]
    lines += ["  WARNING: " + w for w in warnings]
    return "\n".join(lines)


def load(root, name):
    """Encoder for an imported tokenizer, refusing if any file changed since import."""
    d = Path(root) / "tokenizers" / name
    if not (d / "manifest.json").is_file():
        raise ValueError(f"Tokenizer '{name}' is not imported; imported: {', '.join(list_tokenizers(root)) or 'none'}")
    man = core.read_json(d / "manifest.json")
    for fn, digest in man["files"].items():
        if not (d / fn).is_file() or core.file_hash(d / fn) != digest:
            raise ValueError(f"Tokenizer '{name}': {fn} changed since import; re-import it")
    enc = Encoder(d / "tokenizer.json", (d / "chat_template.jinja").read_text(encoding="utf-8"),
                  ChatFormat.from_dict(man["format"]))
    return enc, man


def tokenizer_identity(man):
    return {"name": man["name"], "origin": man["origin"], "tokenizer_sha256": man["files"]["tokenizer.json"],
            "template_sha256": man["files"]["chat_template.jinja"], "format": man["format"]["name"]}


# ---------------------------------------------------------------- shared iteration

def _lineage(root, path):
    """Generation model per record line, from the finished pool or an assembly's lineage file."""
    root, path = Path(root).resolve(), Path(path).resolve()
    if path.parent == (root / "finished").resolve():
        cand = root / "finished" / "metadata" / (path.name + ".lineage.jsonl")
    elif path.parent == (root / "exports").resolve():
        cand = root / "metadata" / "assemblies" / (path.name + ".lineage.jsonl")
    else:
        return {}
    if not cand.is_file():
        return {}
    return {r["line"]: r.get("generation_model") or "unknown" for r in core.rows(cand)}


def iter_encoded(path, enc, all_tools, cfg, lineage=None, limit=0):
    """Yield (line, generator, msgs, ids, mask, err) per input line, script order and RNG use preserved."""
    trng = random.Random(cfg["seed"] + 1)
    lineage = lineage or {}
    queue, nonblank = [], 0  # entries: (line, generator, msgs, tools, error); errors wait so output stays in line order

    def flush():
        todo = [(q[0], q[2], q[3]) for q in queue if q[4] is None]
        done = {key: (ids, mask, err) for key, ids, mask, err in (enc.encode_many(todo) if todo else [])}
        for line, gen, msgs, _tools, err in queue:
            if err is not None:
                yield line, gen, None, None, None, err
            else:
                ids, mask, e = done[line]
                yield line, gen, msgs, ids, mask, e
        queue.clear()

    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            if limit and n > limit:
                break
            if not line.strip():
                queue.append((n, "unknown", None, None, "blank line"))
                continue
            nonblank += 1
            try:
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError("expected an object")
                msgs = norm_messages(row)
                tools = tools_for_row(row, msgs, all_tools, cfg["tools_mode"], trng, cfg["subset_min"], cfg["subset_max"])
            except Exception as e:
                queue.append((n, "unknown", None, None, str(e)[:60]))
                continue
            queue.append((n, row.get("_model") or lineage.get(nonblank) or "unknown", msgs, tools, None))
            if len(queue) >= BATCH:
                yield from flush()
    if queue:
        yield from flush()


def _pct(values, p):
    if not values:
        return None
    s = sorted(values)
    return s[max(0, math.ceil(p * len(s)) - 1)]


def _summary(lengths, sups, over):
    tot, sup = sum(lengths), sum(sups)
    return {"records": len(lengths), "tokens": tot, "supervised": sup,
            "sup_frac": round(sup / tot, 3) if tot else 0.0,
            "tokens_pct": {k: _pct(lengths, p) for k, p in (("p50", .5), ("p90", .9), ("p99", .99))} | {"max": max(lengths, default=None)},
            "supervised_pct": {k: _pct(sups, p) for k, p in (("p50", .5), ("p90", .9), ("p99", .99))} | {"max": max(sups, default=None)},
            "over_max_len": over}


# ---------------------------------------------------------------- count

def count(root, source, tokenizer=None, max_len=None, tools_json=None, tools_mode=None, limit=0):
    """Real token counts for a JSONL: totals, supervised tokens, percentiles, over-length, per generator."""
    root = Path(root).resolve()
    source = _resolve(root, source)
    if not source.is_file():
        raise ValueError(f"{source}: not a file")
    cfg = settings(root, tokenizer=tokenizer, max_len=max_len, tools_json=tools_json, tools_mode=tools_mode)
    enc, man = load(root, cfg["tokenizer"])
    all_tools, tools_info = load_tools(root, cfg["tools_json"])
    run = core.new_run(root, "token_count")

    def op():
        per_gen = defaultdict(lambda: ([], [], [0]))
        errors, over_lines, read = Counter(), [], 0
        tmp = run / ".counts.jsonl.tmp"
        with tmp.open("w", encoding="utf-8") as out:
            for n, gen, msgs, ids, mask, err in iter_encoded(source, enc, all_tools, cfg, _lineage(root, source), limit):
                read += 1
                rec = {"line": n, "generator": gen}
                if ids is None:
                    errors[err] += 1
                    rec["error"] = err
                else:
                    t, s = len(ids), sum(mask)
                    over = t > cfg["max_len"]
                    rec.update(tokens=t, supervised=s, over_max_len=over,
                               assistant_turns=sum(m["role"] == "assistant" for m in msgs))
                    if err and not over:
                        errors[err] += 1
                        rec["error"] = err
                    lens, sups, ov = per_gen[gen]
                    lens.append(t); sups.append(s)
                    if over:
                        ov[0] += 1
                        over_lines.append(n)
                out.write(json.dumps(rec, ensure_ascii=False) + "\n")
        os.replace(tmp, run / "counts.jsonl")
        all_l = [x for v in per_gen.values() for x in v[0]]
        all_s = [x for v in per_gen.values() for x in v[1]]
        report = {"source": str(source), "source_sha256": core.file_hash(source), "tokenizer": tokenizer_identity(man),
                  "settings": {k: cfg[k] for k in ("max_len", "tools_mode", "subset_min", "subset_max", "seed")},
                  "tools": tools_info, "read": read, "errors": dict(errors),
                  "overall": _summary(all_l, all_s, len(over_lines)), "over_max_len_lines": over_lines[:200],
                  "by_generator": {g: _summary(v[0], v[1], v[2][0]) for g, v in sorted(per_gen.items())}}
        core.dump(run / "report.json", report)
        md = _count_markdown(report)
        core.write(run / "report.md", md)
        core.event(run, "token_count_complete", source=str(source), records=read, tokens=report["overall"]["tokens"],
                   supervised=report["overall"]["supervised"], over_max_len=len(over_lines))
        return md + f"\nFull report: {run / 'report.md'}\nPer-record counts: {run / 'counts.jsonl'}"

    return core.finish(run, "token_count", op)


def _fmt(n):
    return "–" if n is None else f"{n:,}"


def _count_markdown(r):
    o, s = r["overall"], r["settings"]
    tools = f"{r['tools']['tools']} schemas, {s['tools_mode']}" if r["tools"] else "none"
    lines = [f"# Token counts: {Path(r['source']).name}", "",
             f"Tokenizer {r['tokenizer']['name']} ({r['tokenizer']['format']}), max_len {s['max_len']:,}, tools block: {tools}", "",
             f"- Records read: {r['read']:,}; encoded: {o['records']:,}; errors: {sum(r['errors'].values()):,}",
             f"- Tokens: {_fmt(o['tokens'])} total, {_fmt(o['supervised'])} supervised ({o['sup_frac']:.1%})",
             f"- Tokens per record: p50 {_fmt(o['tokens_pct']['p50'])}, p90 {_fmt(o['tokens_pct']['p90'])}, "
             f"p99 {_fmt(o['tokens_pct']['p99'])}, max {_fmt(o['tokens_pct']['max'])}",
             f"- Supervised per record: p50 {_fmt(o['supervised_pct']['p50'])}, p90 {_fmt(o['supervised_pct']['p90'])}, "
             f"p99 {_fmt(o['supervised_pct']['p99'])}, max {_fmt(o['supervised_pct']['max'])}",
             f"- **Over max_len ({s['max_len']:,}): {o['over_max_len']:,}** — these are dropped at tokenize time, never truncated"]
    if r["errors"]:
        lines.append("- Errors: " + "; ".join(f"{k} ×{v}" for k, v in sorted(r["errors"].items(), key=lambda x: -x[1])))
    if len(r["by_generator"]) > 1 or "unknown" not in r["by_generator"]:
        lines += ["", "| Generator | Records | Tokens | Supervised | Sup % | p50 | p99 | Over |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for g, v in r["by_generator"].items():
            lines.append(f"| {g} | {v['records']:,} | {v['tokens']:,} | {v['supervised']:,} | {v['sup_frac']:.1%} | "
                         f"{_fmt(v['tokens_pct']['p50'])} | {_fmt(v['tokens_pct']['p99'])} | {v['over_max_len']:,} |")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- tokenize

def _out_name(name):
    name = str(name or "").strip()
    if name.endswith(".tok"):
        name = name[:-4]
    if not name or Path(name).name != name or name.startswith("."):
        raise ValueError("Output name must be a plain name, e.g. sft-redo-v1")
    return name


def tokenize(root, source, output, tokenizer=None, max_len=None, holdout=None, seed=None, tools_json=None,
             tools_mode=None, subset_min=None, subset_max=None, limit=0):
    """Write exports/<output>.tok/ in tokenize_sft.py's format. Audit failures abort before anything is written."""
    root = Path(root).resolve()
    source = _resolve(root, source)
    if not source.is_file():
        raise ValueError(f"{source}: not a file")
    cfg = settings(root, tokenizer=tokenizer, max_len=max_len, holdout=holdout, seed=seed, tools_json=tools_json,
                   tools_mode=tools_mode, subset_min=subset_min, subset_max=subset_max)
    name = _out_name(output)
    target = root / "exports" / (name + ".tok")
    if target.exists():
        raise ValueError(f"{target} already exists")
    if sys.byteorder != "little" or array("I").itemsize != 4 or array("q").itemsize != 8:
        raise RuntimeError("Unsupported platform word sizes for the binary format")
    enc, man = load(root, cfg["tokenizer"])
    all_tools, tools_info = load_tools(root, cfg["tools_json"])
    src_manifest = source.with_suffix(".manifest.json")
    src_manifest = core.read_json(src_manifest) if src_manifest.is_file() else None
    warnings = []
    mixed_with = (src_manifest or {}).get("tokenizer")
    if mixed_with and mixed_with.get("tokenizer_sha256") != man["files"]["tokenizer.json"]:
        warnings.append(f"source was mixed with tokenizer {mixed_with.get('name')!r}; budgets and length filtering used "
                        "different counts than this tokenization")
    run = core.new_run(root, "tokenize")

    def op():
        before = core.file_hash(source)
        exs, bad, bad_lines, long_lines, gens, n = [], {}, [], [], [], 0
        for line, gen, msgs, ids, mask, err in iter_encoded(source, enc, all_tools, cfg, _lineage(root, source), limit):
            n += 1
            if ids is None:
                bad[err] = bad.get(err, 0) + 1
                bad_lines.append([line, err])
                continue
            if len(ids) > cfg["max_len"]:
                long_lines.append([line, len(ids)])  # never truncate
                continue
            if err:
                bad[err] = bad.get(err, 0) + 1
                bad_lines.append([line, err])
                continue
            exs.append((ids, mask, line, gen))
        audit_fail = {k: v for k, v in bad.items() if k.startswith("AUDIT")}
        if audit_fail:
            first = [b for b in bad_lines if b[1].startswith("AUDIT")][:20]
            raise ValueError(f"audit failures, refusing to write output: {audit_fail}; first lines: {first}")
        if not exs:
            raise ValueError("no examples survived; nothing to write")
        random.Random(cfg["seed"]).shuffle(exs)
        hv = min(cfg["holdout"], len(exs) // 10)
        parts = {"val": exs[:hv], "train": exs[hv:]}
        (root / "exports").mkdir(exist_ok=True)
        stage = Path(tempfile.mkdtemp(dir=root / "exports", prefix="." + name + ".tok."))
        try:
            meta = {"eos_id": enc.eos_id, "role_end_id": enc.turn_end_id,
                    "tokenizer_json": str(root / "tokenizers" / man["name"] / "tokenizer.json"),
                    "max_len": cfg["max_len"], "tools_json": tools_info["path"] if tools_info else None,
                    "tools_mode": cfg["tools_mode"] if tools_info else None, "read": n, "skipped": bad,
                    "dropped_over_max_len": len(long_lines)}
            split_lines = {}
            for part, ex in parts.items():
                if not ex:
                    meta[part] = {"examples": 0}
                    continue
                lens = [len(e[0]) for e in ex]
                offs = array("q", [0])
                total = 0
                with open(stage / f"{part}.ids.u32", "wb") as fi, open(stage / f"{part}.mask.u8", "wb") as fm:
                    for ids, mask, _l, _g in ex:
                        ids.tofile(fi)
                        mask.tofile(fm)
                        total += len(ids)
                        offs.append(total)
                    for fh in (fi, fm):
                        fh.flush(); os.fsync(fh.fileno())
                with open(stage / f"{part}.offs.i64", "wb") as fo:
                    offs.tofile(fo)
                    fo.flush(); os.fsync(fo.fileno())
                sup = sum(sum(e[1]) for e in ex)
                meta[part] = {"examples": len(ex), "tokens": total, "supervised": sup,
                              "sup_frac": round(sup / max(total, 1), 3), "mean_len": float(total / len(ex)),
                              "max_len_seen": max(lens)}
                split_lines[part] = [e[2] for e in ex]
            if core.file_hash(source) != before:
                raise ValueError("source changed while it was being tokenized")
            by_gen = defaultdict(lambda: [0, 0, 0])
            for ids, mask, _l, gen in exs:
                v = by_gen[gen]; v[0] += 1; v[1] += len(ids); v[2] += sum(mask)
            meta["wordfactory"] = {"created": core.stamp(), "source": str(source), "source_sha256": before,
                                   "source_manifest_sha256": src_manifest and core.file_hash(source.with_suffix(".manifest.json")),
                                   "tokenizer": tokenizer_identity(man), "tools": tools_info,
                                   "settings": {k: cfg[k] for k in ("seed", "holdout", "subset_min", "subset_max")},
                                   "by_generator": {g: {"examples": v[0], "tokens": v[1], "supervised": v[2]} for g, v in sorted(by_gen.items())},
                                   "warnings": warnings, "run": str(run)}
            report = {"skipped_lines": bad_lines, "over_max_len_lines": long_lines, "split_source_lines": split_lines}
            core.dump(stage / "report.json", report)
            core.dump(stage / "meta.json", meta)
            os.replace(stage, target)
        finally:
            if stage.exists():
                shutil.rmtree(stage)
        core.event(run, "tokenize_complete", output=str(target), examples=len(exs), dropped_over_max_len=len(long_lines),
                   skipped=sum(bad.values()))
        tr = meta["train"]
        lines = [f"Tokenized {len(exs):,} examples → {target}",
                 f"  train {tr['examples']:,} ex / {tr.get('tokens', 0):,} tok / {tr.get('supervised', 0):,} supervised "
                 f"({tr.get('sup_frac', 0):.1%}); val {meta['val']['examples']:,} ex",
                 f"  dropped over max_len {cfg['max_len']:,}: {len(long_lines):,}; skipped: {sum(bad.values()):,} "
                 f"{dict(bad) if bad else ''}".rstrip()]
        lines += ["  WARNING: " + w for w in warnings]
        return "\n".join(lines)

    return core.finish(run, "tokenize", op)
