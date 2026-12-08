"""Chat-SFT tokenization core, kept byte-compatible with the reference ``tokenize_sft.py`` script.

The rules are the ones that script was written to enforce (the IRIS looping failure):

* Render with the model's own chat template, so training format == inference format.
* Loss covers assistant content AND the token that closes the turn; the assistant header is masked.
* If the conversation ends on an assistant turn, EOS is appended and is also in the loss.
* NEVER truncate. Over-length examples are dropped and counted, never cut.
* Every example is audited; audit failures abort before anything is written.

Differences from the script, none of which change output on the same input:

* The turn markers live in a ``ChatFormat`` so another template can be described without editing code.
  ``LING`` reproduces the script's constants exactly.
* A record may carry its own ``tools`` list; it wins over the global schema file. Records without one
  consume the subset RNG exactly as the script does.
* Token ids and masks are held as compact arrays (5 bytes/token instead of ~36), and texts are encoded
  in batches. Output files are identical.

``tokenizers`` and ``jinja2`` are optional dependencies (``pip install wordfactory[tokenize]``).
"""
from __future__ import annotations

import json
import re
from array import array
from dataclasses import dataclass, field

ROLEMAP = {"human": "user", "gpt": "assistant", "bot": "assistant", "model": "assistant"}


@dataclass(frozen=True)
class ChatFormat:
    name: str
    assistant_header: str
    turn_end: str
    eos: str
    forbidden_in_content: tuple = ()
    expected_ids: dict = field(default_factory=dict)

    def as_dict(self):
        return {"name": self.name, "assistant_header": self.assistant_header, "turn_end": self.turn_end,
                "eos": self.eos, "forbidden_in_content": list(self.forbidden_in_content),
                "expected_ids": dict(self.expected_ids)}

    @classmethod
    def from_dict(cls, d):
        return cls(name=d["name"], assistant_header=d["assistant_header"], turn_end=d["turn_end"], eos=d["eos"],
                   forbidden_in_content=tuple(d.get("forbidden_in_content") or ()),
                   expected_ids=dict(d.get("expected_ids") or {}))


# Ling / Bailing: an assistant turn closes with <|role_end|> (156895), not the tokenizer EOS <|endoftext|> (156892).
LING = ChatFormat("ling", "<role>ASSISTANT</role>", "<|role_end|>", "<|endoftext|>",
                  ("<|role_end|>", "<|endoftext|>", "<role>"),
                  {"<|endoftext|>": 156892, "<|role_end|>": 156895})


def require_deps():
    missing = []
    try:
        import tokenizers  # noqa: F401
    except ImportError:
        missing.append("tokenizers")
    try:
        import jinja2  # noqa: F401
    except ImportError:
        missing.append("jinja2")
    if missing:
        raise RuntimeError("Tokenization needs optional packages: " + ", ".join(missing)
                           + " (pip install --user " + " ".join(missing) + ")")


def load_template_text(text):
    require_deps()
    from jinja2.sandbox import ImmutableSandboxedEnvironment
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
    env.policies["json.dumps_kwargs"] = {"ensure_ascii": False}
    # Ling's template calls tojson(ensure_ascii=False); stock Jinja tojson rejects the kwarg. Same override HF uses.
    env.filters["tojson"] = lambda x, ensure_ascii=False, indent=None, separators=None, sort_keys=False: \
        json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)

    def raise_exception(m):
        raise ValueError(m)
    env.globals["raise_exception"] = raise_exception
    return env.from_string(text)


def norm_messages(row):
    msgs = row.get("messages")
    if msgs is None and "conversations" in row:
        msgs = [{"role": ROLEMAP.get(m.get("from"), m.get("from")), "content": m.get("value")} for m in row["conversations"]]
    if not msgs:
        raise ValueError("no messages")
    out = []
    for m in msgs:
        if m.get("role") not in ("system", "user", "assistant", "tool"):
            raise ValueError(f"bad role {m.get('role')!r}")
        if not isinstance(m.get("content"), str):
            raise ValueError("non-string content")
        out.append(m)
    return out


def tool_name(t):
    return (t.get("function") or t)["name"]


def pick_tools(msgs, all_tools, mode, rng, kmin, kmax):
    """Tools block for one example. full = all schemas; subset = every tool the example calls (in registry order)
    plus random extras up to k in [kmin,kmax], so the model learns to read the list it is given."""
    if all_tools is None:
        return None
    if mode == "full":
        return all_tools
    used = {tc["function"]["name"] for m in msgs for tc in (m.get("tool_calls") or [])}
    unknown = used - {tool_name(t) for t in all_tools}
    if unknown:
        raise ValueError(f"called tool not in schema file: {sorted(unknown)}")
    k = max(rng.randint(kmin, kmax), len(used))
    extra = [t for t in all_tools if tool_name(t) not in used]
    keep = used | {tool_name(t) for t in rng.sample(extra, min(len(extra), k - len(used)))}
    return [t for t in all_tools if tool_name(t) in keep]


def tools_for_row(row, msgs, all_tools, mode, rng, kmin, kmax):
    """Per-record ``tools`` wins; otherwise the script's selection (and its RNG consumption) is unchanged."""
    own = row.get("tools")
    if own is not None:
        if not isinstance(own, list) or not all(isinstance(t, dict) for t in own):
            raise ValueError("record tools must be a list of schema objects")
        return own or None
    return pick_tools(msgs, all_tools, mode, rng, kmin, kmax)


class Encoder:
    """Tokenizer + template + format, with the masking and audit rules in one place."""

    def __init__(self, tokenizer_json_path, template_text, fmt: ChatFormat):
        require_deps()
        from tokenizers import Tokenizer
        self.fmt = fmt
        self.tk = Tokenizer.from_file(str(tokenizer_json_path))
        self.tpl = load_template_text(template_text)
        self.eos_id = self.tk.token_to_id(fmt.eos)
        self.turn_end_id = self.tk.token_to_id(fmt.turn_end)
        if self.eos_id is None or self.turn_end_id is None:
            raise ValueError(f"tokenizer has no single token for {fmt.eos!r} or {fmt.turn_end!r}")
        for tok, want in fmt.expected_ids.items():
            got = self.tk.token_to_id(tok)
            if got != want:
                raise ValueError(f"{tok} is id {got}, format {fmt.name!r} expects {want}; wrong tokenizer?")
        self.header_ids = list(self.tk.encode(fmt.assistant_header).ids)
        self.span = re.compile(re.escape(fmt.assistant_header) + r"(.*?)" + re.escape(fmt.turn_end), re.S)

    def render(self, msgs, tools):
        text = self.tpl.render(messages=msgs, tools=tools, add_generation_prompt=False)
        # content must not contain the control tokens; they would forge turn boundaries
        for m in msgs:
            if any(bad in m["content"] for bad in self.fmt.forbidden_in_content):
                raise ValueError("control token inside content")
        spans = [(m.start(1), m.end()) for m in self.span.finditer(text)]
        if not spans:
            raise ValueError("no assistant span")
        return text, spans

    def finish(self, enc, spans, msgs):
        ids = array("I", enc.ids)
        mask = array("B", bytes(len(ids)))
        for i, (s, e) in enumerate(enc.offsets):
            if e > s and any(a <= s and e <= b for a, b in spans):
                mask[i] = 1
        if msgs[-1]["role"] == "assistant":
            ids.append(self.eos_id)
            mask.append(1)
        return ids, mask

    def audit(self, ids, mask, msgs):
        if not any(mask):
            return "no supervised tokens"
        last = max(i for i, m in enumerate(mask) if m)
        if msgs[-1]["role"] == "assistant":
            if ids[last] != self.eos_id or ids[last - 1] != self.turn_end_id:
                return f"final turn not ...{self.fmt.turn_end}<eos> in loss"
        elif ids[last] != self.turn_end_id:
            return f"last supervised token is not {self.fmt.turn_end}"
        n_end_sup = sum(1 for i, m in enumerate(mask) if m and ids[i] == self.turn_end_id)
        n_asst = sum(1 for m in msgs if m["role"] == "assistant")
        if n_end_sup != n_asst:
            return f"{n_end_sup} supervised {self.fmt.turn_end} for {n_asst} assistant turns"
        h = self.header_ids
        for i in range(len(ids) - len(h) + 1):  # header must be masked
            if ids[i] == h[0] and list(ids[i:i + len(h)]) == h and any(mask[i:i + len(h)]):
                return "assistant header is in the loss"
        return None

    def encode_many(self, items):
        """items: list of (key, msgs, tools). Yields (key, ids, mask, error). Errors starting 'AUDIT: ' are fatal."""
        rendered, out = [], []
        for key, msgs, tools in items:
            try:
                text, spans = self.render(msgs, tools)
                rendered.append((key, msgs, text, spans))
            except Exception as e:  # same catch-all as the script: the row is skipped and counted
                out.append((key, None, None, str(e)[:60]))
        encs = self.tk.encode_batch([r[2] for r in rendered]) if rendered else []
        for (key, msgs, _text, spans), enc in zip(rendered, encs):
            ids, mask = self.finish(enc, spans, msgs)
            err = self.audit(ids, mask, msgs)
            out.append((key, ids, mask, ("AUDIT: " + err) if err else None))
        order = {it[0]: n for n, it in enumerate(items)}
        out.sort(key=lambda r: order[r[0]])
        return out
