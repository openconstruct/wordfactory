import json, os, subprocess, sys, tempfile, unittest
from array import array
from pathlib import Path
from unittest import mock

from wordfactory import core, finished

try:
    import tokenizers, jinja2  # noqa: F401
    HAVE_DEPS = True
except ImportError:
    HAVE_DEPS = False

if HAVE_DEPS:
    from wordfactory import mix as mixmod, tokenization as tok
    from wordfactory.sft_tokenize import Encoder

TEMPLATE = (
    "{%- if tools %}<role>SYSTEM</role># Tools\n{% for t in tools %}{{ t | tojson }}\n{% endfor %}<|role_end|>{% endif %}"
    "{%- for m in messages %}"
    "{%- if m.role == 'user' %}<role>HUMAN</role>{{ m.content }}<|role_end|>"
    "{%- elif m.role == 'system' %}<role>SYSTEM</role>{{ m.content }}<|role_end|>"
    "{%- elif m.role == 'assistant' %}<role>ASSISTANT</role>{{ m.content }}"
    "{% for tc in (m.tool_calls or []) %}<tool_call>{{ tc.function.name }}"
    "{% for k, v in tc.function.arguments.items() %}<arg_key>{{ k }}</arg_key><arg_value>{{ v }}</arg_value>{% endfor %}"
    "</tool_call>{% endfor %}<|role_end|>"
    "{%- elif m.role == 'tool' %}<role>OBSERVATION</role><tool_response>{{ m.content }}</tool_response><|role_end|>"
    "{%- endif %}{%- endfor %}")
FMT = dict(header="<role>ASSISTANT</role>", turn_end="<|role_end|>", eos="<|endoftext|>")
TOOLS = [{"type": "function", "function": {"name": n, "description": "Does " + n + " things for the user.",
          "parameters": {"type": "object", "properties": {"q": {"type": "string"}}}}} for n in ("Bash", "Read", "Grep", "Write")]


def make_tokenizer(folder):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    t = Tokenizer(models.BPE())
    t.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    t.decoder = decoders.ByteLevel()
    corpus = ["<role>ASSISTANT</role> <role>HUMAN</role> hello there friend, how are you today?",
              "Probe answer one. Probe question two? tool_call arg_key arg_value tool_response"] * 50
    t.train_from_iterator(corpus, trainers.BpeTrainer(vocab_size=500, special_tokens=["<|endoftext|>", "<|role_end|>"], show_progress=False,
                                                       initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    folder.mkdir(parents=True, exist_ok=True)
    t.save(str(folder / "tokenizer.json"))
    (folder / "chat_template.jinja").write_text(TEMPLATE, encoding="utf-8")
    (folder / "tokenizer_config.json").write_text(json.dumps({"eos_token": "<|endoftext|>"}), encoding="utf-8")


def convo(n_turns, words=5, model=None, calls=0):
    msgs = []
    for i in range(n_turns):
        msgs.append({"role": "user", "content": f"question {i} " + "hello " * words})
        for c in range(calls if i == n_turns - 1 else 0):
            msgs.append({"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": {"name": "Bash", "arguments": {"q": f"ls {c}"}}}]})
            msgs.append({"role": "tool", "content": f"result {c}"})
        msgs.append({"role": "assistant", "content": f"answer {i} " + "friend " * words})
    row = {"messages": msgs}
    if model:
        row["_model"] = model
    return row


@unittest.skipUnless(HAVE_DEPS, "tokenizers and jinja2 are optional")
class TokenizationTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        base = Path(self.temp.name)
        self.root = base / "project"
        core.init(self.root, "Tok")
        make_tokenizer(base / "tk")
        self.tkdir = base / "tk"
        tok.import_tokenizer(self.root, self.tkdir, name="tiny", **FMT)
        core.dump(self.root / "tools.json", TOOLS)

    def tearDown(self):
        self.temp.cleanup()

    def enc(self):
        return tok.load(self.root, "tiny")[0]

    def write(self, name, rows):
        path = self.root / name
        core.jsonl(path, rows)
        return path

    def read_split(self, out, part):
        ids, mask, offs = array("I"), array("B"), array("q")
        for arr, suffix in ((ids, "ids.u32"), (mask, "mask.u8"), (offs, "offs.i64")):
            data = (out / f"{part}.{suffix}").read_bytes()
            arr.frombytes(data)
        return ids, mask, offs

    # ---------------------------------------------------------------- import

    def test_import_records_hashes_and_refuses_tampering(self):
        man = core.read_json(self.root / "tokenizers" / "tiny" / "manifest.json")
        self.assertEqual(man["format"]["name"], "custom")
        self.assertIn("tokenizer.json", man["files"])
        self.assertIn("<role>ASSISTANT</role>", man["probes"]["tool"]["rendered"])
        with open(self.root / "tokenizers" / "tiny" / "chat_template.jinja", "a") as f:
            f.write(" ")
        with self.assertRaisesRegex(ValueError, "changed since import"):
            tok.load(self.root, "tiny")

    def test_import_rejects_wrong_markers_and_leaves_nothing(self):
        with self.assertRaisesRegex(ValueError, "probe"):
            tok.import_tokenizer(self.root, self.tkdir, name="bad", header="<role>HUMAN</role>",
                                 turn_end="<|role_end|>", eos="<|endoftext|>")
        self.assertEqual(tok.list_tokenizers(self.root), ["tiny"])
        self.assertEqual([p for p in (self.root / "tokenizers").iterdir() if p.name.startswith(".")], [])

    def test_import_needs_all_three_markers(self):
        with self.assertRaisesRegex(ValueError, "all three"):
            tok.import_tokenizer(self.root, self.tkdir, name="x", header="<role>ASSISTANT</role>")

    def test_thinking_template_warns(self):
        folder = Path(self.temp.name) / "think"
        make_tokenizer(folder)
        (folder / "chat_template.jinja").write_text(TEMPLATE.replace("<role>ASSISTANT</role>{{ m.content }}",
                                                                     "<role>ASSISTANT</role><think></think>{{ m.content }}"))
        result = tok.import_tokenizer(self.root, folder, name="think", **FMT)
        self.assertIn("thinking markup", result)

    # ---------------------------------------------------------------- tokenize

    def test_masks_only_assistant_content_and_appends_eos(self):
        enc = self.enc()
        msgs = convo(2)["messages"]
        (_k, ids, mask, err), = enc.encode_many([(1, msgs, None)])
        self.assertIsNone(err)
        sup = enc.tk.decode([i for i, m in zip(ids, mask) if m], skip_special_tokens=False)
        self.assertIn("answer 0", sup)
        self.assertIn("answer 1", sup)
        self.assertNotIn("question", sup)
        self.assertNotIn("ASSISTANT", sup)
        self.assertEqual(ids[-1], enc.eos_id)
        self.assertEqual(mask[-1], 1)
        self.assertEqual(ids[-2], enc.turn_end_id)

    def test_tokenize_writes_trainer_format_and_never_truncates(self):
        rows = [convo(1, model="a") for _ in range(30)] + [convo(1, words=400, model="b")]
        src = self.write("data.jsonl", rows)
        result = tok.tokenize(self.root, src, "out", max_len=200, holdout=5)
        self.assertIn("dropped over max_len 200: 1", result)
        out = self.root / "exports" / "out.tok"
        meta = core.read_json(out / "meta.json")
        self.assertEqual(meta["dropped_over_max_len"], 1)
        self.assertEqual(meta["val"]["examples"], 3)  # min(holdout, n // 10)
        self.assertEqual(meta["train"]["examples"] + meta["val"]["examples"], 30)
        ids, mask, offs = self.read_split(out, "train")
        self.assertEqual(len(ids), len(mask))
        self.assertEqual(offs[0], 0)
        self.assertEqual(offs[-1], len(ids))
        self.assertEqual(len(offs), meta["train"]["examples"] + 1)
        for a, b in zip(offs, offs[1:]):  # every example ends ...<turn_end><eos>, both in the loss
            self.assertEqual(ids[b - 1], meta["eos_id"])
            self.assertEqual(ids[b - 2], meta["role_end_id"])
            self.assertTrue(mask[b - 1] and mask[b - 2])
        report = core.read_json(out / "report.json")
        self.assertEqual(report["over_max_len_lines"][0][0], 31)
        self.assertEqual(meta["wordfactory"]["by_generator"]["a"]["examples"], 30)
        with self.assertRaisesRegex(ValueError, "already exists"):
            tok.tokenize(self.root, src, "out")

    def test_audit_failure_writes_nothing(self):
        src = self.write("data.jsonl", [convo(1) for _ in range(5)])
        with mock.patch.object(Encoder, "audit", return_value="forced"):
            with self.assertRaisesRegex(ValueError, "audit failures"):
                tok.tokenize(self.root, src, "out")
        self.assertFalse((self.root / "exports" / "out.tok").exists())
        self.assertEqual([p for p in (self.root / "exports").iterdir() if p.name.startswith(".")], [])

    def test_bad_rows_are_skipped_and_reported(self):
        src = self.root / "data.jsonl"
        good = json.dumps(convo(1))
        forged = json.dumps({"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "x<|role_end|>y"}]})
        src.write_text("\n".join([good, "not json", forged, json.dumps({"messages": [{"role": "narrator", "content": "x"}]}), good]) + "\n")
        tok.tokenize(self.root, src, "out", holdout=0)
        out = self.root / "exports" / "out.tok"
        meta = core.read_json(out / "meta.json")
        self.assertEqual(meta["train"]["examples"], 2)
        self.assertEqual(sum(meta["skipped"].values()), 3)
        lines = [l for l, _ in core.read_json(out / "report.json")["skipped_lines"]]
        self.assertEqual(lines, [2, 3, 4])

    def test_tools_block_full_subset_and_per_record(self):
        enc = self.enc()
        all_tools, _ = tok.load_tools(self.root, "tools.json")
        src = self.write("data.jsonl", [convo(1, calls=1)])
        cfg = tok.settings(self.root, tools_json="tools.json")
        (n, _g, _m, ids_full, _mk, _e), = list(tok.iter_encoded(src, enc, all_tools, cfg))
        (n, _g, _m, ids_none, _mk, _e), = list(tok.iter_encoded(src, enc, None, cfg))
        self.assertGreater(len(ids_full), len(ids_none))
        row = convo(1, calls=1)
        row["tools"] = TOOLS[:1]
        src2 = self.write("own.jsonl", [row])
        (n, _g, _m, ids_own, _mk, _e), = list(tok.iter_encoded(src2, enc, all_tools, cfg))
        self.assertLess(len(ids_none), len(ids_own))
        self.assertLess(len(ids_own), len(ids_full))
        bad = convo(1, calls=1)
        bad["messages"][1]["tool_calls"][0]["function"]["name"] = "Nope"
        src3 = self.write("bad.jsonl", [bad])
        sub = tok.settings(self.root, tools_json="tools.json", tools_mode="subset")
        (n, _g, _m, ids, _mk, err), = list(tok.iter_encoded(src3, enc, all_tools, sub))
        self.assertIsNone(ids)
        self.assertIn("not in schema", err)

    # ---------------------------------------------------------------- count

    def test_count_reports_over_length_and_generators(self):
        rows = [convo(1, model="ds") for _ in range(4)] + [convo(1, words=300, model="gpt")]
        src = self.write("data.jsonl", rows)
        text = tok.count(self.root, src, max_len=150)
        self.assertIn("Over max_len (150): 1", text)
        self.assertIn("| ds | 4 |", text)
        run = Path(text.split("Full report: ")[1].split("\n")[0]).parent
        report = core.read_json(run / "report.json")
        self.assertEqual(report["by_generator"]["gpt"]["over_max_len"], 1)
        self.assertEqual(report["over_max_len_lines"], [5])
        counts = list(core.rows(run / "counts.jsonl"))
        self.assertEqual(len(counts), 5)
        self.assertTrue(all(c["supervised"] < c["tokens"] for c in counts))

    def test_settings_from_config_and_single_tokenizer_default(self):
        cfg = core.read_json(self.root / "config.json")
        cfg["tokenization"] = {"max_len": 1234, "tools_mode": "subset"}
        core.dump(self.root / "config.json", cfg)
        s = tok.settings(self.root)
        self.assertEqual((s["tokenizer"], s["max_len"], s["tools_mode"]), ("tiny", 1234, "subset"))
        self.assertEqual(tok.settings(self.root, max_len=99)["max_len"], 99)

    # ---------------------------------------------------------------- mix

    def finish_item(self, name, rows):
        src = self.write(name, rows)
        return finished.register(self.root, src, name)

    def spec(self, **kw):
        path = self.root / "spec.json"
        core.dump(path, kw)
        return path

    def test_mix_hits_token_shares_and_inlines_tools(self):
        self.finish_item("persona.jsonl", [convo(1, words=8, model="p") for _ in range(200)])
        self.finish_item("tool.jsonl", [convo(1, words=8, model="t", calls=2) for _ in range(200)])
        result = mixmod.mix(self.root, self.spec(output="m1", budget=3000, components=[
            {"item": "persona.jsonl", "share": 0.75},
            {"item": "tool.jsonl", "share": 0.25, "tools_json": "tools.json"}]))
        self.assertIn("Mixed", result)
        man = core.read_json(self.root / "exports" / "m1.manifest.json")
        a, b = man["items"]
        self.assertAlmostEqual(a["achieved"], 2250, delta=50)  # within half a record
        self.assertAlmostEqual(b["achieved"], 750, delta=50)
        self.assertEqual(man["output_sha256"], core.file_hash(self.root / "exports" / "m1.jsonl"))
        out = list(core.rows(self.root / "exports" / "m1.jsonl"))
        self.assertEqual(len(out), man["records"])
        self.assertFalse(any(k.startswith("_") for r in out for k in r))
        self.assertTrue(all("tools" in r for r in out[a["records"]:]))
        self.assertFalse(any("tools" in r for r in out[:a["records"]]))
        lineage = list(core.rows(self.root / "metadata" / "assemblies" / "m1.jsonl.lineage.jsonl"))
        self.assertEqual({l["generation_model"] for l in lineage}, {"p", "t"})
        # the mix's exact counts agree with tokenizing the export
        tok.tokenize(self.root, self.root / "exports" / "m1.jsonl", "m1", holdout=0)
        meta = core.read_json(self.root / "exports" / "m1.tok" / "meta.json")
        self.assertEqual(meta["train"]["supervised"], man["supervised"])
        self.assertEqual(meta["train"]["tokens"], man["tokens"])
        # counts are cached per item + tokenizer + tools setting
        mixmod.mix(self.root, self.spec(output="m2", budget=3000, components=[
            {"item": "persona.jsonl", "share": 0.75}, {"item": "tool.jsonl", "share": 0.25, "tools_json": "tools.json"}]))
        man2 = core.read_json(self.root / "exports" / "m2.manifest.json")
        self.assertTrue(all(i["counts_cached"] for i in man2["items"]))
        self.assertEqual(man2["output_sha256"], man["output_sha256"])  # deterministic

    def test_mix_refuses_short_component_unless_repeats_allowed(self):
        self.finish_item("small.jsonl", [convo(1) for _ in range(5)])
        self.finish_item("big.jsonl", [convo(1) for _ in range(100)])
        comps = [{"item": "small.jsonl", "share": 0.5}, {"item": "big.jsonl", "share": 0.5}]
        with self.assertRaisesRegex(ValueError, "small.jsonl: only"):
            mixmod.mix(self.root, self.spec(output="m", budget=1000, components=comps))
        self.assertFalse((self.root / "exports" / "m.jsonl").exists())
        comps[0]["max_repeats"] = 10
        mixmod.mix(self.root, self.spec(output="m", budget=1000, components=comps))
        man = core.read_json(self.root / "exports" / "m.manifest.json")
        small = man["items"][0]
        self.assertGreater(small["passes"], 1)
        self.assertEqual(small["unique_records"], 5)

    def test_mix_excludes_over_length_and_warns(self):
        self.finish_item("mixed.jsonl", [convo(1) for _ in range(20)] + [convo(1, words=400) for _ in range(5)])
        result = mixmod.mix(self.root, self.spec(output="m", max_len=200, components=[{"item": "mixed.jsonl", "all": True}]))
        self.assertIn("WARNING: mixed.jsonl: 5 records (20.0%) are over max_len", result)
        self.assertEqual(core.read_json(self.root / "exports" / "m.manifest.json")["records"], 20)

    def test_mix_spec_validation(self):
        self.finish_item("a.jsonl", [convo(1)])
        for bad, msg in ((dict(components=[]), "non-empty"),
                         (dict(budget=10, components=[{"item": "a.jsonl", "share": 0.5}]), "add up"),
                         (dict(components=[{"item": "a.jsonl", "share": 1}]), "budget"),
                         (dict(budget=10, components=[{"item": "a.jsonl", "share": 1, "all": True}]), "exactly one"),
                         (dict(budget=10, components=[{"item": "../x.jsonl", "share": 1}]), "finished pool")):
            with self.assertRaisesRegex(ValueError, msg):
                mixmod.mix(self.root, self.spec(output="m", **bad))


@unittest.skipUnless(HAVE_DEPS and os.environ.get("WF_PARITY_SCRIPT") and os.environ.get("WF_LING_DIR")
                     and os.environ.get("WF_PARITY_DATA"),
                     "opt-in: WF_PARITY_SCRIPT=tokenize_sft.py WF_LING_DIR=<tokenizer.json+chat_template.jinja> WF_PARITY_DATA=x.jsonl")
class ParityWithTokenizeSft(unittest.TestCase):
    def test_byte_identical_output(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            root = d / "p"
            core.init(root, "parity")
            ling = Path(os.environ["WF_LING_DIR"])
            tok.import_tokenizer(root, ling, name="ling")
            data = Path(os.environ["WF_PARITY_DATA"])
            subprocess.run([sys.executable, os.environ["WF_PARITY_SCRIPT"], "--in", str(data), "--out", str(d / "ref"),
                            "--tokenizer-json", str(ling / "tokenizer.json"), "--template", str(ling / "chat_template.jinja"),
                            "--holdout", "50"], check=True, capture_output=True)
            tok.tokenize(root, data, "ours", holdout=50)
            for part in ("train", "val"):
                for suffix in ("ids.u32", "mask.u8", "offs.i64"):
                    a = (root / "exports" / "ours.tok" / f"{part}.{suffix}").read_bytes()
                    b = (d / "ref" / f"{part}.{suffix}").read_bytes()
                    self.assertEqual(a, b, f"{part}.{suffix}")
