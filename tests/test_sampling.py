import tempfile, unittest
from pathlib import Path
from wordfactory import core, contractions, sampling

class SamplingTests(unittest.TestCase):
    def setUp(self): self.temp=tempfile.TemporaryDirectory(); self.root=Path(self.temp.name)/'p'; core.init(self.root,'test')
    def tearDown(self): self.temp.cleanup()
    def test_random_sample_with_automatic_latest_diff(self):
        source=self.root/'data.jsonl'; core.jsonl(source,[{'chosen':'I am ready'},{'chosen':'do not stop'}]); transformed=contractions.propose(self.root,source)
        report=sampling.sample(self.root,transformed/'proposed.jsonl',2); text=report.read_text()
        self.assertIn('Comparing records by line position',text); self.assertIn("I'm ready",text); self.assertIn('I am ready',text)
        self.assertEqual(set(core.read_json(report.parent/'sample.json')['selected_lines']),{1,2})
        core.jsonl(source,[{'changed':'yes'}])
        with self.assertRaisesRegex(ValueError,'changed or is missing'): sampling.sample(self.root,transformed/'proposed.jsonl')
    def test_explicit_comparison_requires_equal_lengths(self):
        a=self.root/'a.jsonl'; b=self.root/'b.jsonl'; core.jsonl(a,[{'x':1}]); core.jsonl(b,[{'x':1},{'x':2}])
        with self.assertRaisesRegex(ValueError,'different record counts'): sampling.sample(self.root,a,1,b)
