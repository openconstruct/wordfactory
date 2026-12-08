import tempfile, unittest
from pathlib import Path
from wordfactory import contractions, core

class ContractionTests(unittest.TestCase):
    def test_protected_and_ambiguous(self):
        text='I have two pennies. I am ready. "I am here" and `do not` and ```do not``` do not move.'
        self.assertEqual(contractions.contract(text),'I have two pennies. I\'m ready. "I am here" and `do not` and ```do not``` don\'t move.')
    def test_proposal_never_mutates_source(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)/'project'; core.init(root,'test'); source=root/'input.jsonl'; core.jsonl(source,[{'chosen':'I am ready'}]); before=source.read_bytes()
            run=contractions.propose(root,source)
            self.assertEqual(source.read_bytes(),before); self.assertEqual(list(core.rows(run/'proposed.jsonl'))[0]['chosen'],"I'm ready")
            self.assertEqual(len(list(core.rows(run/'changes.jsonl'))),1)
    def test_provenance_survives_proposal(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)/'p'; core.init(root,'p'); origin=root/'origin'; origin.mkdir(); core.dump(origin/'job.json',{'source_provenance':{'dataset':'org/source'}}); data=origin/'candidates.jsonl'; core.jsonl(data,[{'chosen':'I am ready'}]); run=contractions.propose(root,data)
            self.assertEqual(core.read_json(run/'job.json')['source_provenance']['dataset'],'org/source')
