import json, tempfile, unittest
from pathlib import Path
from unittest.mock import patch
from wordfactory import core, repair, sampling

class RepairResponseParsingTests(unittest.TestCase):
    def test_accepts_fenced_or_briefly_wrapped_json_but_keeps_field_contract(self):
        fields={'prompt':'q','chosen':'a','rejected':'b'}
        for text in ('```json\n'+json.dumps(fields)+'\n```',
                     'Here is the repaired example:\n'+json.dumps(fields)+'\nDone.'):
            self.assertEqual(repair.parse_repair_response(text,fields),(fields,None))
        value,error=repair.parse_repair_response(json.dumps({'prompt':'q'}),fields)
        self.assertIsNone(value); self.assertIn('field names',error)

class RepairTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(); self.root=Path(self.temp.name)/'project'; core.init(self.root,'test')
        config=core.read_json(self.root/'config.json'); config['agents']={'max_agents':1}; config['resilience']={'backoff_seconds':0}; config['roles']['generation']['provider']={'type':'command','model':'writer-b','command':['unused']}; config['roles']['validation']['provider']={'type':'command','model':'reviewer','command':['unused']}; core.dump(self.root/'config.json',config)
        (self.root/'banned.txt').write_text('certainly\n'); self.source=self.root/'source.jsonl'
        core.jsonl(self.source,[{'prompt':'one','chosen':'Certainly yes','rejected':'no','_model':'writer-a'},{'prompt':'two','chosen':'Certainly okay','rejected':'no','_model':'writer-a'}])
    def tearDown(self): self.temp.cleanup()
    def test_repair_resume_diff_and_provenance(self):
        validation=core.validate(self.root,self.source); run=repair.prepare(self.root,self.source,validation); before=self.source.read_bytes(); calls=[]
        def fake(provider,prompt,run,assignment):
            calls.append(assignment)
            if len(calls)==2: raise RuntimeError('simulated cap')
            value=json.loads(prompt.split('\n')[-1])['example']; value['chosen']=value['chosen'].replace('Certainly ',''); return json.dumps(value)
        with patch('wordfactory.core.call_provider',fake):
            with self.assertRaises(RuntimeError): repair.execute(self.root,run)
            self.assertEqual(len(list((run/'repairs').glob('*.json'))),1)
            repair.execute(self.root,run)
        self.assertEqual(self.source.read_bytes(),before); output=run/'proposed.jsonl'; rows=list(core.rows(output))
        self.assertEqual([r['_model'] for r in rows],['writer-a','writer-a']); self.assertEqual([r['_repair_model'] for r in rows],['writer-b','writer-b'])
        self.assertIn('Certainly',sampling.sample(self.root,output,2).read_text())
        result=core.validate(self.root,output); self.assertEqual([x['status'] for x in core.rows(result/'findings.jsonl')],['review','review'])
        exported=core.export(self.root,output,result); self.assertEqual(core.read_json(exported.with_suffix('.manifest.json'))['repair_models_by_line']['1'],'writer-b')
        with patch('wordfactory.core.call_provider',return_value=json.dumps({'status':'pass','findings':[]})): core.review(self.root,run)
        reviewed=core.validate(self.root,output); self.assertEqual([x['status'] for x in core.rows(reviewed/'findings.jsonl')],['pass','pass'])
    def test_repair_accepts_content_that_mentions_a_stall_marker(self):
        source=self.root/'stall.jsonl'
        core.jsonl(source,[{'prompt':'loops','chosen':'Certainly guess a maximum number of steps','rejected':'no','_model':'writer-a'}])
        validation=core.validate(self.root,source); run=repair.prepare(self.root,source,validation)
        def fake(provider,prompt,run,assignment):
            value=json.loads(prompt.split('\n')[-1])['example']; value['chosen']=value['chosen'].replace('Certainly ',''); return json.dumps(value)
        with patch('wordfactory.core.call_provider',fake): repair.execute(self.root,run)
        saved=list((run/'repairs').glob('*.json')); self.assertEqual(len(saved),1)
        self.assertIn('maximum number of steps',json.dumps(core.read_json(saved[0])))
    def test_rejects_stale_validation_and_changed_source(self):
        validation=core.validate(self.root,self.source); core.jsonl(self.source,[{'chosen':'changed'}])
        with self.assertRaisesRegex(ValueError,'stale'): repair.prepare(self.root,self.source,validation)
    def test_repair_rejects_changed_fields(self):
        validation=core.validate(self.root,self.source); run=repair.prepare(self.root,self.source,validation)
        with patch('wordfactory.core.call_provider',return_value=json.dumps({'prompt':'oops'})):
            with self.assertRaises(RuntimeError): repair.execute(self.root,run)
        self.assertFalse((run/'proposed.jsonl').exists())
