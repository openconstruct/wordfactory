"""Exercise a complete fake-provider project without network calls."""
import json, tempfile, unittest
from pathlib import Path
from unittest.mock import patch
from wordfactory import card, core

class WorkflowTest(unittest.TestCase):
    def test_pipeline(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)/'project'; core.init(root,'Workflow')
            config=core.read_json(root/'config.json')
            for role in config['roles'].values(): role['provider']={'type':'command','model':'fake','command':['unused']}
            config['roles']['coordinator']['provider']['batch_size']=1
            core.dump(root/'config.json',config)
            source=root/'source.jsonl'; core.jsonl(source,[{'topic':'one'},{'topic':'two'}]); imported=core.import_source(root,source); run=core.prepare(root,imported)
            self.assertEqual(core.read_json(root/'project.json')['writer_context'],'facts_only')
            generation_prompts=[]
            def fake(provider,prompt,folder,assignment):
                if assignment.startswith('extract-'):
                    batch=json.loads(prompt.split('Assignments: ',1)[1])
                    return '\n'.join(json.dumps({'id':item['id'],'facts':[f"Topic is {item['source']['topic']}."]}) for item in batch)
                if assignment.startswith('coordinator-'):
                    batch=json.loads(prompt.split('Assignments: ',1)[1])
                    self.assertTrue(all('source' not in item for item in batch))
                    return '\n'.join(json.dumps({'id':a['id'],'instruction':'Be concise'}) for a in batch)
                if assignment.isdecimal(): return json.dumps({'status':'pass','findings':[]})
                self.assertNotIn('RAW_SOURCE',prompt); generation_prompts.append(prompt)
                return json.dumps({'prompt':'Question '+assignment,'chosen':'Helpful answer','rejected':'Less helpful answer'})
            with patch('wordfactory.core.call_provider',fake):
                core.extract(root,run); core.coordinate(root,run); core.execute(root,run); core.review(root,run)
            candidates=run/'candidates.jsonl'; validation=core.validate(root,candidates); output=core.export(root,candidates,validation)
            self.assertEqual(len(list(core.rows(output))),2)
            self.assertTrue(card.generate(root,output).exists())
            self.assertEqual(len(list(core.rows(run/'agent_reviews.jsonl'))),2)
            self.assertEqual(core.run_status(run)['completed_sequences_by_role']['generation'],2)
            self.assertGreater(core.run_status(run)['estimated_tokens']['estimated_input_tokens'],0)
            self.assertEqual(len(generation_prompts),2)
            self.assertTrue(list((run/'attempts').glob('*/sequences/*/events.jsonl')))
