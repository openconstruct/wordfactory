import json, tempfile, unittest
from pathlib import Path
from unittest.mock import patch
from wordfactory import core, coordinator_chat as chat

class CoordinatorChatTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(); self.root=Path(self.tmp.name)/'project'; core.init(self.root,'test')
        config=core.read_json(self.root/'config.json'); config['roles']['coordinator']['provider']={'type':'command','model':'fake','command':['unused']}; core.dump(self.root/'config.json',config)
    def tearDown(self): self.tmp.cleanup()
    def test_conversation_and_approved_changes(self):
        response={'reply':'I added a review rule.','changes':[{'path':'validators/tone.py','content':"def validate(record, config):\n    return []\n"}]}
        with patch('wordfactory.core.call_provider',return_value=json.dumps(response)) as call: run=chat.ask(self.root,'Add a tone validator')
        self.assertIn('Add a tone validator',call.call_args.args[1]); self.assertFalse((self.root/'validators'/'tone.py').exists())
        self.assertIn('tone.py',(run/'proposal.md').read_text()); self.assertEqual(chat.apply(self.root,run/'proposal.json'),1)
        self.assertTrue((self.root/'validators'/'tone.py').exists()); self.assertEqual(len(list(core.rows(self.root/'conversations/coordinator/messages.jsonl'))),2)
        with self.assertRaisesRegex(ValueError,'already applied'): chat.apply(self.root,run/'proposal.json')
    def test_stale_and_unsafe_proposals(self):
        response={'reply':'Ban it','changes':[{'path':'banned.txt','content':'certainly\n'}]}
        with patch('wordfactory.core.call_provider',return_value=json.dumps(response)): run=chat.ask(self.root,'Ban certainly')
        (self.root/'banned.txt').write_text('changed\n')
        with self.assertRaisesRegex(ValueError,'changed since'): chat.apply(self.root,run/'proposal.json')
        response['changes']=[{'path':'../outside','content':'oops'}]
        with patch('wordfactory.core.call_provider',return_value=json.dumps(response)):
            with self.assertRaises(ValueError): chat.ask(self.root,'Change a file')
    def test_invalid_validator_and_plaintext_secret(self):
        response={'reply':'Bad','changes':[{'path':'validators/oops.py','content':'def broken(:'}]}
        with patch('wordfactory.core.call_provider',return_value=json.dumps(response)):
            with self.assertRaises(SyntaxError): chat.ask(self.root,'Add validator')
        config=core.read_json(self.root/'config.json'); config['api_key']='secret'; core.dump(self.root/'config.json',config)
        with patch('wordfactory.core.call_provider') as call:
            with self.assertRaisesRegex(ValueError,'plaintext secret'): chat.ask(self.root,'hello')
            call.assert_not_called()
    def test_chat_compacts_previous_context(self):
        config=core.read_json(self.root/'config.json'); config['roles']['coordinator']['provider']['chat_context_chars']=1; core.dump(self.root/'config.json',config)
        conv=self.root/'conversations/coordinator'; conv.mkdir(parents=True); core.jsonl(conv/'messages.jsonl',[{'role':'user' if i%2==0 else 'assistant','content':str(i)} for i in range(6)])
        def fake(provider,prompt,run,assignment):
            if assignment=='chat-compaction': return 'Earlier decisions'
            self.assertIn('Earlier decisions',prompt); return json.dumps({'reply':'Okay','changes':[]})
        with patch('wordfactory.core.call_provider',fake): run=chat.ask(self.root,'hello')
        self.assertTrue(list((run/'compactions').glob('*.original.json')))

    def test_plain_text_provider_reply_is_saved(self):
        with patch('wordfactory.core.call_provider',return_value='Here is my answer.'):
            run=chat.ask(self.root,'hello')
        self.assertEqual(core.read_json(run/'proposal.json')['reply'],'Here is my answer.')
        self.assertEqual(core.read_json(run/'proposal.json')['changes'],[])

    def test_generated_and_validation_context_excludes_raw_sources(self):
        generated=self.root.parent/'generated'; reports=self.root.parent/'reports'
        generated.mkdir(); reports.mkdir()
        core.jsonl(generated/'a-first.jsonl',[{'prompt':'unrelated example','chosen':'other answer','rejected':'old answer'}])
        core.jsonl(generated/'z-match.jsonl',[{'prompt':'matching topic','chosen':'generated answer','rejected':'old answer'}])
        core.jsonl(self.root/'sources'/'full-source.jsonl',[{'prompt':'matching topic','chosen':'raw source','rejected':'old source'}])
        (reports/'review.md').write_text('Validation report: matching topic passed review.',encoding='utf-8')
        project=core.read_json(self.root/'project.json')
        project['coordinator_chat_context']={'mode':'generated_validation','generated_data_dirs':['../generated'],'validation_report_dirs':['../reports'],'max_chars':10000,'max_examples':1,'max_findings':5}
        core.dump(self.root/'project.json',project)
        context=chat.dataset_context(self.root,'matching topic')
        self.assertEqual(len(context['generated_inventory']),2)
        self.assertTrue(context['generated_inventory'][0]['file'].startswith('../generated/'))
        self.assertEqual(context['retrieved_generated_examples'][0]['record']['chosen'],'generated answer')
        self.assertEqual(context['validation_reports'][0]['file'],'review.md')
        self.assertNotIn('"chosen": "raw source"',json.dumps(context))

    def test_failed_chat_is_retained_for_resume(self):
        with patch('wordfactory.core.call_provider',side_effect=RuntimeError('provider cap')):
            with self.assertRaisesRegex(RuntimeError,'provider cap'):
                chat.ask(self.root,'continue after the cap')
        history=list(core.rows(self.root/'conversations/coordinator/messages.jsonl'))
        self.assertEqual(history[0]['content'],'continue after the cap')
        self.assertIn('provider cap',history[1]['content'])
