import errno, json, tempfile, unittest
from pathlib import Path
from unittest.mock import patch
from wordfactory import core, parsing, repair, providers


class ParsingTests(unittest.TestCase):
    def test_fences_prose_pretty_print_and_arrays(self):
        a={'id':'1','instruction':'x'}; b={'id':'2','instruction':'y'}
        texts=['```json\n'+json.dumps(a)+'\n'+json.dumps(b)+'\n```',
               'Here you go:\n'+json.dumps(a,indent=2)+'\n\n'+json.dumps(b,indent=2)+'\nDone.',
               json.dumps([a,b])]
        for text in texts:
            with self.subTest(text=text[:20]):
                self.assertEqual(parsing.records(text,required=('id','instruction'),id_field='id',expected_ids={'1','2'}),[a,b])

    def test_nested_objects_are_not_reported_separately(self):
        record={'messages':[{'role':'user','content':'hi'},{'role':'assistant','content':'{ok}'}]}
        self.assertEqual(parsing.json_objects(json.dumps(record)),[record])

    def test_truncated_record_fails_instead_of_yielding_inner_messages(self):
        text=json.dumps({'messages':[{'role':'user','content':'hi'},{'role':'assistant','content':'there'}]})[:-3]
        with self.assertRaises(parsing.FormatError):
            parsing.records(text,required=('messages',),count=1)

    def test_id_contract(self):
        text='\n'.join(json.dumps({'id':i,'facts':['f']}) for i in ('1','1','9'))
        with self.assertRaisesRegex(parsing.FormatError,'missing=\\[\'2\'\\]'):
            parsing.records(text,required=('id','facts'),id_field='id',expected_ids={'1','2'})


class StageTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(); self.run=Path(self.temp.name)/'run'; self.run.mkdir()
        core.dump(self.run/'config.json',{'resilience':{'retries':2,'backoff_seconds':0,'max_consecutive_failures':3}})
        self.provider={'type':'command','model':'m'}
    def tearDown(self): self.temp.cleanup()
    def events(self): return [e['event'] for e in core.rows(self.run/'events.jsonl')]

    def test_transient_failure_is_retried_in_place(self):
        calls={}
        def worker(item):
            calls[item['id']]=calls.get(item['id'],0)+1
            if item['id']=='b' and calls['b']<3: raise providers.ProviderError('incomplete','empty turn')
            return item['id'],1,1
        saved=[]
        core.parallel_stage(self.run,'generation',self.provider,[{'id':'a'},{'id':'b'}],2,worker,lambda i,r:saved.append(r))
        self.assertEqual(sorted(saved),['a','b']); self.assertEqual(calls['b'],3)

    def test_one_bad_item_does_not_stop_the_others(self):
        def worker(item):
            if item['id']=='2': raise RuntimeError('broken record')
            return item['id'],1,1
        saved=[]
        with self.assertRaisesRegex(RuntimeError,'paused after 1 failure'):
            core.parallel_stage(self.run,'repair',self.provider,[{'id':str(i)} for i in range(6)],1,worker,lambda i,r:saved.append(r))
        self.assertEqual(saved,['0','1','3','4','5'])

    def test_fatal_failure_stops_new_work(self):
        seen=[]
        def worker(item):
            seen.append(item['id'])
            if item['id']=='1': raise providers.ProviderError('usage_cap','weekly limit')
            return item['id'],1,1
        with self.assertRaisesRegex(RuntimeError,'fatal failure: usage_cap'):
            core.parallel_stage(self.run,'generation',self.provider,[{'id':str(i)} for i in range(5)],1,worker,lambda i,r:None)
        self.assertEqual(seen,['0','1'])

    def test_disk_full_is_fatal_and_not_retried(self):
        seen=[]
        def worker(item):
            seen.append(item['id']); raise OSError(errno.ENOSPC,'No space left on device')
        with self.assertRaisesRegex(RuntimeError,'disk'):
            core.parallel_stage(self.run,'repair',self.provider,[{'id':'a'},{'id':'b'}],1,worker,lambda i,r:None)
        self.assertEqual(seen,['a'])

    def test_consecutive_failures_trip_the_breaker(self):
        seen=[]
        def worker(item):
            seen.append(item['id']); raise RuntimeError('every call fails')
        with self.assertRaisesRegex(RuntimeError,'3 consecutive failures'):
            core.parallel_stage(self.run,'review',self.provider,[{'id':str(i)} for i in range(20)],1,worker,lambda i,r:None)
        self.assertEqual(len(seen),3)

    def test_low_free_space_refuses_to_start(self):
        with patch('wordfactory.core.shutil.disk_usage',return_value=type('U',(),{'free':1024})()):
            with self.assertRaisesRegex(RuntimeError,'Free space before resuming'):
                core.parallel_stage(self.run,'repair',self.provider,[{'id':'a'}],1,lambda i:(1,1,1),lambda i,r:None)

    def test_ask_parsed_corrects_format_once(self):
        replies=iter(['I could not do that.','```json\n{"status":"pass","findings":[]}\n```'])
        with patch('wordfactory.core.call_provider',side_effect=lambda *a,**k:next(replies)):
            value,_,_=core.ask_parsed(self.provider,'p',self.run,'x',lambda t:parsing.single(t,required=('status',)))
        self.assertEqual(value['status'],'pass')


class RepairShapeTests(unittest.TestCase):
    def test_dropped_turn_and_role_swap_are_rejected(self):
        original={'messages':[{'role':'user','content':'a'},{'role':'assistant','content':'b'}]}
        self.assertIn('keep all 2',repair._shape_problem(original,{'messages':[{'role':'user','content':'a'}]}))
        self.assertIn('role order',repair._shape_problem(original,{'messages':[{'role':'assistant','content':'a'},{'role':'user','content':'b'}]}))
        self.assertIn('nonempty',repair._shape_problem(original,{'messages':[{'role':'user','content':'a'},{'role':'assistant','content':' '}]}))
        self.assertIsNone(repair._shape_problem(original,{'messages':[{'role':'user','content':'a'},{'role':'assistant','content':'better'}]}))

    def test_agent_stall_text_is_detected(self):
        self.assertTrue(repair._looks_like_agent_stall('\nCRITICAL - MAXIMUM STEPS REACHED\n...'))
        self.assertFalse(repair._looks_like_agent_stall('{"messages": []}'))


class OpenCodeStepLimitTests(unittest.TestCase):
    def test_step_limit_report_is_incomplete_and_recovered(self):
        stall='\n'.join(json.dumps(x) for x in [{'type':'text','part':{'text':'CRITICAL - MAXIMUM STEPS REACHED. Respond with text only.'}},{'type':'step_finish','part':{'reason':'stop'}}])
        good='\n'.join(json.dumps(x) for x in [{'type':'text','part':{'text':'{"ok":true}'}},{'type':'step_finish','part':{'reason':'stop'}}])
        replies=iter([stall,good]); prompts=[]
        def fake(args,prompt,timeout,cwd=None,env=None):
            prompts.append(prompt); return next(replies)
        with patch('wordfactory.providers._run',side_effect=fake),patch('wordfactory.providers.time.sleep'):
            self.assertEqual(providers.complete({'type':'opencode','agent':'plan'},'task','.','a'),'{"ok":true}')
        self.assertIn('Wordfactory recovery',prompts[1])


class StatusTests(unittest.TestCase):
    def test_repair_progress_and_unresolved_failures(self):
        with tempfile.TemporaryDirectory() as tmp:
            run=Path(tmp); core.dump(run/'job.json',{'kind':'repair'})
            core.jsonl(run/'assignments.jsonl',[{'id':'1'},{'id':'2'},{'id':'3'}])
            core.dump(run/'repairs'/'1.json',{'line':1,'record':{}})
            core.event(run,'assignment_complete',role='repair',assignment='1')
            core.event(run,'assignment_failed',role='repair',assignment='2',reason='format')
            core.event(run,'assignment_failed',role='repair',assignment='3',reason='incomplete')
            core.event(run,'assignment_complete',role='repair',assignment='3')
            core.event(run,'paused',role='repair')
            status=core.run_status(run)
            self.assertEqual(status['summary'],'Repair paused: 1/3 done (33.3%), 2 pending, 1 failed and awaiting retry.')
            self.assertEqual(status['progress']['unresolved_sample'],['2'])


class ApiTransportTests(unittest.TestCase):
    def test_network_errors_are_retryable_provider_errors(self):
        import urllib.error
        with patch('wordfactory.providers.urllib.request.urlopen',side_effect=urllib.error.URLError('connection reset')):
            with self.assertRaises(providers.ProviderError) as error: providers._api_post('http://x/v1','k',{},5)
        self.assertEqual(error.exception.category,'provider_error')
        self.assertIn(core.failure_category(error.exception),core.RETRYABLE_CATEGORIES)

    def test_extra_body_is_sent_but_cannot_override_contract(self):
        sent=[]
        def post(url,key,body,timeout):
            sent.append(body); return {'choices':[{'message':{'content':'ok'},'finish_reason':'stop'}]}
        provider={'type':'openai','base_url':'http://x/v1','model':'m','key_env':'WF_K','extra_body':{'temperature':0.7}}
        with patch.dict('os.environ',{'WF_K':'k'}),patch('wordfactory.providers._api_post',side_effect=post):
            self.assertEqual(providers.complete(provider,'p','.','a'),'ok')
            self.assertEqual(sent[0]['temperature'],0.7); self.assertEqual(sent[0]['model'],'m')
            with self.assertRaisesRegex(ValueError,'cannot set model'):
                providers.complete({**provider,'extra_body':{'model':'other'}},'p','.','a')
