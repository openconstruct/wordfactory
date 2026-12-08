import tempfile, threading, unittest
from pathlib import Path
from wordfactory import core


class StopTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(); self.run=Path(self.temp.name)/'run'; self.run.mkdir()
        core.dump(self.run/'config.json',{'resilience':{'retries':0,'backoff_seconds':0,'max_consecutive_failures':3}})
        core.STOP_REQUESTED.clear()
    def tearDown(self): core.STOP_REQUESTED.clear(); self.temp.cleanup()

    def test_stop_lets_in_flight_finish_and_submits_nothing_new(self):
        started=[]; gate=threading.Event()
        def worker(item):
            started.append(item['id'])
            if item['id']=='0': core.STOP_REQUESTED.set(); gate.wait(2)
            return item['id'],1,1
        saved=[]
        provider={'type':'openai','model':'mercury-3','base_url':'https://api.inceptionlabs.ai/v1'}
        timer=threading.Timer(0.8,gate.set); timer.start()
        with self.assertRaisesRegex(RuntimeError,'stopped by user.*Provider used: openai · mercury-3 @ api.inceptionlabs.ai'):
            core.parallel_stage(self.run,'repair',provider,[{'id':str(i)} for i in range(20)],1,worker,lambda i,r:saved.append(r))
        timer.cancel()
        self.assertEqual(saved,['0'])          # in-flight item was committed
        self.assertEqual(started,['0'])        # nothing new was submitted after the stop
        events=[e['event'] for e in core.rows(self.run/'events.jsonl')]
        self.assertIn('stop_requested',events); self.assertEqual(events[-1],'paused')


class ProviderDisplayTests(unittest.TestCase):
    def test_label(self):
        self.assertEqual(core.provider_label({'type':'opencode','model':'opencode-go/deepseek-v4.1-flash'}),'opencode · opencode-go/deepseek-v4.1-flash')
        self.assertEqual(core.provider_label({}),'not set')

    def test_run_providers_reads_run_snapshot_with_fallback(self):
        with tempfile.TemporaryDirectory() as d:
            run=Path(d)
            core.dump(run/'config.json',{'provider':{'type':'manual'},'roles':{'generation':{'type':'openai','model':'mercury-3'}}})
            got=core.run_providers(run)
            self.assertEqual(got['generation']['model'],'mercury-3'); self.assertEqual(got['validation'],{'type':'manual'})

    def test_switch_provider_accepts_validation_role(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); (root/'runs'/'r').mkdir(parents=True); run=root/'runs'/'r'
            (run/'assignments.jsonl').write_text('')
            core.dump(run/'config.json',{'provider':{'type':'manual'},'roles':{}})
            core.dump(root/'config.json',{'providers':{'oc':{'type':'opencode','model':'x'}}})
            core.switch_provider(root,run,'validation','oc')
            self.assertEqual(core.run_providers(run)['validation']['type'],'opencode')


if __name__=='__main__': unittest.main()
