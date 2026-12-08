import json, tempfile, unittest
from pathlib import Path
from wordfactory import core, compaction

class FactoryTest(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(); self.root=Path(self.temp.name)/'project'; core.init(self.root,'Test')
        cfg=core.read_json(self.root/'project.json'); cfg['writer_context']='source'; core.dump(self.root/'project.json',cfg)
    def tearDown(self): self.temp.cleanup()
    def test_stages_and_stale_validation(self):
        src=self.root/'input.jsonl'; core.jsonl(src,[{'situation':'A'}]); imported=core.import_source(self.root,src); run=core.prepare(self.root,imported)
        aid=list(core.rows(run/'assignments.jsonl'))[0]['id']; data=run/'candidates.jsonl'
        core.jsonl(data,[{'prompt':'Hi','chosen':'Hello','rejected':'Goodbye','_assignment_id':aid,'_model':'test'}])
        vr=core.validate(self.root,data); self.assertEqual(list(core.rows(vr/'findings.jsonl'))[0]['status'],'pass')
        output=core.export(self.root,data,vr); self.assertNotIn('_model',list(core.rows(output))[0]); self.assertEqual(core.read_json(output.with_suffix('.manifest.json'))['models_by_line']['1'],'test')
        core.jsonl(data,[{'prompt':'changed'}])
        with self.assertRaisesRegex(ValueError,'stale'): core.export(self.root,data,vr)
    def test_bans_and_plugins(self):
        (self.root/'banned.txt').write_text('certainly\n'); (self.root/'validators'/'custom.py').write_text("def validate(record, config):\n return [{'severity':'review','message':'inspect'}]\n")
        src=self.root/'data.jsonl'; core.jsonl(src,[{'prompt':'p','chosen':'Certainly!','rejected':'no'}]); result=core.validate(self.root,src); row=list(core.rows(result/'findings.jsonl'))[0]
        self.assertEqual(row['status'],'fail'); self.assertEqual(len(row['findings']),2)
    def test_command_resume_after_failure(self):
        import sys
        adapter=self.root/'adapter.py'
        adapter.write_text("import json, pathlib, sys\na=json.loads(sys.stdin.read().split('Assignment: ',1)[1]); marker=pathlib.Path(sys.argv[1]);\nif a['source']['q']==2 and not marker.exists(): marker.touch(); sys.exit(2)\nprint(json.dumps({'prompt':str(a['source']['q']),'chosen':'yes','rejected':'no'}))\n")
        settings=core.read_json(self.root/'config.json'); settings['roles']['generation']['provider']={'type':'command','model':'test','command':[sys.executable,str(adapter),str(self.root/'marker')]}
        settings['resilience']={'retries':0}; core.dump(self.root/'config.json',settings)
        src=self.root/'data.jsonl'; core.jsonl(src,[{'q':1},{'q':2}]); run=core.prepare(self.root,src)
        with self.assertRaises(RuntimeError): core.execute(self.root,run)
        self.assertEqual(len(list(core.rows(run/'candidates.jsonl'))),1)
        core.execute(self.root,run); self.assertEqual(len(list(core.rows(run/'candidates.jsonl'))),2)
        self.assertEqual(len(list((run/'attempts').iterdir())),2)
    def test_changed_rules_invalidate_validation(self):
        source=self.root/'data.jsonl'; core.jsonl(source,[{'prompt':'p','chosen':'a','rejected':'b'}]); v=core.validate(self.root,source)
        (self.root/'banned.txt').write_text('new ban')
        with self.assertRaisesRegex(ValueError,'rules changed'): core.export(self.root,source,v)
    def test_agent_split_and_concurrency(self):
        import threading, time
        self.assertEqual(core.agent_limits({'agents':{'max_agents':5}}),(3,2)); self.assertEqual(core.agent_limits({'agents':{'max_agents':1}}),(1,1))
        with self.assertRaises(ValueError): core.agent_limits({'agents':{'max_agents':3,'generation':2,'validation':2}})
        run=core.new_run(self.root,'test'); lock=threading.Lock(); state={'active':0,'peak':0}; results=[]
        def worker(item):
            with lock:
                state['active']+=1; state['peak']=max(state['peak'],state['active'])
            time.sleep(.03)
            with lock: state['active']-=1
            return item['id'],4,4
        core.parallel_stage(run,'generation',{'type':'command'},[{'id':str(i)} for i in range(6)],2,worker,lambda item,result:results.append(result))
        self.assertEqual(state['peak'],2); self.assertEqual(len(results),6)
    def test_agent_review_flows_into_validation(self):
        import sys
        adapter=self.root/'reviewer.py'
        adapter.write_text("import sys,json\np=sys.stdin.read(); assert 'SOURCE_ONLY' in p and 'WRITER_SECRET' not in p\nprint(json.dumps({'status':'fail','findings':[{'severity':'fail','message':'bad preference'}]}))\n")
        settings=core.read_json(self.root/'config.json'); settings['roles']['validation']['provider']={'type':'command','model':'review-model','command':[sys.executable,str(adapter)]}; core.dump(self.root/'config.json',settings)
        (self.root/'instructions.md').write_text('WRITER_SECRET'); src=self.root/'data.jsonl'; core.jsonl(src,[{'source':'SOURCE_ONLY'}]); run=core.prepare(self.root,src)
        a=list(core.rows(run/'assignments.jsonl'))[0]; data=run/'candidates.jsonl'; core.jsonl(data,[{'prompt':'p','chosen':'a','rejected':'b','_assignment_id':a['id']}])
        core.review(self.root,run); vr=core.validate(self.root,data)
        self.assertEqual(list(core.rows(vr/'findings.jsonl'))[0]['status'],'fail')
        with self.assertRaisesRegex(ValueError,'failed records'): core.export(self.root,data,vr)
    def test_coordinator_produces_scoped_plan(self):
        import sys
        adapter=self.root/'coordinator.py'; adapter.write_text("import json,sys\np=sys.stdin.read(); assignments=json.loads(p.split('Assignments: ',1)[1])\nfor a in assignments: print(json.dumps({'id':a['id'],'instruction':'focus '+str(a['source']['q'])}))\n")
        cfg=core.read_json(self.root/'config.json'); cfg['roles']['coordinator']['provider']={'type':'command','model':'planner','command':[sys.executable,str(adapter)]}; core.dump(self.root/'config.json',cfg)
        source=self.root/'data.jsonl'; core.jsonl(source,[{'q':1},{'q':2}]); run=core.prepare(self.root,source); core.coordinate(self.root,run)
        plans=list(core.rows(run/'plan.jsonl')); self.assertEqual([p['instruction'] for p in plans],['focus 1','focus 2'])
        self.assertIn('already complete',core.coordinate(self.root,run))
    def test_ordered_and_selected_validation_stages(self):
        cfg=core.read_json(self.root/'project.json'); cfg['validation_stages']=[{'name':'shape','rules':['required','schema']},{'name':'style','rules':['banned']}]; core.dump(self.root/'project.json',cfg)
        (self.root/'banned.txt').write_text('certainly\n'); source=self.root/'data.jsonl'; core.jsonl(source,[{'prompt':'p','chosen':'certainly'}])
        full=core.validate(self.root,source); findings=list(core.rows(full/'findings.jsonl'))[0]['findings']; self.assertEqual([f['stage'] for f in findings],['shape','style'])
        part=core.validate(self.root,source,'style'); self.assertEqual([f['stage'] for f in list(core.rows(part/'findings.jsonl'))[0]['findings']],['style'])
        with self.assertRaisesRegex(ValueError,'all validation stages'): core.export(self.root,source,part,True)
    def test_sft_message_content_checked(self):
        cfg=core.read_json(self.root/'project.json'); cfg['type']='sft'; cfg['fields']=['messages']; core.dump(self.root/'project.json',cfg)
        (self.root/'banned.txt').write_text('certainly\n'); source=self.root/'data.jsonl'; core.jsonl(source,[{'messages':[{'role':'assistant','content':'Certainly!'}]}])
        vr=core.validate(self.root,source); findings=list(core.rows(vr/'findings.jsonl'))[0]; self.assertEqual(findings['status'],'fail'); self.assertIn('messages[0].content',findings['findings'][0]['message'])
    def test_openai_tool_call_allows_null_assistant_content(self):
        cfg=core.read_json(self.root/'project.json'); cfg['type']='sft'; cfg['fields']=['messages']; cfg['validation_stages']=[{'name':'schema','rules':['schema']}]; core.dump(self.root/'project.json',cfg)
        source=self.root/'tool.jsonl'; core.jsonl(source,[{'messages':[{'role':'user','content':'Find a value.'},{'role':'assistant','content':None,'tool_calls':[{'id':'call_1','type':'function','function':{'name':'lookup','arguments':'{"key":"value"}'}}]},{'role':'tool','tool_call_id':'call_1','content':'Found it.'},{'role':'assistant','content':'The value is ready.'}]}])
        report=core.validate(self.root,source); finding=list(core.rows(report/'findings.jsonl'))[0]
        self.assertEqual(finding['status'],'pass'); self.assertEqual(finding['findings'],[])
        malformed=self.root/'malformed.jsonl'; core.jsonl(malformed,[{'messages':[{'role':'assistant','content':None,'tool_calls':[{'type':'function','function':{'name':'lookup','arguments':None}}]}]}])
        report=core.validate(self.root,malformed); self.assertEqual(list(core.rows(report/'findings.jsonl'))[0]['status'],'fail')
    def test_sft_max_chars_only_checks_assistant_messages(self):
        cfg=core.read_json(self.root/'project.json'); cfg.update(type='sft',fields=['messages'],validators={'required':True,'duplicates':True,'banned':True,'min_chars':0,'max_chars':1000}); cfg['validation_stages']=[{'name':'length','rules':['length']}]; core.dump(self.root/'project.json',cfg)
        source=self.root/'length.jsonl'; core.jsonl(source,[{'messages':[{'role':'user','content':'u'*1500},{'role':'assistant','content':'a'*1001}]}])
        report=core.validate(self.root,source); findings=list(core.rows(report/'findings.jsonl'))[0]['findings']
        self.assertEqual(len(findings),1); self.assertIn('messages[1].content',findings[0]['message'])
    def test_python_syntax_never_executes_code(self):
        cfg=core.read_json(self.root/'project.json'); cfg['validation_stages']=[{'name':'code','rules':['python_syntax']}]; core.dump(self.root/'project.json',cfg)
        source=self.root/'data.jsonl'; core.jsonl(source,[{'chosen':'```python\ndef broken(:\n pass\n```'}]); vr=core.validate(self.root,source)
        self.assertEqual(list(core.rows(vr/'findings.jsonl'))[0]['findings'][0]['rule'],'python_syntax')
    def test_coordinator_compacts_and_preserves_history(self):
        from unittest.mock import patch
        cfg=core.read_json(self.root/'config.json'); cfg['roles']['coordinator']['provider']={'type':'command','model':'x','command':['unused'],'batch_size':1,'context_chars':1,'protected_plans':1}; core.dump(self.root/'config.json',cfg)
        source=self.root/'data.jsonl'; core.jsonl(source,[{'q':1},{'q':2},{'q':3}]); run=core.prepare(self.root,source); calls=[]
        def fake(provider,prompt,run,assignment):
            calls.append(assignment)
            if assignment.startswith('compaction-'): return 'Preserve concise style'
            batch=__import__('json').loads(prompt.split('Assignments: ',1)[1]); return '\n'.join(__import__('json').dumps({'id':a['id'],'instruction':'plan'}) for a in batch)
        with patch('wordfactory.core.call_provider',fake): core.coordinate(self.root,run)
        self.assertTrue(any(x.startswith('compaction-') for x in calls)); self.assertTrue(list((run/'compactions').glob('*.original.json'))); self.assertEqual(len(list(core.rows(run/'plan.jsonl'))),3)
    def test_huggingface_provenance_reaches_export(self):
        import sys, types
        from unittest.mock import patch
        fake=types.SimpleNamespace(load_dataset=lambda name,subset,split:[{'text':'source'}])
        with patch.dict(sys.modules,{'datasets':fake}): source=core.import_hf(self.root,'org/data','train','v1')
        run=core.prepare(self.root,source); a=list(core.rows(run/'assignments.jsonl'))[0]; candidate=run/'candidates.jsonl'; core.jsonl(candidate,[{'prompt':'p','chosen':'a','rejected':'b','_assignment_id':a['id']}])
        result=core.export(self.root,candidate,core.validate(self.root,candidate)); manifest=core.read_json(result.with_suffix('.manifest.json'))
        self.assertEqual(manifest['source_dataset'],'org/data'); self.assertEqual(manifest['source_provenance']['split'],'train')
    def test_ban_matching_options(self):
        cfg=core.read_json(self.root/'project.json'); cfg['ban_matching']={'case_sensitive':True,'whole_word':False}; core.dump(self.root/'project.json',cfg); (self.root/'banned.txt').write_text('cat\n')
        source=self.root/'data.jsonl'; core.jsonl(source,[{'prompt':'p','chosen':'Catalog','rejected':'concatenate'}]); report=core.validate(self.root,source)
        findings=list(core.rows(report/'findings.jsonl'))[0]['findings']; self.assertEqual(len(findings),1); self.assertIn('rejected',findings[0]['message'])
    def test_stage_selects_a_plugin(self):
        for name in ('a','b'): (self.root/'validators'/f'{name}.py').write_text(f"def validate(record, config):\n return [{{'severity':'review','message':'{name}'}}]\n")
        cfg=core.read_json(self.root/'project.json'); cfg['validation_stages']=[{'name':'custom','rules':['plugin:a.py']}]; core.dump(self.root/'project.json',cfg)
        source=self.root/'data.jsonl'; core.jsonl(source,[{'prompt':'p'}]); vr=core.validate(self.root,source)
        self.assertEqual([f['message'] for f in list(core.rows(vr/'findings.jsonl'))[0]['findings']],['a'])
    def test_configured_mix_allocates_exact_quotas(self):
        cfg=core.read_json(self.root/'project.json'); cfg['mix']={'field':'category','total':7,'weights':{'a':3,'b':1},'seed':1}; core.dump(self.root/'project.json',cfg)
        source=self.root/'data.jsonl'; core.jsonl(source,[{'category':'a','n':1},{'category':'a','n':2},{'category':'b','n':3}]); run=core.prepare(self.root,source)
        assignments=list(core.rows(run/'assignments.jsonl')); self.assertEqual(sum(a['count'] for a in assignments),7)
        self.assertEqual(core.read_json(run/'job.json')['mix_quotas'],{'a':5,'b':2})
        self.assertEqual(sum(a['count'] for a in assignments if a['source']['category']=='a'),5)
    def test_generation_receives_snapshotted_bans(self):
        (self.root/'banned.txt').write_text('certainly\n'); source=self.root/'data.jsonl'; core.jsonl(source,[{'source':'x'}]); run=core.prepare(self.root,source)
        self.assertIn('certainly',(run/'instructions.md').read_text()); (self.root/'banned.txt').write_text('new\n')
        self.assertNotIn('"new"',(run/'instructions.md').read_text())
    def test_coordinator_resumes_after_partial_batch(self):
        from unittest.mock import patch
        config=core.read_json(self.root/'config.json'); config['roles']['coordinator']['provider']={'type':'command','command':['unused'],'batch_size':1}; core.dump(self.root/'config.json',config)
        src=self.root/'data.jsonl'; core.jsonl(src,[{'q':1},{'q':2}]); run=core.prepare(self.root,src); count={'calls':0}
        def fake(provider,prompt,run,assignment):
            count['calls']+=1
            if count['calls']==2: raise RuntimeError('quota exceeded')
            batch=__import__('json').loads(prompt.split('Assignments: ',1)[1]); return __import__('json').dumps({'id':batch[0]['id'],'instruction':'plan'})
        with patch('wordfactory.core.call_provider',fake):
            with self.assertRaises(RuntimeError): core.coordinate(self.root,run)
            self.assertEqual(len(list(core.rows(run/'plan.jsonl'))),1)
            with self.assertRaisesRegex(ValueError,'plan is incomplete'): core.execute(self.root,run)
            core.coordinate(self.root,run)
        self.assertEqual(len(list(core.rows(run/'plan.jsonl'))),2)
    def test_javascript_syntax_is_checked_without_execution(self):
        cfg=core.read_json(self.root/'project.json'); cfg['validation_stages']=[{'name':'js','rules':['javascript_syntax']}]; core.dump(self.root/'project.json',cfg)
        marker_path=self.root/'should-not-exist'; source=self.root/'data.jsonl'
        code=f"import fs from 'node:fs'; fs.writeFileSync({str(marker_path)!r}, 'x');"
        core.jsonl(source,[{'chosen':'```js\n'+code+'\n```'},{'chosen':'```javascript\nconst x = ;\n```'}])
        report=core.validate(self.root,source); results=list(core.rows(report/'findings.jsonl'))
        self.assertEqual(results[0]['status'],'pass'); self.assertEqual(results[1]['findings'][0]['rule'],'javascript_syntax'); self.assertFalse(marker_path.exists())
    def test_provider_switch_preserves_completed_assignments(self):
        from unittest.mock import patch
        settings=core.read_json(self.root/'config.json'); settings['agents']={'max_agents':1}; settings['providers']['first']={'type':'command','model':'one','command':['unused']}; settings['providers']['second']={'type':'command','model':'two','command':['unused']}; settings['roles']['generation']['provider']=settings['providers']['first']; core.dump(self.root/'config.json',settings)
        source=self.root/'data.jsonl'; core.jsonl(source,[{'n':1},{'n':2}]); run=core.prepare(self.root,source); calls=[]
        def fake(provider,prompt,run,assignment):
            calls.append(provider['model'])
            if provider['model']=='one' and len(calls)==2: raise RuntimeError('usage limit')
            return __import__('json').dumps({'prompt':assignment,'chosen':'good','rejected':'bad'})
        with patch('wordfactory.core.call_provider',fake):
            with self.assertRaises(RuntimeError): core.execute(self.root,run)
            core.switch_provider(self.root,run,'generation','second'); core.execute(self.root,run)
        data=list(core.rows(run/'candidates.jsonl')); self.assertEqual([x['_model'] for x in data],['one','two']); self.assertIn('provider_switched',[e['event'] for e in core.rows(run/'events.jsonl')])
    def test_profiles_apply_and_preserve_existing_presets(self):
        settings=core.read_json(self.root/'config.json'); settings['providers']['codex-luna']['model']='my-luna'; core.dump(self.root/'config.json',settings); core.install_presets(self.root)
        self.assertEqual(core.read_json(self.root/'config.json')['providers']['codex-luna']['model'],'my-luna')
        core.select_profile(self.root,'openai-terra-codex-luna'); cfg=core.config(self.root)
        self.assertEqual(cfg['roles']['coordinator']['model'],'gpt-6.1-terra')
        self.assertEqual(cfg['roles']['coordinator']['type'],'responses')
        self.assertEqual(cfg['roles']['validation']['model'],'my-luna')
    def test_gpt_api_profile_uses_responses_for_terra_and_luna(self):
        settings=core.read_json(self.root/'config.json')
        self.assertEqual(settings['providers']['openai-api-terra']['type'],'responses')
        self.assertEqual(settings['providers']['openai-api-terra']['base_url'],'https://api.openai.com/v1')
        core.select_profile(self.root,'openai-api-terra-luna')
        cfg=core.config(self.root)
        self.assertEqual(cfg['roles']['coordinator']['model'],'gpt-6.1-terra')
        self.assertEqual(cfg['roles']['coordinator']['type'],'responses')
        self.assertEqual(cfg['roles']['generation']['model'],'gpt-6-luna')
        self.assertEqual(cfg['roles']['validation']['model'],'gpt-6-luna')
    def test_generation_recovers_committed_checkpoint_before_output(self):
        from unittest.mock import patch
        cfg=core.read_json(self.root/'config.json'); cfg['roles']['generation']['provider']={'type':'command','model':'m','command':['unused']}; core.dump(self.root/'config.json',cfg)
        source=self.root/'data.jsonl'; core.jsonl(source,[{'q':1}]); run=core.prepare(self.root,source)
        with patch('wordfactory.core.call_provider',return_value=json.dumps({'prompt':'p','chosen':'a','rejected':'b'})): core.execute(self.root,run)
        expected=(run/'candidates.jsonl').read_text(); (run/'candidates.jsonl').unlink()
        with patch('wordfactory.core.call_provider') as call: core.execute(self.root,run); call.assert_not_called()
        self.assertEqual((run/'candidates.jsonl').read_text(),expected)
    def test_generation_refuses_conflicting_materialized_output(self):
        from unittest.mock import patch
        cfg=core.read_json(self.root/'config.json'); cfg['roles']['generation']['provider']={'type':'command','model':'m','command':['unused']}; core.dump(self.root/'config.json',cfg)
        source=self.root/'data.jsonl'; core.jsonl(source,[{'q':1}]); run=core.prepare(self.root,source)
        with patch('wordfactory.core.call_provider',return_value=json.dumps({'prompt':'p','chosen':'a','rejected':'b'})): core.execute(self.root,run)
        data=list(core.rows(run/'candidates.jsonl')); data[0]['chosen']='edited'; core.jsonl(run/'candidates.jsonl',data)
        with self.assertRaisesRegex(ValueError,'conflicts'): core.execute(self.root,run)
    def test_review_recovers_checkpoint_after_output_loss(self):
        from unittest.mock import patch
        cfg=core.read_json(self.root/'config.json'); cfg['roles']['generation']['provider']={'type':'command','model':'w','command':['unused']}; cfg['roles']['validation']['provider']={'type':'command','model':'r','command':['unused']}; core.dump(self.root/'config.json',cfg)
        source=self.root/'data.jsonl'; core.jsonl(source,[{'q':1}]); run=core.prepare(self.root,source)
        with patch('wordfactory.core.call_provider',return_value=json.dumps({'prompt':'p','chosen':'a','rejected':'b'})): core.execute(self.root,run)
        with patch('wordfactory.core.call_provider',return_value=json.dumps({'status':'pass','findings':[]})): core.review(self.root,run)
        expected=(run/'agent_reviews.jsonl').read_text(); (run/'agent_reviews.jsonl').unlink()
        with patch('wordfactory.core.call_provider') as call: core.review(self.root,run); call.assert_not_called()
        self.assertEqual((run/'agent_reviews.jsonl').read_text(),expected)
    def test_new_review_run_preserves_old_review_and_provenance(self):
        from unittest.mock import patch
        settings=core.read_json(self.root/'config.json'); settings['roles']['generation']['provider']={'type':'command','model':'w','command':['unused']}; settings['roles']['validation']['provider']={'type':'command','model':'r','command':['unused']}; core.dump(self.root/'config.json',settings)
        source=self.root/'data.jsonl'; core.jsonl(source,[{'q':1}]); original=core.prepare(self.root,source)
        with patch('wordfactory.core.call_provider',return_value=json.dumps({'prompt':'p','chosen':'a','rejected':'b'})): core.execute(self.root,original)
        with patch('wordfactory.core.call_provider',return_value=json.dumps({'status':'pass','findings':[]})): core.review(self.root,original)
        old=(original/'agent_reviews.jsonl').read_bytes(); newer=core.prepare_review(self.root,original/'candidates.jsonl')
        with patch('wordfactory.core.call_provider',return_value=json.dumps({'status':'review','findings':[]})): core.review(self.root,newer)
        self.assertEqual((original/'agent_reviews.jsonl').read_bytes(),old); result=core.validate(self.root,newer/'candidates.jsonl')
        self.assertEqual(list(core.rows(result/'findings.jsonl'))[0]['status'],'review'); self.assertEqual(core.read_json(newer/'job.json')['source'],str(source.resolve()))
    def test_export_refuses_modified_findings(self):
        source=self.root/'data.jsonl'; core.jsonl(source,[{'prompt':'p','chosen':'a','rejected':'b'}]); validation=core.validate(self.root,source)
        core.jsonl(validation/'findings.jsonl',[{'line':1,'status':'pass','findings':[]}])
        with self.assertRaisesRegex(ValueError,'findings changed'): core.export(self.root,source,validation)
    def test_interrupt_drains_inflight_results_before_stopping(self):
        import concurrent.futures
        from unittest.mock import patch
        real_wait=concurrent.futures.wait; calls={'n':0}; saved=[]; run=core.new_run(self.root,'test')
        def wait_once(*args,**kwargs):
            calls['n']+=1
            if calls['n']==1: raise KeyboardInterrupt
            return real_wait(*args,**kwargs)
        def worker(item): return item['id'],4,4
        with patch('wordfactory.core.concurrent.futures.wait',side_effect=wait_once):
            with self.assertRaises(KeyboardInterrupt): core.parallel_stage(run,'generation',{'type':'command'},[{'id':'1'},{'id':'2'}],1,worker,lambda item,result:saved.append(result))
        self.assertEqual(saved,['1']); self.assertIn('interrupt_requested',[x['event'] for x in core.rows(run/'events.jsonl')])
    def test_ban_exceptions_only_cover_matched_spans(self):
        cfg=core.read_json(self.root/'project.json'); cfg['ban_exceptions']=['not certainly']; core.dump(self.root/'project.json',cfg); (self.root/'banned.txt').write_text('certainly\n')
        source=self.root/'data.jsonl'; core.jsonl(source,[{'prompt':'p','chosen':'not certainly','rejected':'no'},{'prompt':'p2','chosen':'not certainly; certainly','rejected':'no'}]); report=core.validate(self.root,source)
        self.assertEqual([row['status'] for row in core.rows(report/'findings.jsonl')],['pass','fail'])
    def test_resume_and_compaction(self):
        src=self.root/'data.jsonl'; core.jsonl(src,[{'q':1},{'q':2}]); run=core.prepare(self.root,src); self.assertIn('Manual',core.execute(self.root,run))
        messages=[{'role':'user','content':str(i)} for i in range(10)]; out=compaction.save(run,messages,'Keep the assignment',2)
        self.assertEqual(out[-2:],messages[-2:]); self.assertTrue((run/'compactions'/'0001.original.json').exists())

    def test_facts_only_extraction_resumes_and_writers_never_receive_raw_source(self):
        from unittest.mock import patch
        cfg=core.read_json(self.root/'project.json'); cfg['writer_context']='facts_only'; core.dump(self.root/'project.json',cfg)
        settings=core.read_json(self.root/'config.json'); settings['roles']['coordinator']['provider']={'type':'command','model':'coordinator','command':['unused'],'extraction_batch_size':1}; settings['roles']['generation']['provider']={'type':'command','model':'writer','command':['unused']}; core.dump(self.root/'config.json',settings)
        source=self.root/'raw.jsonl'; core.jsonl(source,[{'topic':'first','private_note':'RAW_SOURCE_SECRET_ALPHA'},{'topic':'second','private_note':'RAW_SOURCE_SECRET_BETA'}]); run=core.prepare(self.root,source)
        calls=[]; failed={'once':False}
        def fake(provider,prompt,folder,assignment):
            calls.append((assignment,prompt))
            if assignment.startswith('extract-'):
                batch=json.loads(prompt.split('Assignments: ',1)[1])
                if batch[0]['source_index']==2 and not failed['once']:
                    failed['once']=True; raise RuntimeError('usage cap')
                return '\n'.join(json.dumps({'id':item['id'],'facts':[f"Topic is {item['source']['topic']}."]}) for item in batch)
            if assignment.startswith('coordinator-'):
                self.assertNotIn('RAW_SOURCE_SECRET_',prompt)
                batch=json.loads(prompt.split('Assignments: ',1)[1]); return '\n'.join(json.dumps({'id':item['id'],'instruction':'Answer the user using the supplied facts.'}) for item in batch)
            self.assertNotIn('RAW_SOURCE_SECRET_',prompt)
            return json.dumps({'prompt':'Question','chosen':'Helpful answer','rejected':'Weak answer'})
        with patch('wordfactory.core.call_provider',fake):
            with self.assertRaisesRegex(RuntimeError,'paused'): core.extract(self.root,run)
            self.assertEqual(len(list(core.rows(run/'extractions.jsonl'))),1)
            core.extract(self.root,run); core.coordinate(self.root,run); core.execute(self.root,run)
        self.assertNotIn('RAW_SOURCE_SECRET_', (run/'extractions.jsonl').read_text())
        generation_prompts=[prompt for assignment,prompt in calls if assignment in {item['id'] for item in core.rows(run/'assignments.jsonl')}]
        self.assertEqual(len(generation_prompts),2)
        for prompt in generation_prompts:
            assignment=json.loads(prompt.split('Assignment: ',1)[1].split('\nCoordinator instruction',1)[0])
            self.assertIn('facts',assignment); self.assertNotIn('source',assignment)

    def test_plugins_report_corpus_targets_and_near_duplicates(self):
        (self.root/'validators'/'corpus_quality.py').write_text('from wordfactory.dataset_stats import quality_findings\ndef validate(record, config):\n return []\ndef validate_dataset(records, config):\n return quality_findings(records, config)\n')
        cfg=core.read_json(self.root/'project.json'); cfg['validation_stages']=[{'name':'dataset','rules':['plugins']}]; cfg['near_duplicates']={'enabled':True,'threshold':0.85,'shingle_words':3,'min_words':8}
        cfg['quality_targets']={'conversation_mean_assistant_length_chars':{'min':400,'max':600},'turn_distribution_percent':{'1':58,'2':20,'3-4':20,'5-10':2},'turn_distribution_tolerance_pp':2}; core.dump(self.root/'project.json',cfg)
        source=self.root/'near.jsonl'; prompt='A long retention email about the archive records should be sent before the quarterly review begins'; core.jsonl(source,[{'prompt':prompt,'chosen':'Okay','rejected':'No'},{'prompt':prompt+' tomorrow','chosen':'Okay','rejected':'No'}])
        report=core.validate(self.root,source); findings=core.read_json(report/'dataset_findings.json')
        self.assertTrue(any(item['rule']=='near_duplicate' and item.get('severity')=='review' for item in findings))
        self.assertTrue(any(item['rule'] in ('assistant_turn_mean','conversation_turn_shape') and item.get('severity')=='review' for item in findings))

    def test_near_duplicate_limit_reports_truncation(self):
        cfg=core.read_json(self.root/'project.json'); cfg['validation_stages']=[{'name':'near','rules':['plugins']}]; cfg['near_duplicates']={'enabled':True,'threshold':0.85,'shingle_words':3,'min_words':8,'max_findings':1}; core.dump(self.root/'project.json',cfg)
        prompt='A detailed retention email about archive records should reach the review team before the next quarter begins'
        source=self.root/'repeated.jsonl'; core.jsonl(source,[{'prompt':prompt+f' item {n}'} for n in range(5)])
        report=core.validate(self.root,source); findings=core.read_json(report/'dataset_findings.json')
        self.assertTrue(any(item['rule']=='near_duplicate_findings_truncated' for item in findings))

if __name__=='__main__': unittest.main()
