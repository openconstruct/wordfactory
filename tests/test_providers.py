import json, os, tempfile, unittest
from pathlib import Path
from unittest.mock import patch
from wordfactory import providers

class ProviderTests(unittest.TestCase):
    def test_classification(self):
        self.assertEqual(providers.classify('usage limit reached'),'usage_cap')
        self.assertEqual(providers.classify('slow down',429),'rate_limit')
        self.assertEqual(providers.classify('unauthorized',401),'authentication')
    def test_claude_args_and_input(self):
        calls=[]
        def fake(args,prompt,timeout,cwd=None):
            calls.append((args,prompt,timeout))
            config_path=Path(args[args.index('--mcp-config')+1])
            self.assertEqual(json.loads(config_path.read_text()),{'mcpServers':{}})
            return '{"ok":true}'
        with patch('wordfactory.providers._run',fake):
            result=providers.complete({'type':'claude','model':'test'},'private prompt','.', 'x')
        self.assertEqual(result,'{"ok":true}'); self.assertEqual(calls[0][1],'private prompt')
        self.assertIn('--tools',calls[0][0]); self.assertNotIn('--allowedTools',calls[0][0]); self.assertIn('--strict-mcp-config',calls[0][0])
        self.assertIn('--system-prompt',calls[0][0]); self.assertNotIn('private prompt',calls[0][0])
    def test_claude_receives_only_configured_domicile_mcp_tools(self):
        with tempfile.TemporaryDirectory() as d:
            run=Path(d)/'run'; run.mkdir(); sequence=run/'attempts'/'a'/'sequences'/'s'; sequence.mkdir(parents=True)
            def fake(args,prompt,timeout,cwd=None):
                config=json.loads(Path(args[args.index('--mcp-config')+1]).read_text())
                self.assertEqual(list(config['mcpServers']),['wordfactory'])
                server=config['mcpServers']['wordfactory']
                self.assertEqual(server['args'],['-m','wordfactory.domicile_mcp_server'])
                self.assertEqual(server['env']['DOMICILE_TOOL_PHASE'],'readonly')
                self.assertIn('--allowedTools',args)
                self.assertIn('mcp__wordfactory__Read',args)
                self.assertNotIn('Bash',args)
                self.assertEqual(len(list(Path(cwd).glob('task-*.md'))),1)
                return 'answer'
            with patch('wordfactory.providers._run',side_effect=fake):
                result=providers.complete({'type':'claude'},'task',run,'a',tool_settings={'phase':'readonly'},sequence=sequence)
            self.assertEqual(result,'answer')
    def test_codex_final_message(self):
        def fake(args,prompt,timeout,cwd=None):
            self.assertEqual(prompt,'input'); self.assertNotIn('--sandbox',args)
            self.assertIn('--ignore-user-config',args); self.assertIn('--strict-config',args)
            self.assertNotIn('mcp_servers={}',args)
            self.assertIn('worker inside Wordfactory',Path(cwd,'AGENTS.md').read_text())
            catalog_arg=next(arg for arg in args if arg.startswith('model_catalog_json='))
            catalog_path=Path(json.loads(catalog_arg.split('=',1)[1]))
            self.assertTrue(catalog_path.is_file()); self.assertEqual(json.loads(catalog_path.read_text()),{'models':[{}]})
            Path(args[args.index('--output-last-message')+1]).write_text('final')
            return 'noise'
        with patch('wordfactory.providers._codex_tool_controls',return_value=(['shell_tool'],'{"models":[{}]}')),patch('wordfactory.providers._run',fake):
            self.assertEqual(providers.complete({'type':'codex','model':'m'},'input','.','a'),'final')
    def test_codex_receives_only_configured_domicile_mcp_tools(self):
        with tempfile.TemporaryDirectory() as d:
            run=Path(d)/'run'; run.mkdir(); sequence=run/'attempts'/'a'/'sequences'/'s'; sequence.mkdir(parents=True)
            def fake(args,prompt,timeout,cwd=None):
                self.assertNotIn('--sandbox',args)
                self.assertIn('--approve-for-me',args)
                joined=' '.join(args)
                self.assertIn('mcp_servers.wordfactory.command=',joined)
                self.assertIn('mcp_servers.wordfactory.args=',joined)
                self.assertIn('DOMICILE_TOOL_PHASE',joined)
                self.assertNotIn('mcp_servers={}',args)
                Path(args[args.index('--output-last-message')+1]).write_text('answer')
                return ''
            with patch('wordfactory.providers._codex_tool_controls',return_value=(['shell_tool'],'{"models":[{}]}')),patch('wordfactory.providers._run',side_effect=fake):
                result=providers.complete({'type':'codex','model':'m'},'task',run,'a',tool_settings={'phase':'readonly'},sequence=sequence)
            self.assertEqual(result,'answer')
    def test_codex_tool_controls_strip_user_tools_and_model_native_tools(self):
        import subprocess
        catalog={'models':[{'slug':'gpt-6.1-terra','apply_patch_tool_type':'freeform','multi_agent_version':'v2'}]}
        calls=[]
        def fake(args,**kwargs):
            calls.append((args,kwargs))
            self.assertIn('CODEX_HOME',kwargs['env'])
            if args[1]=='features':
                return subprocess.CompletedProcess(args,0,'shell_tool stable true\nmulti_agent stable true\n','')
            return subprocess.CompletedProcess(args,0,json.dumps(catalog),'')
        providers._codex_tool_controls.cache_clear()
        with patch('wordfactory.providers.subprocess.run',side_effect=fake):
            disabled,override=providers._codex_tool_controls('codex','gpt-6.1-terra')
        self.assertEqual(disabled,['multi_agent','shell_tool'])
        model_config=json.loads(override)
        self.assertIsNone(model_config['models'][0]['apply_patch_tool_type'])
        self.assertIsNone(model_config['models'][0]['multi_agent_version'])
        self.assertNotEqual(calls[0][1]['env']['CODEX_HOME'],os.environ.get('CODEX_HOME'))
        providers._codex_tool_controls.cache_clear()
    def test_opencode_events_and_completion(self):
        events='\n'.join(json.dumps(x) for x in [{'type':'text','part':{'text':'{"ok":true}'}},{'type':'step_finish','part':{'reason':'stop'}}])
        def fake(args,prompt,timeout,cwd=None,env=None):
            self.assertIn('--pure',args)
            cfg=json.loads(Path(cwd,'opencode.json').read_text())
            isolated=json.loads(env['OPENCODE_CONFIG_CONTENT'])
            self.assertEqual(isolated,cfg)
            self.assertEqual(env['PWD'],str(Path(cwd).resolve()))
            self.assertEqual(env['OPENCODE_DISABLE_PROJECT_CONFIG'],'true')
            self.assertEqual(env['OPENCODE_DISABLE_EXTERNAL_SKILLS'],'true')
            self.assertEqual(cfg['tools'],{'*':False})
            self.assertEqual(cfg['agent']['reviewer']['tools'],{'*':False})
            self.assertEqual(cfg['agent']['reviewer']['steps'],24)
            self.assertIn('worker inside Wordfactory',cfg['agent']['reviewer']['prompt'])
            return events
        with patch('wordfactory.providers._run',side_effect=fake) as call:
            result=providers.complete({'type':'opencode','agent':'reviewer','model':'provider/model'},'hello','.','a')
        self.assertEqual(result,'{"ok":true}'); self.assertEqual(call.call_args.args[1],'hello'); self.assertNotIn('hello',call.call_args.args[0])
        self.assertEqual(providers._tool_round_limit({}),24)
        tool_events='\n'.join(json.dumps(x) for x in [{'type':'step_finish','part':{'reason':'tool-calls'}}])
        with patch('wordfactory.providers._run',return_value=tool_events):
            with self.assertRaises(providers.ProviderError) as error: providers.complete({'type':'opencode','agent':'reviewer'},'hello','.','a')
        self.assertEqual(error.exception.category,'tool_policy_violation')
        with patch('wordfactory.providers._run',return_value=''):
            with self.assertRaises(providers.ProviderError): providers.complete({'type':'opencode','agent':'reviewer'},'hello','.','a')
        with self.assertRaises(ValueError): providers.complete({'type':'opencode'},'hello','.','a')
    def test_opencode_native_library_leak_is_confined_and_removed(self):
        events='\n'.join(json.dumps(x) for x in [{'type':'text','part':{'text':'ok'}},{'type':'step_finish','part':{'reason':'stop'}}])
        seen={}
        def fake(args,prompt,timeout,cwd=None,env=None):
            scratch=Path(env['TMPDIR']); self.assertTrue(scratch.is_dir())
            self.assertNotEqual(scratch.resolve(),Path(tempfile.gettempdir()).resolve())
            Path(scratch,'.leak-00000000.so').write_bytes(b'x'); seen['dir']=scratch
            return events
        with patch('wordfactory.providers._run',side_effect=fake):
            providers.complete({'type':'opencode','agent':'reviewer'},'hello','.','a')
        self.assertFalse(seen['dir'].exists())
    def test_opencode_rejects_empty_and_raw_dsml_text_events(self):
        for value in ('', '  \n', '</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>'):
            events='\n'.join(json.dumps(x) for x in [
                {'type':'text','part':{'text':value}},
                {'type':'step_finish','part':{'reason':'stop'}},
            ])
            with self.subTest(value=value), patch('wordfactory.providers._run',return_value=events):
                with self.assertRaises(providers.ProviderError) as error:
                    providers.complete({'type':'opencode','agent':'reviewer'},'hello','.','a')
                self.assertEqual(error.exception.category,'incomplete')
                self.assertIn('stop',str(error.exception))
    def test_opencode_allows_only_configured_wordfactory_mcp_tools(self):
        with tempfile.TemporaryDirectory() as d:
            run=Path(d)/'run'; run.mkdir(); sequence=run/'attempts'/'a'/'sequences'/'s'; sequence.mkdir(parents=True)
            events='\n'.join(json.dumps(x) for x in [{'type':'text','part':{'text':'answer'}},{'type':'step_finish','part':{'reason':'stop'}}])
            def fake(args,prompt,timeout,cwd=None,env=None):
                cfg=json.loads(Path(cwd,'opencode.json').read_text())
                self.assertEqual(json.loads(env['OPENCODE_CONFIG_CONTENT']),cfg)
                self.assertEqual(cfg['permission']['*'],'deny')
                self.assertEqual(list(cfg['mcp']),['wordfactory'])
                self.assertEqual(env['OPENCODE_DISABLE_PROJECT_CONFIG'],'true')
                config_dir=Path(env['OPENCODE_CONFIG_DIR'])
                self.assertTrue(config_dir.is_dir())
                self.assertEqual((config_dir/'.gitignore').read_text(),'*\n')
                self.assertEqual(cfg['mcp']['wordfactory']['type'],'local')
                self.assertTrue(cfg['tools']['wordfactory_Read'])
                self.assertTrue(cfg['permission']['wordfactory_Read']=='allow')
                self.assertFalse(cfg['tools'].get('bash',False))
                self.assertEqual(cfg['mcp']['wordfactory']['environment']['DOMICILE_TOOL_PHASE'],'readonly')
                self.assertEqual(cfg['mcp']['wordfactory']['environment']['DOMICILE_TOOL_MAX_ROUNDS'],'24')
                self.assertEqual(cfg['agent']['reviewer']['steps'],24)
                return events
            with patch('wordfactory.providers._run',side_effect=fake):
                result=providers.complete({'type':'opencode','agent':'reviewer'},'task',run,'a',tool_settings={'phase':'readonly'},sequence=sequence)
            self.assertEqual(result,'answer')
    def test_opencode_retries_empty_stop_before_failing_assignment(self):
        empty=providers.ProviderError('incomplete',"OpenCode did not return a complete text response (text events=0, finish reasons=['stop'])")
        prompts=[]
        def respond(provider,prompt,timeout):
            prompts.append(prompt)
            if len(prompts)<4: raise empty
            return 'recovered'
        with patch('wordfactory.providers._opencode_once',side_effect=respond) as call, patch('wordfactory.providers.time.sleep'):
            result=providers.complete({'type':'opencode','agent':'plan'},'task','.','a')
        self.assertEqual(result,'recovered')
        self.assertEqual(call.call_count,4)
        self.assertEqual(prompts[0],'task')
        self.assertTrue(all('Wordfactory recovery' in value for value in prompts[1:]))
        self.assertTrue(all('do not repeat it unless necessary' in value for value in prompts[1:]))
        self.assertTrue(all('DSML markup' in value for value in prompts[1:]))
    def test_openai_compatible_request_and_cap(self):
        import threading
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        calls=[]
        class Handler(BaseHTTPRequestHandler):
            def log_message(self,*args): pass
            def do_POST(self):
                calls.append((self.path,self.headers.get('Authorization'),json.loads(self.rfile.read(int(self.headers['Content-Length'])))))
                if len(calls)==1:
                    body=json.dumps({'choices':[{'message':{'content':'answer'}}]}).encode(); self.send_response(200)
                else:
                    body=b'{"error":"insufficient_quota"}'; self.send_response(429)
                self.send_header('Content-Length',str(len(body))); self.end_headers(); self.wfile.write(body)
        server=ThreadingHTTPServer(('127.0.0.1',0),Handler); thread=threading.Thread(target=server.serve_forever,daemon=True); thread.start()
        try:
            provider={'type':'openai','model':'writer','base_url':f'http://127.0.0.1:{server.server_port}/v1','key_env':'WF_TEST_KEY'}
            with patch.dict(os.environ,{'WF_TEST_KEY':'test-key'}):
                self.assertEqual(providers.complete(provider,'prompt','.','a'),'answer')
                with self.assertRaises(providers.ProviderError) as error: providers.complete(provider,'prompt','.','a')
            self.assertEqual(error.exception.category,'usage_cap'); self.assertEqual(calls[0][0],'/v1/chat/completions')
            self.assertIn('No filesystem tools are enabled',calls[0][2]['messages'][0]['content'])
            self.assertEqual(calls[0][2]['messages'][1]['content'],'prompt'); self.assertNotIn('tools',calls[0][2])
        finally: server.shutdown(); server.server_close(); thread.join()
    def test_openai_api_tool_loop_uses_domicile_tools_and_logs_calls(self):
        with tempfile.TemporaryDirectory() as d:
            run=Path(d)/'run'; run.mkdir(); sequence=run/'attempts'/'a'/'sequences'/'s'; sequence.mkdir(parents=True)
            requests=[]
            def post(url,key,body,timeout):
                requests.append(body)
                if len(requests)==1:
                    ctx=providers.tool_context(); task=next(ctx['workspace'].glob('task-*.md'))
                    tool_call={'id':'call-1','type':'function','function':{'name':'Read','arguments':json.dumps({'path':str(task)})}}
                    return {'choices':[{'message':{'content':None,'tool_calls':[tool_call]},'finish_reason':'tool_calls'}]}
                return {'choices':[{'message':{'content':'answer'},'finish_reason':'stop'}]}
            provider={'type':'openai','model':'m','base_url':'https://example.invalid/v1','key_env':'WF_TOOL_TEST'}
            with patch.dict(os.environ,{'WF_TOOL_TEST':'secret'}),patch('wordfactory.providers._api_post',side_effect=post):
                result=providers.complete(provider,'private task',run,'assignment',tool_settings={'phase':'readonly'},sequence=sequence)
            self.assertEqual(result,'answer')
            names=[item['function']['name'] for item in requests[0]['tools']]
            self.assertEqual(names,['Read','Glob','Grep'])
            self.assertNotIn('Bash',names)
            self.assertTrue(any(m.get('role')=='tool' and 'private task' in m['content'] for m in requests[1]['messages']))
            log=list(sequence.glob('tool_calls.jsonl'))
            self.assertEqual(len(log),1)
            event=json.loads(log[0].read_text().splitlines()[0])
            self.assertEqual(event['tool'],'Read')
            self.assertNotIn('content',event['args'])
    def test_truncated_api_output_is_not_accepted(self):
        import io
        class Result:
            def __enter__(self): return io.BytesIO(json.dumps({'choices':[{'finish_reason':'length','message':{'content':'partial'}}]}).encode())
            def __exit__(self,*args): pass
        with patch.dict(os.environ,{'WF_TEST_KEY':'test'}),patch('wordfactory.providers.urllib.request.urlopen',return_value=Result()):
            with self.assertRaises(providers.ProviderError) as error: providers.complete({'type':'openai','base_url':'https://example.invalid','key_env':'WF_TEST_KEY','model':'m'},'p','.','x')
        self.assertEqual(error.exception.category,'incomplete')
    def test_failure_is_classified(self):
        import subprocess
        failed=subprocess.CompletedProcess([],1,'','usage limit reached')
        with patch('wordfactory.providers.subprocess.run',return_value=failed):
            with self.assertRaises(providers.ProviderError) as error: providers.complete({'type':'command','command':['fake']},'','.','a')
        self.assertEqual(error.exception.category,'usage_cap')

class ModularBackendTests(unittest.TestCase):
    def test_explicit_registration_and_rejection(self):
        def handler(config,prompt,run,assignment,timeout): return f'{config["model"]}:{prompt}'
        with patch.dict(providers.BACKENDS,{},clear=False):
            providers.register_backend('test-plugin',handler)
            self.assertEqual(providers.complete({'type':'test-plugin','model':'m'},'hello','.','a'),'m:hello')
            with self.assertRaises(ValueError): providers.register_backend('test-plugin',handler)

class ResponsesTests(unittest.TestCase):
    def test_responses_parses_completed_and_rejects_incomplete(self):
        import io
        class Result:
            def __init__(self,body): self.body=body
            def __enter__(self): return io.BytesIO(json.dumps(self.body).encode())
            def __exit__(self,*args): pass
        cfg={'type':'responses','model':'m','base_url':'https://example.invalid/v1','key_env':'WF_RESPONSE_TEST'}
        body={'status':'completed','output':[{'type':'message','content':[{'type':'output_text','text':'answer'}]}]}
        with patch.dict(os.environ,{'WF_RESPONSE_TEST':'test'}),patch('wordfactory.providers.urllib.request.urlopen',return_value=Result(body)) as request:
            self.assertEqual(providers.complete(cfg,'prompt','.','x'),'answer')
        sent=json.loads(request.call_args.args[0].data)
        self.assertIn('No filesystem tools are enabled',sent['instructions'])
        self.assertNotIn('tools',sent)
        body['status']='incomplete'
        with patch.dict(os.environ,{'WF_RESPONSE_TEST':'test'}),patch('wordfactory.providers.urllib.request.urlopen',return_value=Result(body)):
            with self.assertRaises(providers.ProviderError): providers.complete(cfg,'prompt','.','x')
        body={'status':'completed','output':[{'type':'function_call','name':'shell'}]}
        with patch.dict(os.environ,{'WF_RESPONSE_TEST':'test'}),patch('wordfactory.providers.urllib.request.urlopen',return_value=Result(body)):
            with self.assertRaises(providers.ProviderError) as error: providers.complete(cfg,'prompt','.','x')
        self.assertEqual(error.exception.category,'tool_policy_violation')
    def test_responses_api_executes_only_configured_domicile_tools(self):
        with tempfile.TemporaryDirectory() as d:
            run=Path(d)/'run'; run.mkdir(); sequence=run/'attempts'/'a'/'sequences'/'s'; sequence.mkdir(parents=True)
            requests=[]
            def post(url,key,body,timeout):
                requests.append(body)
                if len(requests)==1:
                    ctx=providers.tool_context(); task=next(ctx['workspace'].glob('task-*.md'))
                    return {'id':'resp-1','status':'completed','output':[{'type':'function_call','call_id':'fc-1','name':'Read','arguments':json.dumps({'path':str(task)})}]}
                return {'id':'resp-2','status':'completed','output':[{'type':'message','content':[{'type':'output_text','text':'answer'}]}]}
            cfg={'type':'responses','model':'m','base_url':'https://example.invalid/v1','key_env':'WF_RESPONSE_TEST'}
            with patch.dict(os.environ,{'WF_RESPONSE_TEST':'test'}),patch('wordfactory.providers._api_post',side_effect=post):
                self.assertEqual(providers.complete(cfg,'task',run,'a',tool_settings={'phase':'readonly'},sequence=sequence),'answer')
            self.assertEqual([tool['name'] for tool in requests[0]['tools']],['Read','Glob','Grep'])
            self.assertEqual(requests[1]['previous_response_id'],'resp-1')
            self.assertEqual(requests[1]['input'][0]['type'],'function_call_output')
            self.assertIn('task',requests[1]['input'][0]['output'])
