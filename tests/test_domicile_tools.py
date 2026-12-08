import asyncio, json, os, subprocess, sys, tempfile, unittest, unittest.mock
from pathlib import Path
from wordfactory._domicile import local_tools as LT


class DomicileToolTests(unittest.TestCase):
    def test_filesystem_permission_phases_are_narrow(self):
        self.assertEqual(LT.resolve_phase('readonly'), ['Read','Glob','Grep'])
        self.assertEqual(LT.resolve_phase('write'), ['Read','Glob','Grep','Write','Edit'])
        self.assertEqual(LT.resolve_phase('sandbox'), ['Read','Glob','Grep','Write','Edit','Bash'])
        self.assertFalse({'WebSearch','WebFetch','ReadImage','ToolWake','GmailRead'} & set(LT.resolve_phase('full')))

    def test_read_write_and_edit_obey_assignment_roots(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)/'assignment'; root.mkdir()
            outside=Path(d)/'other-assignment.txt'; outside.write_text('do not expose')
            original=root/'task.txt'; original.write_text('alpha beta')
            readonly=LT.resolve_phase('readonly')
            result=asyncio.run(LT.dispatch('Read',{'path':str(original)},readonly,read_roots=[root],write_roots=[]))
            self.assertIn('alpha beta',result)
            denied=asyncio.run(LT.dispatch('Read',{'path':str(outside)},readonly,read_roots=[root],write_roots=[]))
            self.assertTrue(denied.startswith('DENIED:'))
            write=LT.resolve_phase('write')
            denied=asyncio.run(LT.dispatch('Write',{'path':str(root/'new.txt'),'content':'x'},write,read_roots=[root],write_roots=[]))
            self.assertTrue(denied.startswith('DENIED:'))
            result=asyncio.run(LT.dispatch('Edit',{'path':str(original),'old':'alpha','new':'gamma'},write,read_roots=[root],write_roots=[root]))
            self.assertIn('gamma beta',original.read_text())
            self.assertIn('Edit',result)

    def test_mcp_server_lists_and_executes_only_configured_tools(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)/'assignment'; root.mkdir(); task=root/'task.md'; task.write_text('one task')
            log=root/'tool_calls.jsonl'
            env=os.environ.copy(); env.update({
                'PYTHONPATH':str(Path(__file__).resolve().parents[1]),
                'DOMICILE_TOOL_PHASE':'readonly',
                'DOMICILE_READ_ROOTS':json.dumps([str(root)]),
                'DOMICILE_WRITE_ROOTS':'[]',
                'WORDFACTORY_TOOL_LOG':str(log),
            })
            requests=[
                {'jsonrpc':'2.0','id':1,'method':'initialize','params':{'protocolVersion':'2024-11-05'}},
                {'jsonrpc':'2.0','id':2,'method':'tools/list','params':{}},
                {'jsonrpc':'2.0','id':3,'method':'tools/call','params':{'name':'Read','arguments':{'path':str(task)}}},
            ]
            proc=subprocess.run([sys.executable,'-m','wordfactory.domicile_mcp_server'],
                                input='\n'.join(json.dumps(x) for x in requests)+'\n',
                                text=True,capture_output=True,env=env,timeout=10,check=True)
            replies=[json.loads(line) for line in proc.stdout.splitlines()]
            names=[tool['name'] for tool in replies[1]['result']['tools']]
            self.assertEqual(names,['Read','Glob','Grep'])
            self.assertIn('one task',replies[2]['result']['content'][0]['text'])
            event=json.loads(log.read_text().splitlines()[0])
            self.assertEqual(event['tool'],'Read')
            self.assertNotIn('content',event)

    def test_mcp_server_enforces_per_assignment_tool_round_limit(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)/'assignment'; root.mkdir(); task=root/'task.md'; task.write_text('one task')
            log=root/'tool_calls.jsonl'
            env=os.environ.copy(); env.update({
                'PYTHONPATH':str(Path(__file__).resolve().parents[1]),
                'DOMICILE_TOOL_PHASE':'readonly',
                'DOMICILE_TOOL_MAX_ROUNDS':'1',
                'DOMICILE_READ_ROOTS':json.dumps([str(root)]),
                'DOMICILE_WRITE_ROOTS':'[]',
                'WORDFACTORY_TOOL_LOG':str(log),
            })
            request={'jsonrpc':'2.0','method':'tools/call','params':{'name':'Read','arguments':{'path':str(task)}}}
            requests=[dict(request,id=1),dict(request,id=2)]
            proc=subprocess.run([sys.executable,'-m','wordfactory.domicile_mcp_server'],
                                input='\n'.join(json.dumps(x) for x in requests)+'\n',
                                text=True,capture_output=True,env=env,timeout=10,check=True)
            replies=[json.loads(line) for line in proc.stdout.splitlines()]
            self.assertIn('one task',replies[0]['result']['content'][0]['text'])
            self.assertIn('tool-round limit reached',replies[1]['result']['content'][0]['text'])



class BashSandboxConfinementTests(unittest.TestCase):
    def test_home_directories_are_hidden_by_default(self):
        from wordfactory._domicile import sandbox
        with tempfile.TemporaryDirectory() as d:
            fake=Path(d)/'bin'; fake.mkdir(); bwrap=fake/'bwrap'
            bwrap.write_text('#!/bin/sh\n'); bwrap.chmod(0o755)
            with unittest.mock.patch('shutil.which',return_value=str(bwrap)):
                argv=sandbox.bwrap_argv(['true'],[Path(d)/'ws'],Path(d)/'ws')
        tmpfs=[argv[i+1] for i,a in enumerate(argv) if a=='--tmpfs']
        self.assertIn(str(Path.home().resolve()),tmpfs)
        # Hidden trees are mounted before the workspace is bound back in.
        self.assertLess(argv.index(str(Path.home().resolve())),argv.index('--bind'))

    @unittest.skipUnless(__import__('shutil').which('bwrap'),'bubblewrap not installed')
    def test_sandboxed_bash_cannot_read_beside_its_workspace(self):
        from wordfactory._domicile import sandbox
        ok,why=sandbox.bwrap_probe()
        if not ok:
            self.skipTest(why)
        with tempfile.TemporaryDirectory() as d:
            private=Path(d)/'private'; ws=private/'run'/'assignment'; ws.mkdir(parents=True)
            (private/'provider.key').write_text('sk-should-not-leak')
            (ws/'task.txt').write_text('visible')
            cmd=sandbox.bwrap_argv(['sh','-c','cat task.txt; cat ../../provider.key; echo x > out.txt'],
                                   [ws],ws,hide=[private])
            proc=subprocess.run(cmd,capture_output=True,text=True,timeout=15)
            self.assertIn('visible',proc.stdout)
            self.assertNotIn('sk-should-not-leak',proc.stdout+proc.stderr)
            self.assertEqual((ws/'out.txt').read_text().strip(),'x')
