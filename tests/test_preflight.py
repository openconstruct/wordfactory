import json, os, tempfile, unittest
from pathlib import Path
from unittest import mock

from wordfactory import core
from wordfactory.providers import ProviderError


OPENAI = {'type': 'openai', 'model': 'm', 'base_url': 'https://example.invalid/v1', 'key_env': 'WF_PREFLIGHT_TEST_KEY'}


class PreflightTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.run = Path(self.tmp.name) / 'run'; self.run.mkdir()

    def tearDown(self):
        self.tmp.cleanup()

    def config(self, provider, **extra):
        core.dump(self.run / 'config.json', {'provider': {'type': 'manual'}, 'roles': {'generation': {**provider}}, **extra})

    def events(self):
        path = self.run / 'events.jsonl'
        return [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []

    def test_manual_provider_is_not_called(self):
        self.config({'type': 'manual'})
        with mock.patch('wordfactory.providers.complete') as complete:
            self.assertEqual(core.run_preflight(self.run, 'generation'), 'manual')
        complete.assert_not_called()

    def test_success_sends_one_tool_free_request(self):
        self.config(OPENAI); bodies = []
        def post(url, key, body, timeout):
            bodies.append(body); return {'choices': [{'message': {'content': 'OK'}, 'finish_reason': 'stop'}]}
        with mock.patch.dict(os.environ, {'WF_PREFLIGHT_TEST_KEY': 'k'}), mock.patch('wordfactory.providers._api_post', side_effect=post):
            self.assertEqual(core.run_preflight(self.run, 'generation'), 'ok')
        self.assertEqual(len(bodies), 1); self.assertNotIn('tools', bodies[0])
        self.assertEqual(self.events()[-1]['event'], 'preflight_ok')

    def test_missing_key_fails_fast_with_provider_name(self):
        self.config(OPENAI)
        env = {k: v for k, v in os.environ.items() if k != 'WF_PREFLIGHT_TEST_KEY'}
        with mock.patch.dict(os.environ, env, clear=True), mock.patch('wordfactory.providers._api_post') as post:
            with self.assertRaisesRegex(RuntimeError, r'Pre-flight check failed for generation provider openai · m @ example.invalid \(authentication\)'):
                core.run_preflight(self.run, 'generation')
        post.assert_not_called()

    def test_usage_cap_is_fatal(self):
        self.config(OPENAI)
        with mock.patch.dict(os.environ, {'WF_PREFLIGHT_TEST_KEY': 'k'}), \
             mock.patch('wordfactory.providers._api_post', side_effect=ProviderError('usage_cap', 'HTTP 402: out of credits')):
            with self.assertRaisesRegex(RuntimeError, 'usage_cap'):
                core.run_preflight(self.run, 'generation')

    def test_transient_failure_only_warns(self):
        self.config(OPENAI)
        with mock.patch.dict(os.environ, {'WF_PREFLIGHT_TEST_KEY': 'k'}), \
             mock.patch('wordfactory.providers._api_post', side_effect=ProviderError('timeout', 'timed out')):
            self.assertEqual(core.run_preflight(self.run, 'generation'), 'warning')

    def test_missing_command_executable_is_a_configuration_failure(self):
        self.config({'type': 'command', 'model': 'x', 'command': [str(Path(self.tmp.name) / 'no-such-adapter')]})
        with self.assertRaisesRegex(RuntimeError, r'\(configuration\)'):
            core.run_preflight(self.run, 'generation')

    def test_can_be_disabled_per_run(self):
        self.config(OPENAI, resilience={'preflight': False})
        with mock.patch('wordfactory.providers.complete') as complete:
            self.assertEqual(core.run_preflight(self.run, 'generation'), 'skipped')
        complete.assert_not_called()

    def test_probe_timeout_is_capped(self):
        self.config({**OPENAI, 'timeout_seconds': 900}); seen = []
        def post(url, key, body, timeout):
            seen.append(timeout); return {'choices': [{'message': {'content': 'OK'}, 'finish_reason': 'stop'}]}
        with mock.patch.dict(os.environ, {'WF_PREFLIGHT_TEST_KEY': 'k'}), mock.patch('wordfactory.providers._api_post', side_effect=post):
            core.run_preflight(self.run, 'generation')
        self.assertEqual(seen, [60])


if __name__ == '__main__':
    unittest.main()
