import importlib.util
import unittest
from pathlib import Path

from wordfactory.dataset_stats import analyze, quality_findings


PLUGIN_PATH = Path(__file__).resolve().parent.parent / 'wordfactory' / 'validator_templates' / 'tool_sft.py'
spec = importlib.util.spec_from_file_location('tool_sft_plugin', PLUGIN_PATH)
tool_sft = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tool_sft)


def example(arguments=None, tool_name='Read', result='1 alpha'):
    if arguments is None:
        arguments = {'path': '/d/a.txt'}
    return {'messages': [
        {'role': 'user', 'content': 'Show me the first line.'},
        {'role': 'assistant', 'content': '', 'tool_calls': [
            {'id': 'call_1', 'type': 'function', 'function': {'name': tool_name, 'arguments': arguments}}
        ]},
        {'role': 'tool', 'tool_call_id': 'call_1', 'name': tool_name, 'content': result},
        {'role': 'assistant', 'content': 'The first line is alpha.'},
    ]}


class ToolSFTValidatorTest(unittest.TestCase):
    def test_valid_native_tool_call_and_matching_result(self):
        self.assertEqual(tool_sft.validate(example(), {}), [])

    def test_rejects_unknown_tool_json_string_arguments_and_unknown_keys(self):
        self.assertTrue(tool_sft.validate(example(tool_name='FileRead'), {}))
        self.assertTrue(tool_sft.validate(example(arguments='{"path":"/d/a.txt"}'), {}))
        self.assertTrue(tool_sft.validate(example(arguments={'path': '/d/a.txt', 'file_path': '/d/a.txt'}), {}))

    def test_requires_ordered_tool_results_and_no_injected_system_message(self):
        row = example()
        row['messages'][2]['tool_call_id'] = 'different'
        self.assertTrue(any('call order' in issue['message'] for issue in tool_sft.validate(row, {})))
        row = example(); row['messages'].insert(0, {'role': 'system', 'content': 'schemas'})
        self.assertTrue(any('system' in issue['message'] for issue in tool_sft.validate(row, {})))

    def test_reports_tool_depth_and_long_turn_mix_as_dataset_review(self):
        records = [example() for _ in range(4)]
        targets = {'tool_call_depth_4_5_percent': {'min': 25, 'max': 30},
                   'assistant_turn_length_bands_percent': {'800-3000': {'min': 15, 'max': 20}}}
        report = analyze(records, targets)
        self.assertEqual(report['tool_call_depth_distribution']['1']['count'], 4)
        findings = quality_findings(records, {'quality_targets': targets})
        self.assertEqual({item['rule'] for item in findings}, {'tool_call_depth_mix', 'assistant_turn_length_band'})


if __name__ == '__main__':
    unittest.main()
