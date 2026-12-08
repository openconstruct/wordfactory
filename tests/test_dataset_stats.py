import json
import tempfile
import unittest
from pathlib import Path

from wordfactory import core
from wordfactory.dataset_stats import analyze, run


class DatasetStatsTest(unittest.TestCase):
    def test_conversation_mean_is_not_assistant_turn_mean(self):
        records = [
            {'messages': [{'role': 'user', 'content': 'one'}, {'role': 'assistant', 'content': 'a' * 10}]},
            {'messages': [{'role': 'user', 'content': 'two'}, {'role': 'assistant', 'content': 'b' * 10},
                          {'role': 'user', 'content': 'follow up'}, {'role': 'assistant', 'content': 'c' * 30}]},
        ]
        targets = {'conversation_mean_assistant_length_chars': {'min': 14, 'max': 16},
                   'turn_distribution_percent': {'1': 50, '2': 50, '3-4': 0, '5-10': 0},
                   'turn_distribution_tolerance_pp': 0}
        report = analyze(records, targets)
        self.assertEqual(report['assistant_turn_length_chars']['mean'], 16.67)
        self.assertEqual(report['conversation_mean_assistant_length_chars']['mean'], 15)
        self.assertTrue(report['target_checks'][0]['within_target'])
        self.assertEqual(report['user_turn_distribution']['2']['count'], 1)

    def test_stats_command_writes_json_and_markdown_for_exports(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / 'project'
            core.init(root, 'Stats project')
            export = root / 'exports' / 'sample.jsonl'
            core.jsonl(export, [{'messages': [{'role': 'user', 'content': 'Hello'},
                                                {'role': 'assistant', 'content': 'A short answer.'}]}])
            report_dir = run(root)
            report = core.read_json(report_dir / 'stats.json')
            self.assertEqual(report['datasets'][0]['statistics']['records'], 1)
            self.assertTrue((report_dir / 'stats.md').is_file())
            self.assertIn('User-turn distribution', (report_dir / 'stats.md').read_text())

    def test_missing_tail_is_reviewed_even_when_main_buckets_use_two_point_tolerance(self):
        targets = {'turn_distribution_percent': {'1': 58, '2': 20, '3-4': 20, '5-10': 2},
                   'turn_distribution_tolerance_pp': {'default': 2, '5-10': 1}}
        report = analyze([{'messages': [{'role': 'user', 'content': 'one'},
                                        {'role': 'assistant', 'content': 'answer'}]}], targets)
        tail = next(item for item in report['target_checks'] if item['metric'] == 'turn_distribution_percent.5-10')
        self.assertFalse(tail['within_target'])


if __name__ == '__main__':
    unittest.main()
