"""Readable summaries for saved validation runs."""
from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path

from . import core


def validation_report(run, findings=None, dataset_findings=None, metadata=None):
    """Write or refresh a compact Markdown report beside a validation run."""
    run = Path(run)
    if metadata is None:
        metadata = core.read_json(run / 'input.json')
    if findings is None:
        findings = list(core.rows(run / 'findings.jsonl'))
    if dataset_findings is None:
        path = run / 'dataset_findings.json'
        dataset_findings = core.read_json(path) if path.exists() else []

    statuses = Counter(item.get('status', 'unknown') for item in findings)
    rule_counts = Counter()
    rule_examples = defaultdict(list)
    message_counts = Counter()
    message_examples = defaultdict(list)
    for item in findings:
        line = item.get('line', '?')
        for finding in item.get('findings', []):
            severity = finding.get('severity', 'unknown')
            rule = finding.get('rule', 'unknown')
            message = ' '.join(str(finding.get('message', '')).split())
            rule_counts[(severity, rule)] += 1
            message_counts[(severity, rule, message)] += 1
            if len(rule_examples[(severity, rule)]) < 5:
                rule_examples[(severity, rule)].append(line)
            if len(message_examples[(severity, rule, message)]) < 5:
                message_examples[(severity, rule, message)].append(line)

    total = len(findings)
    source = metadata.get('source', 'unknown')
    partial_stage = metadata.get('partial_stage')
    stage_text = 'All configured stages' if partial_stage is None else f'Partial stage: {partial_stage}'
    lines = [
        '# Validation report',
        '',
        f'- Run: `{run.name}`',
        f'- Source: `{source}`',
        f'- Records checked: {total:,}',
        f'- Scope: {stage_text}',
        '',
        '## Record results',
        '',
        '| Status | Records | Share |',
        '|---|---:|---:|',
    ]
    for status in ('pass', 'review', 'fail', 'unknown'):
        count = statuses.get(status, 0)
        if count:
            share = count / total * 100 if total else 0
            lines.append(f'| {status} | {count:,} | {share:.2f}% |')

    lines += ['', '## Findings by rule', '', '| Severity | Rule | Findings | Example source lines |', '|---|---|---:|---|']
    for (severity, rule), count in rule_counts.most_common():
        examples = ', '.join(map(str, rule_examples[(severity, rule)]))
        lines.append(f'| {severity} | `{rule}` | {count:,} | {examples} |')

    lines += ['', '## Common finding messages', '', '| Count | Severity | Rule | Message | Example lines |', '|---:|---|---|---|---|']
    for (severity, rule, message), count in message_counts.most_common(25):
        safe_message = message.replace('|', '\\|')
        examples = ', '.join(map(str, message_examples[(severity, rule, message)]))
        lines.append(f'| {count:,} | {severity} | `{rule}` | {safe_message} | {examples} |')

    lines += ['', '## Dataset-level findings', '']
    if dataset_findings:
        for finding in dataset_findings:
            severity = finding.get('severity', 'unknown')
            rule = finding.get('rule', 'unknown')
            message = ' '.join(str(finding.get('message', '')).split()).replace('|', '\\|')
            lines.append(f'- **{severity} · `{rule}`:** {message}')
    else:
        lines.append('- None.')

    lines += [
        '',
        '## Run files',
        '',
        f'- Per-record findings: `{run / "findings.jsonl"}`',
        f'- Dataset-level findings: `{run / "dataset_findings.json"}`',
        f'- Event log: `{run / "events.jsonl"}`',
        '',
        'This report is a summary of the saved validation results. It does not change the source data.',
    ]
    report = run / 'validation_report.md'
    core.write(report, '\n'.join(lines) + '\n')
    return report
