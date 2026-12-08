# Wordfactory contributor guide

Preserve user projects and outputs. Keep stages independent and deterministic where practical. Never log credentials. Do not run generated code on the host as a validation step. Maintain provenance and original artifacts, and use atomic writes for results.

## Custom project validators

Add a trusted Python file under the project `validators/` folder. Export `validate(record, config)`, returning an iterable of dictionaries with `severity` (`fail`, `warning`, or `review`) and `message`; an optional `rule` can identify a more specific check. Dataset-wide rules can additionally export `validate_dataset(records, config)` with the same finding format. Select plugins through the configured `plugins` validation stage so per-record and corpus rules share one run, provenance digest, and export gate. Do not mutate records or execute their contents. Example:

```python
def validate(record, config):
    if 'very' in record.get('chosen', '').lower().split():
        return [{'severity': 'review', 'message': 'Check intensifier in chosen.'}]
    return []
```

Run `python -m unittest discover -s tests` before submitting changes. Fake provider calls and use disposable directories in tests.

## Agent filesystem tools

Use the vendored Domicile filesystem implementations under `wordfactory/_domicile/`; do not add provider-native shell, browser, plugin, or nested-agent tools. Keep role phases fail-closed (`none`, `readonly`, `write`, `sandbox`) and scope normal reads/writes to a unique per-assignment workspace. The system-Python install must not gain mandatory third-party dependencies. Add regression coverage for path confinement and each bundled provider's tool allowlist when changing this boundary.
