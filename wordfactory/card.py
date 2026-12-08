"""Generate a standalone dataset card from a packed JSONL and manifest."""
import collections, hashlib, json
from pathlib import Path
from . import core

def generate(root,source):
    root=Path(root); source=Path(source); run=core.new_run(root,'dataset_card')
    def op():
        manifest_file=source.with_suffix('.manifest.json')
        if not manifest_file.exists(): raise ValueError('No Wordfactory manifest found next to dataset')
        meta=core.read_json(manifest_file); count=0; chars=0; roles=collections.Counter()
        if not meta.get('output_sha256') or core.file_hash(source)!=meta['output_sha256']: raise ValueError('Dataset does not match a recorded export hash')
        for record in core.rows(source):
            count+=1; chars+=len(json.dumps(record,ensure_ascii=False))
            for message in record.get('messages',[]):
                if isinstance(message,dict) and isinstance(message.get('role'),str): roles[message['role']]+=1
        if count!=meta.get('records'): raise ValueError('Dataset count differs from manifest; reconcile before generating a card')
        cfg=core.config(root); original_card=source.with_suffix('.card.md')
        text=(f"# {cfg['name']}\n\n## Dataset overview\n\n- Records: {count}\n- Source: {meta.get('source_dataset','unknown')}\n"
              f"- Source SHA-256: {meta.get('source_sha256') or 'not recorded'}\n- Model: {meta.get('model','unknown')}\n"
              f"- Approximate tokens (characters / 4): {chars//4}\n- Message roles: {json.dumps(dict(roles))}\n"
              f"- Validation run: {meta.get('validation_run','unknown')}\n\n"
              '## Intended use and limitations\n\nAdd human-reviewed purpose, source licensing, biases, and evaluation results.\n')
        if original_card.exists(): text+='\n## Original export card\n\nThe card created at export is available alongside the dataset.\n'
        core.write(run/'dataset_card.md',text); core.event(run,'card_created',dataset=str(source.resolve()),records=count); return run/'dataset_card.md'
    return core.finish(run,'dataset_card',op)
