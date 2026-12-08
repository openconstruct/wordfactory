"""Random sample reports and line-aligned version diffs."""
import difflib, json, random
from pathlib import Path
from . import core

def sample(root,source,count=10,compare='auto'):
    source=Path(source).resolve()
    if type(count) is not int or count<1: raise ValueError('Sample size must be a positive integer')
    run=core.new_run(root,'sample')
    def op():
        source_hash=core.file_hash(source); rng=random.SystemRandom(); selected=[]; total=0
        for line,record in enumerate(core.rows(source),1):
            total=line
            if len(selected)<count: selected.append((line,record))
            else:
                replacement=rng.randrange(line)
                if replacement<count: selected[replacement]=(line,record)
        if not total: raise ValueError('Dataset is empty')
        if core.file_hash(source)!=source_hash: raise ValueError('Dataset changed during sampling')
        baseline_path=None; derivation=source.parent/'derivation.json'
        if compare=='auto':
            if source.name=='proposed.jsonl' and derivation.exists():
                info=core.read_json(derivation)
                if source_hash!=info['output_sha256']: raise ValueError('Proposed data changed since the recorded transformation; choose a comparison file explicitly')
                baseline_path=Path(info['source'])
                if not baseline_path.exists() or core.file_hash(baseline_path)!=info['source_sha256']: raise ValueError('Original data changed or is missing; choose a comparison file explicitly')
        elif compare is not None: baseline_path=Path(compare).resolve()
        baseline={}; comparison_hash=None
        if baseline_path:
            comparison_hash=core.file_hash(baseline_path); wanted={line for line,_ in selected}; baseline_count=0
            for line,record in enumerate(core.rows(baseline_path),1):
                baseline_count=line
                if line in wanted: baseline[line]=record
            if baseline_count!=total: raise ValueError('Versions have different record counts; line-by-line comparison is not reliable')
            if core.file_hash(baseline_path)!=comparison_hash: raise ValueError('Comparison dataset changed during sampling')
        parts=['# Random dataset sample',f'Selected {len(selected)} of {total} records from {source}.']
        if baseline_path: parts.append(f'Comparing records by line position against {baseline_path}. Verify that both files have the same record order.')
        for line,record in selected:
            current=json.dumps(record,ensure_ascii=False,indent=2,sort_keys=True)
            parts.extend([f'## Record {line}','```json',current,'```'])
            if baseline_path:
                before=json.dumps(baseline[line],ensure_ascii=False,indent=2,sort_keys=True)
                diff=list(difflib.unified_diff(before.splitlines(),current.splitlines(),fromfile='previous',tofile='current',lineterm=''))
                parts.extend(['### Changes','```diff', '\n'.join(diff) if diff else '(no changes)', '```'])
        core.write(run/'sample.md','\n\n'.join(parts)+'\n')
        core.dump(run/'sample.json',{'source':str(source),'source_sha256':source_hash,'comparison':str(baseline_path) if baseline_path else None,'comparison_sha256':comparison_hash,'selected_lines':[line for line,_ in selected]})
        core.event(run,'sample_created',source=str(source),sample_size=len(selected),records=total,comparison=str(baseline_path) if baseline_path else None)
        return run/'sample.md'
    return core.finish(run,'sample',op)
