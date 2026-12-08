"""Review-driven repair proposals, saved separately from original data."""
from __future__ import annotations
import hashlib, json, re
from collections import Counter
from pathlib import Path
from . import core
from .parsing import FormatError

def sha(path): return core.file_hash(path)

def parse_repair_response(text, public_fields):
    """Find a complete JSON object in a plain, fenced, or lightly wrapped answer."""
    decoder=json.JSONDecoder(); expected=set(public_fields); first_object=None
    for start,char in enumerate(text):
        if char!='{': continue
        try: result,_=decoder.raw_decode(text,start)
        except json.JSONDecodeError: continue
        if not isinstance(result,dict): continue
        if first_object is None: first_object=result
        if set(result)==expected:
            if any(not isinstance(k,str) or k.startswith('_') for k in result):
                return None,'Repair must not return internal fields'
            return result,None
    if first_object is None:
        return None,'Repair must contain one valid JSON object'
    result=first_object
    if any(not isinstance(k,str) or k.startswith('_') for k in result):
        return None,'Repair must return one JSON object with no internal fields'
    if set(result)!=expected:
        missing=sorted(expected-set(result)); extra=sorted(set(result)-expected)
        return None,f'Repair must preserve exactly the original public field names; missing={missing}, extra={extra}'
    return result,None

_STALL_MARKERS=('maximum steps reached','maximum number of steps','maximum steps for this agent','tools are disabled until next user input')

def _looks_like_agent_stall(text):
    value=(text or '').lower()
    return any(marker in value for marker in _STALL_MARKERS)

def _shape_problem(original,result):
    """Catch repairs that keep the keys but break the record's structure.

    A conversation must keep its turn count and role order, and every string
    field must stay a string. Content changes are the point of a repair;
    structural changes are not, and validation would not flag all of them.

    A repair that hands the record back untouched is a failure, not a success:
    it is recorded as complete but contains none of the work the findings asked
    for, and validation has no rule that notices.
    """
    if result==original: return 'Repair made no change; the findings must actually be fixed'
    for key,before in original.items():
        after=result.get(key)
        if isinstance(before,str) and not isinstance(after,str): return f'Field {key} must remain a string'
        if isinstance(before,list):
            if not isinstance(after,list): return f'Field {key} must remain a list'
            if all(isinstance(m,dict) and 'role' in m for m in before):
                if len(after)!=len(before): return f'{key} must keep all {len(before)} messages; received {len(after)}'
                roles_before=[m.get('role') for m in before]; roles_after=[m.get('role') if isinstance(m,dict) else None for m in after]
                if roles_before!=roles_after: return f'{key} must keep the original role order {roles_before}'
                for index,(m_before,m_after) in enumerate(zip(before,after)):
                    if isinstance(m_before.get('content'),str) and not (isinstance(m_after.get('content'),str) and m_after['content'].strip()):
                        return f'{key}[{index}].content must remain a nonempty string'
    return None

# Fenced code must come back exactly as it went in. Length repairs were deleting
# or paraphrasing code to hit the limit (found 2026-11-14 across every provider,
# 6% of records with code, and 43 Python blocks that stopped parsing). Only a
# code-syntax finding is a reason to touch code at all.
_CODE_RULES={'python_syntax','javascript_syntax'}
_FENCE=re.compile('`'*3+r'([^\n]*)\n(.*?)'+'`'*3,re.S)

def _code_blocks(text):
    return [(lang.strip().lower(),'\n'.join(line.rstrip() for line in body.strip().splitlines())) for lang,body in _FENCE.findall(text)]

def _code_problem(original,result,findings):
    """Return a problem string if a repair changed fenced code it was not asked to fix."""
    if any(isinstance(f,dict) and f.get('rule') in _CODE_RULES for f in findings or []): return None
    for key,before in original.items():
        after=result.get(key); pairs=[]
        if isinstance(before,str) and isinstance(after,str): pairs.append((key,before,after))
        elif isinstance(before,list) and isinstance(after,list) and len(before)==len(after):
            for index,(b,a) in enumerate(zip(before,after)):
                if isinstance(b,dict) and isinstance(a,dict) and isinstance(b.get('content'),str) and isinstance(a.get('content'),str):
                    pairs.append((f'{key}[{index}]',b['content'],a['content']))
        for label,b,a in pairs:
            if _code_blocks(b)!=_code_blocks(a):
                return (f'{label} changed its fenced code blocks. Return every fenced code block exactly as in the original, '
                        'character for character, and shorten only the prose around it.')
    return None

def finding_counts(validation):
    validation=Path(validation)
    findings_path=validation/'findings.jsonl'
    if not findings_path.is_file(): raise ValueError('Select a completed validation run')
    return Counter(item.get('status','unknown') for item in core.rows(findings_path))

def prepare(root,source,validation,include_review=True):
    root=Path(root); source=Path(source).resolve(); validation=Path(validation).resolve(); run=core.new_run(root,'repair')
    def op():
        meta=core.read_json(validation/'input.json')
        if not meta.get('findings_sha256') or sha(validation/'findings.jsonl')!=meta['findings_sha256']: raise ValueError('Validation findings changed or lack a digest; validate again')
        if meta.get('partial_stage') is not None: raise ValueError('Run all validation stages before preparing repairs')
        if sha(source)!=meta.get('sha256'): raise ValueError('Validation is stale: candidate data changed')
        if core.rules_digest(root)!=meta.get('rules_sha256'): raise ValueError('Validation is stale: project rules changed')
        review_file=source.parent/'agent_reviews.jsonl'
        if meta.get('agent_reviews_sha256') != (sha(review_file) if review_file.exists() else None): raise ValueError('Validation is stale: agent reviews changed')
        records=list(core.rows(source)); findings=list(core.rows(validation/'findings.jsonl'))
        if len(records)!=len(findings) or [x.get('line') for x in findings]!=list(range(1,len(records)+1)): raise ValueError('Validation does not match candidate records')
        assignment_file=source.parent/'original_assignments.jsonl'
        if not assignment_file.exists(): assignment_file=source.parent/'assignments.jsonl'
        source_assignments={x['id']:x for x in core.rows(assignment_file)} if assignment_file.exists() else {}
        wanted={'fail','review'} if include_review else {'fail'}; assignments=[]
        for index,(record,finding) in enumerate(zip(records,findings),1):
            if finding['status'] in wanted:
                original=source_assignments.get(record.get('_assignment_id'),{})
                assignments.append({'id':str(index),'line':index,'record':record,'findings':finding['findings'],'source':original.get('source')})
        if not assignments: raise ValueError('No records require repair')
        core.jsonl(run/'original.jsonl',records); core.jsonl(run/'assignments.jsonl',assignments)
        if assignment_file.exists(): core.jsonl(run/'original_assignments.jsonl',core.rows(assignment_file))
        generation_instructions=source.parent/'instructions.md'
        if generation_instructions.exists(): core.write(run/'instructions.md',generation_instructions.read_text(encoding='utf-8'))
        original_job=source.parent/'job.json'; provenance=core.read_json(original_job) if original_job.exists() else {'source':str(source),'source_provenance':{'kind':'local','dataset':str(source)},'source_sha256':sha(source)}
        provenance.update({'kind':'repair','derived_from':str(source),'original_sha256':sha(source),'validation':str(validation)})
        core.dump(run/'job.json',provenance)
        review_file=root/'review_instructions.md'
        core.write(run/'review_instructions.md',review_file.read_text(encoding='utf-8') if review_file.exists() else 'Assess whether chosen is preferable to rejected.\n')
        cfg=core.config(root); bans=list(cfg.get('banned',[])); ban_file=root/'banned.txt'
        if ban_file.exists(): bans += [line.strip() for line in ban_file.read_text(encoding='utf-8').splitlines() if line.strip() and not line.lstrip().startswith('#')]
        writing=(root/'instructions.md').read_text(encoding='utf-8')
        validators=cfg.get('validators',{}) if isinstance(cfg.get('validators'),dict) else {}
        max_chars=int(validators.get('max_chars') or 0)
        limit=''
        if max_chars:
            aim=int(max_chars*0.8)
            limit=('Length limit: the validator rejects any field or message content above %d characters. '
                   'Rewrite every affected field to at or under %d characters. '
                   'Writing straight to %d is too close and gets rejected when you overshoot.\n' % (max_chars,aim,max_chars))
        core.write(run/'repair_instructions.md', 'Repair only the issues in the findings. Preserve the example’s task, meaning, and valid fields. Return one complete JSON object with all public fields, without Markdown or commentary. Do not add internal fields.\n'+limit+'Writing instructions:\n'+writing+'\nGlobal bans: '+json.dumps(bans,ensure_ascii=False)+'\nAllowed exception phrases: '+json.dumps(cfg.get('ban_exceptions',[]),ensure_ascii=False)+'\n')
        core.event(run,'repair_prepared',source=str(source),records=len(records),targets=len(assignments),validation=str(validation))
        return run
    return core.finish(run,'repair_prepare',op)

def execute(root,run):
    run=Path(run); cfg=core.read_json(run/'config.json'); provider=cfg.get('roles',{}).get('generation',cfg['provider']); slots,_=core.agent_limits(cfg)
    with core.run_lock(run):
        job=core.read_json(run/'job.json')
        if job.get('kind')!='repair': raise ValueError('Select a repair run')
        source=Path(job['derived_from'])
        if not source.exists() or sha(source)!=job['original_sha256']: raise ValueError('Original data changed since repair preparation')
        records=list(core.rows(run/'original.jsonl')); assignments=list(core.rows(run/'assignments.jsonl')); saved=run/'repairs'; saved.mkdir(exist_ok=True)
        remaining=[a for a in assignments if not (saved/(a['id']+'.json')).exists()]
        instructions=(run/'repair_instructions.md').read_text(encoding='utf-8')
        def worker(a):
            public={k:v for k,v in a['record'].items() if not k.startswith('_')}
            prompt=(instructions+'\nThe JSON object must have exactly these top-level keys, with no others: '
                    +json.dumps(list(public),ensure_ascii=False)+'\nExample and findings:\n'
                    +json.dumps({'example':public,'validation_findings':a['findings'],'source':a['source']},ensure_ascii=False))
            def parse(response):
                result,problem=parse_repair_response(response,public)
                if problem:
                    if _looks_like_agent_stall(response):
                        raise FormatError('The answer was an agent status message, not the repaired example')
                    raise FormatError(problem)
                problem=_shape_problem(public,result) or _code_problem(public,result,a['findings'])
                if problem: raise FormatError(problem)
                return result
            return core.ask_parsed(provider,prompt,run,'repair-'+a['id'],parse,
                                   'The only valid top-level keys are '+json.dumps(list(public),ensure_ascii=False)+'. Return one complete JSON object.')
        def commit(a,result):
            metadata={k:v for k,v in a['record'].items() if k.startswith('_')}; metadata['_repair_model']=provider.get('model') or 'unknown'
            metadata['_affect_before']=core.affect_counts(a['record']); metadata['_affect_after']=core.affect_counts(result)
            core.dump(saved/(a['id']+'.json'),{'line':a['line'],'record':{**result,**metadata}})
        result=core.parallel_stage(run,'repair',provider,remaining,slots,worker,commit)
        if provider.get('type','manual')=='manual': return result
        for a in assignments:
            part=core.read_json(saved/(a['id']+'.json'))
            if part.get('line')!=a['line']: raise ValueError('Repair checkpoint does not match assignment')
            records[a['line']-1]=part['record']
        output=run/'proposed.jsonl'; core.jsonl(output,records)
        core.dump(run/'derivation.json',{'source':str(source),'source_sha256':job['original_sha256'],'output_sha256':sha(output)})
        core.event(run,'repair_proposals_ready',output=str(output),repaired=len(assignments),records=len(records))
        # Validate the proposals immediately: a repair that is not re-validated is
        # an unverified claim, and "complete but not data" only shows up here.
        validated=None
        try:
            validated=Path(core.validate(root,output))
            counts=Counter(item.get('status','unknown') for item in core.rows(validated/'findings.jsonl'))
            core.event(run,'repair_validated',validation=str(validated),counts=dict(counts))
        except Exception as problem:
            core.event(run,'repair_validation_failed',error=str(problem))
            return 'Repair proposals ready: %s (validation failed: %s)'%(output,problem)
        return 'Repair proposals ready: %s (validated %s -> %s)'%(output,validated,dict(counts))
