"""Wordfactory's local, inspectable project and stage engine."""
from __future__ import annotations
import ast, collections, concurrent.futures, contextlib, contextvars, datetime, hashlib, importlib.util, json, os, random, re, shutil, subprocess, tempfile, threading, time, urllib.request, uuid, warnings
from pathlib import Path

_CURRENT_SEQUENCE = contextvars.ContextVar('wordfactory_current_sequence', default=None)
_CURRENT_ROLE = contextvars.ContextVar('wordfactory_current_role', default=None)

@contextlib.contextmanager
def provider_role(role):
    token=_CURRENT_ROLE.set(role)
    try: yield
    finally: _CURRENT_ROLE.reset(token)

def current_sequence(): return _CURRENT_SEQUENCE.get()

# Set by an interface (the TUI stop key) to stop the running stage gracefully: no new
# work is submitted, in-flight requests finish and are saved, the run pauses for resume.
STOP_REQUESTED=threading.Event()

def provider_label(provider):
    """Short human label for a provider dict, e.g. 'openai · mercury-3 @ api.inceptionlabs.ai'."""
    if not isinstance(provider,dict) or not provider: return 'not set'
    label=f"{provider.get('type','?')} · {provider.get('model') or '?'}"
    base=provider.get('base_url')
    if base:
        host=base.split('://',1)[-1].split('/',1)[0]
        label+=f' @ {host}'
    return label

def run_providers(run):
    """Providers a run will actually call, per role, from the run's own config snapshot."""
    path=Path(run)/'config.json'
    if not path.is_file(): return {}
    cfg=read_json(path); roles=cfg.get('roles') or {}; fallback=cfg.get('provider') or {}
    return {role:(roles.get(role) or fallback) for role in ('coordinator','generation','validation')}

DEFAULT = {"name":"Wordfactory project", "type":"dpo", "model":"unknown", "source":"", "writer_context":"facts_only", "instructions":"Create high-quality preference pairs.", "banned":[], "near_duplicates":{"enabled":False}, "validators":{"required":True,"duplicates":True,"banned":True,"min_chars":0,"max_chars":0}, "fields":["prompt","chosen","rejected"], "agents":{"max_agents":4}, "provider":{"type":"manual","model":"", "command":[], "base_url":"", "key_env":"OPENAI_API_KEY"}}

def stamp(): return datetime.datetime.now(datetime.timezone.utc).isoformat()
def file_hash(path):
    with Path(path).open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def write(path, data):
    path=Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp=tempfile.mkstemp(dir=path.parent, prefix='.wordfactory-')
    try:
        with os.fdopen(fd,'w',encoding='utf-8') as f:
            f.write(data); f.flush(); os.fsync(f.fileno())
        os.replace(tmp,path)
    finally:
        if os.path.exists(tmp): os.unlink(tmp)
def dump(path, obj): write(path,json.dumps(obj,ensure_ascii=False,indent=2)+'\n')
def read_json(path): return json.loads(Path(path).read_text(encoding='utf-8'))
def rows(path):
    with Path(path).open(encoding='utf-8') as f:
        for n,line in enumerate(f,1):
            if line.strip():
                try: obj=json.loads(line)
                except json.JSONDecodeError as e: raise ValueError(f'{path}:{n}: {e.msg}') from e
                if not isinstance(obj,dict): raise ValueError(f'{path}:{n}: expected an object')
                yield obj
def jsonl(path, values):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(dir=path.parent,prefix='.wordfactory-')
    try:
        with os.fdopen(fd,'w',encoding='utf-8') as out:
            for value in values: out.write(json.dumps(value,ensure_ascii=False,allow_nan=False)+'\n')
            out.flush(); os.fsync(out.fileno())
        os.replace(tmp,path)
    finally:
        if os.path.exists(tmp): os.unlink(tmp)
def init(root,name):
    root=Path(root); root.mkdir(parents=True,exist_ok=True)
    if (root/'project.json').exists(): raise ValueError('Project already exists')
    for d in ('sources','finished','runs','exports','validators'): (root/d).mkdir(exist_ok=True)
    from .validator_templates import __path__ as validator_template_paths
    shutil.copyfile(Path(next(iter(validator_template_paths)))/'near_duplicates.py',root/'validators'/'near_duplicates.py')
    (root/'finished'/'metadata').mkdir(exist_ok=True)
    (root/'metadata'/'assemblies').mkdir(parents=True,exist_ok=True)
    cfg=json.loads(json.dumps(DEFAULT)); cfg['name']=name; dump(root/'project.json',cfg)
    write(root/'banned.txt','# One literal word or phrase per line; case insensitive.\n')
    from .presets import install
    dump(root/'config.json',install({'agents':{'max_agents':4},'roles':{'coordinator':{'mode':'chat','tools':'readonly','max_tool_rounds':24,'provider':{'type':'manual','model':''}},'generation':{'tools':'readonly','max_tool_rounds':24,'provider':{'type':'manual','model':''}},'validation':{'tools':'readonly','max_tool_rounds':24,'provider':{'type':'manual','model':''}}}}))
    write(root/'coordinator_instructions.md','Create a concise work plan for each assignment. Do not generate examples.\n')
    write(root/'extraction_instructions.md','Extract the objective facts needed to create the requested example. Preserve names, dates, quantities, relationships, and constraints. Summarize in neutral wording. Do not copy source sentences or include irrelevant phrasing. Return only JSONL with id and a nonempty facts array of concise strings.\n')
    write(root/'instructions.md',cfg['instructions']+'\n')
    write(root/'review_instructions.md','Assess whether the chosen answer is preferable to the rejected answer, using the supplied source and rubric. Report concrete issues.\n')
    return root

def config(root):
    root=Path(root); cfg=read_json(root/'project.json'); path=root/'config.json'
    if path.exists():
        settings=read_json(path)
        if 'agents' in settings: cfg['agents']=settings['agents']
        if 'resilience' in settings: cfg['resilience']=settings['resilience']
        if 'roles' in settings:
            cfg['roles']={name:entry.get('provider',entry) for name,entry in settings['roles'].items()}
            cfg['role_modes']={name:entry.get('mode','chat') for name,entry in settings['roles'].items()}
            cfg['role_tools']={name:{'phase':entry.get('tools','readonly'),'max_tool_rounds':entry.get('max_tool_rounds',24)} for name,entry in settings['roles'].items()}
    return cfg
def safe_error(exc, provider=None):
    value=str(exc)[:1000]
    key_name=(provider or {}).get('key_env','OPENAI_API_KEY')
    secret=os.environ.get(key_name,'')
    if secret: value=value.replace(secret,'[redacted]')
    value=re.sub(r'(?i)(bearer\s+)[^\s]+',r'\1[redacted]',value)
    return value

def event(run,kind,**kwargs):
    run=Path(run); run.mkdir(parents=True,exist_ok=True)
    with (run/'events.jsonl').open('a',encoding='utf-8') as f:
        f.write(json.dumps({'time':stamp(),'event':kind,**kwargs},ensure_ascii=False)+'\n'); f.flush(); os.fsync(f.fileno())
def new_run(root,stage):
    run=Path(root)/'runs'/(datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-'+uuid.uuid4().hex[:8]); run.mkdir(parents=True)
    dump(run/'config.json',config(root)); event(run,'start',stage=stage); return run

def finish(run, stage, fn):
    try:
        result=fn(); event(run,'complete',stage=stage); return result
    except BaseException as e:
        event(run,'error',stage=stage,error=f'{type(e).__name__}: {e}'); raise

def install_presets(root):
    from .presets import install
    root=Path(root); path=root/'config.json'
    with run_lock(root):
        settings=read_json(path) if path.exists() else {}; install(settings); dump(path,settings)
    return 'Starter profiles added; existing entries were preserved.'

def select_profile(root,name,run=None):
    root=Path(root).resolve(); path=root/'config.json'; settings=read_json(path); profiles=settings.get('profiles',{}); providers=settings.get('providers',{})
    profile=profiles.get(name)
    if not isinstance(profile,dict) or set(profile)!={'coordinator','generation','validation'}: raise ValueError('Profile must specify all three roles')
    if any(not isinstance(providers.get(provider),dict) or not isinstance(providers[provider].get('type'),str) for provider in profile.values()): raise ValueError('Profile references an invalid provider')
    if run is None:
        with run_lock(root):
            settings=read_json(path); roles=settings.setdefault('roles',{})
            for role,selected in profile.items(): roles.setdefault(role,{})['provider']=providers[selected]
            dump(path,settings)
        return 'Profile selected for new runs: '+name
    run=Path(run).resolve()
    if not run.is_relative_to((root/'runs').resolve()) or not (run/'assignments.jsonl').is_file(): raise ValueError('Select a generation run belonging to this project')
    with run_lock(run):
        cfg=read_json(run/'config.json'); previous={role:{'type':cfg.get('roles',{}).get(role,{}).get('type'),'model':cfg.get('roles',{}).get(role,{}).get('model')} for role in profile}
        for role,selected in profile.items(): cfg.setdefault('roles',{})[role]=providers[selected]
        dump(run/'config.json',cfg); event(run,'profile_switched',profile=name,previous=previous,roles={role:{'type':providers[selected].get('type'),'model':providers[selected].get('model')} for role,selected in profile.items()})
    return 'Profile selected for this run: '+name

def provider_options(root):
    settings_path=Path(root)/'config.json'; settings=read_json(settings_path) if settings_path.exists() else {}; found={}
    for name,provider in settings.get('providers',{}).items():
        if isinstance(name,str) and isinstance(provider,dict): found[name]=provider
    for role,entry in settings.get('roles',{}).items():
        if isinstance(entry,dict):
            provider=entry.get('provider',entry)
            if isinstance(provider,dict): found.setdefault('role:'+role,provider)
    return found

def switch_provider(root,run,role,name):
    root=Path(root).resolve(); run=Path(run).resolve()
    if not run.is_relative_to((root/'runs').resolve()) or not (run/'assignments.jsonl').is_file(): raise ValueError('Select a generation run belonging to this project')
    if role not in ('coordinator','generation','validation'): raise ValueError('Unknown role')
    options=provider_options(root)
    if name not in options: raise ValueError('Unknown configured provider: '+name)
    provider=options[name]
    if not isinstance(provider.get('type'),str): raise ValueError('Provider needs a type')
    with run_lock(run):
        cfg=read_json(run/'config.json'); old=cfg.get('roles',{}).get(role,cfg.get('provider',{})); cfg.setdefault('roles',{})[role]=provider
        followers=[]
        if role=='generation' and cfg['roles'].get('validation')==old and old: cfg['roles']['validation']=provider; followers.append('validation')
        dump(run/'config.json',cfg)
        event(run,'provider_switched',role=role,selection=name,previous_type=old.get('type'),previous_model=old.get('model'),new_type=provider.get('type'),new_model=provider.get('model'))
    if followers: return f'{role.title()} and {", ".join(followers)} providers set to {name}. Resume the same stage after reconciling any uncertain request.'
    return f'{role.title()} provider set to {name}. Resume the same stage after reconciling any uncertain request.'

def run_status(run):
    run=Path(run); events=list(rows(run/'events.jsonl')) if (run/'events.jsonl').is_file() else []; counts=collections.Counter(); totals=collections.Counter(); last=None
    for entry in events:
        last=entry
        if entry.get('event')=='assignment_complete':
            role=entry.get('role','unknown'); counts[role]+=1
            totals['estimated_input_tokens']+=entry.get('estimated_input_tokens',0); totals['estimated_output_tokens']+=entry.get('estimated_output_tokens',0)
        elif entry.get('event')=='compaction_chunk':
            totals['estimated_input_tokens']+=entry.get('input_chars',0)//4; totals['estimated_output_tokens']+=entry.get('output_chars',0)//4
    # Progress: an assignment is unresolved when its latest outcome is a failure.
    outcome={}; reasons=collections.Counter(); retries=0
    for entry in events:
        kind=entry.get('event')
        if kind in ('assignment_complete','assignment_failed'):
            outcome[(entry.get('role'),entry.get('assignment'))]=kind
            if kind=='assignment_failed': reasons[entry.get('reason','unknown')]+=1
    for sequence_events in (run/'attempts').glob('*/sequences/*/events.jsonl') if (run/'attempts').is_dir() else ():
        try: retries+=sum(1 for e in rows(sequence_events) if e.get('event')=='retry')
        except (OSError,ValueError): pass
    unresolved=sorted({a for (role,a),kind in outcome.items() if kind=='assignment_failed'})
    try:
        with run_lock(run): state='idle'
    except ValueError: state='running'
    except OSError: state='unknown'
    if state=='idle' and last:
        state={'stage_complete':'stage complete','repair_proposals_ready':'complete','paused':'paused','complete':'complete','error':'stopped with an error'}.get(last.get('event'),'idle')
    progress={'state':state,'unresolved_failures':len(unresolved),'unresolved_sample':unresolved[:20],'failures_by_reason':dict(reasons),'automatic_retries':retries}
    job=read_json(run/'job.json') if (run/'job.json').is_file() else {}
    if job.get('kind')=='repair' and (run/'assignments.jsonl').is_file():
        with (run/'assignments.jsonl').open('rb') as f: total=sum(1 for line in f if line.strip())
        done=sum(1 for _ in (run/'repairs').glob('*.json')) if (run/'repairs').is_dir() else 0
        progress.update({'total':total,'done':done,'pending':total-done,'percent':round(100*done/total,1) if total else 100.0,
                         'checkpoints':str(run/'repairs'),'proposals':str(run/'proposed.jsonl') if (run/'proposed.jsonl').exists() else None})
        summary=f'Repair {state}: {done:,}/{total:,} done ({progress["percent"]}%), {total-done:,} pending, {len(unresolved)} failed and awaiting retry.'
    else:
        summary=f'Run {state}: {sum(counts.values()):,} completed calls, {len(unresolved)} failed and awaiting retry.'
    return {'summary':summary,'progress':progress,'run':str(run),'completed_sequences_by_role':dict(counts),'estimated_tokens':dict(totals),'last_event':last,'note':'Character/4 estimates cover recorded successful calls only; failed calls and provider-side overhead are not included.'}

def import_source(root, source):
    root=Path(root); run=new_run(root,'import')
    def op():
        p=Path(source); data=list(rows(p)); target=root/'sources'/(p.stem+'-'+uuid.uuid4().hex[:8]+'.jsonl'); jsonl(target,data)
        digest=file_hash(target); dump(target.with_suffix('.source.json'),{'kind':'local','dataset':str(p.resolve()),'sha256':digest,'records':len(data)})
        event(run,'import',source=str(p.resolve()),output=str(target),records=len(data),sha256=digest); return target
    return finish(run,'import',op)

def import_hf(root, name, split='train', subset=None):
    try: from datasets import load_dataset
    except ImportError as e: raise ValueError('Install the optional datasets package: pip install wordfactory[huggingface]') from e
    run=new_run(root,'import_hf'); root=Path(root)
    def op():
        ds=load_dataset(name,subset,split=split); target=root/'sources'/('hf-'+uuid.uuid4().hex[:8]+'.jsonl'); jsonl(target,ds)
        dump(target.with_suffix('.source.json'),{'kind':'huggingface','dataset':name,'subset':subset,'split':split,'sha256':file_hash(target),'records':len(ds)})
        event(run,'import',dataset=name,subset=subset,split=split,records=len(ds),output=str(target)); return target
    return finish(run,'import_hf',op)

def allocate_mix(data,mix):
    if not isinstance(mix,dict): raise ValueError('mix must be an object')
    field=mix.get('field'); total=mix.get('total'); weights=mix.get('weights'); seed=mix.get('seed',0)
    if not isinstance(field,str) or not field or type(total) is not int or total<1 or not isinstance(weights,dict) or not weights: raise ValueError('mix needs a field, positive integer total and category weights')
    if any(not isinstance(k,str) or not isinstance(v,(int,float)) or isinstance(v,bool) or not 0<=v< float('inf') for k,v in weights.items()) or sum(weights.values())<=0: raise ValueError('Mix weights must be finite, non-negative and not all zero')
    categories={category:[] for category,weight in weights.items() if weight>0}
    for index,row in enumerate(data):
        if isinstance(row.get(field),str) and row[field] in categories: categories[row[field]].append(index)
    missing=[key for key,values in categories.items() if not values]
    if missing: raise ValueError('No source rows for mix categories: '+', '.join(missing))
    total_weight=sum(weights.values()); raw={k:total*v/total_weight for k,v in weights.items()}; quotas={k:int(v) for k,v in raw.items()}
    for k in sorted(weights,key=lambda key:(-(raw[key]-quotas[key]),key))[:total-sum(quotas.values())]: quotas[k]+=1
    rng=random.Random(seed); allocated=collections.Counter()
    for category,quota in quotas.items():
        if quota==0: continue
        indices=categories[category][:]; rng.shuffle(indices)
        for i in range(quota): allocated[indices[i%len(indices)]]+=1
    return allocated,quotas

def prepare(root,source,count=1):
    root=Path(root); cfg=config(root); run=new_run(root,'generate'); source=Path(source); data=list(rows(source)); count=int(count)
    if count<1: raise ValueError('count must be at least 1')
    if not data: raise ValueError('Source contains no records')
    mix=cfg.get('mix'); quotas=None
    if mix:
        allocated,quotas=allocate_mix(data,mix); assignments=[{'id':str(uuid.uuid4()),'source_index':i+1,'source':data[i],'count':amount} for i,amount in sorted(allocated.items())]
    else: assignments=[{'id':str(uuid.uuid4()),'source_index':i+1,'source':row,'count':count} for i,row in enumerate(data)]
    jsonl(run/'assignments.jsonl',assignments)
    instructions=(root/'instructions.md').read_text(encoding='utf-8')
    contract=('Return JSONL, one object per example, with fields '+', '.join(cfg['fields'])+'. Add _assignment_id matching the assignment id. '
              'Do not wrap JSONL in Markdown. Return only completed records.\n')
    bans=list(cfg.get('banned',[])); ban_file=root/'banned.txt'
    if ban_file.exists(): bans += [line.strip() for line in ban_file.read_text(encoding='utf-8').splitlines() if line.strip() and not line.lstrip().startswith('#')]
    if bans: contract+='Avoid these banned words and phrases in generated text: '+json.dumps(bans,ensure_ascii=False)+'\n'
    if cfg.get('ban_exceptions'): contract+='Allowed exception phrases: '+json.dumps(cfg['ban_exceptions'],ensure_ascii=False)+'\n'
    write(run/'instructions.md',instructions+'\n\n'+contract)
    coord_file=root/'coordinator_instructions.md'
    write(run/'coordinator_instructions.md',coord_file.read_text(encoding='utf-8') if coord_file.exists() else 'Create a concise plan for each assignment.\n')
    review_file=root/'review_instructions.md'
    write(run/'review_instructions.md',review_file.read_text(encoding='utf-8') if review_file.exists() else 'Assess whether chosen is preferable to rejected. Report concrete issues.\n')
    extraction_file=root/'extraction_instructions.md'
    write(run/'extraction_instructions.md',extraction_file.read_text(encoding='utf-8') if extraction_file.exists() else 'Extract objective facts and summarize them. Return JSONL with id and facts.\n')
    source_info=read_json(source.with_suffix('.source.json')) if source.with_suffix('.source.json').exists() else {'kind':'local','dataset':str(source.resolve())}
    source_hash=file_hash(source)
    if source_info.get('sha256') and source_info['sha256']!=source_hash: raise ValueError('Imported source changed since import; reimport it')
    dump(run/'job.json',{'version':1,'type':cfg['type'],'source':str(source.resolve()),'source_provenance':source_info,'source_sha256':source_hash,'model':cfg['provider'].get('model') or cfg['model'],'writer_context':cfg.get('writer_context','source'),'created':stamp(),'count_per_assignment':None if mix else count,'mix_quotas':quotas})
    event(run,'prepared',assignments=len(assignments),mix_quotas=quotas,source=str(source),estimated_input_tokens=sum(len(json.dumps(a,ensure_ascii=False)) for a in assignments)//4)
    return run

def agent_limits(cfg):
    agents=cfg.get('agents', {})
    maximum=agents.get('max_agents',4)
    if type(maximum) is not int or maximum < 1: raise ValueError('agents.max_agents must be a positive integer')
    generation=agents.get('generation',(maximum+1)//2); validation=agents.get('validation',max(1,maximum//2))
    if type(generation) is not int or type(validation) is not int or min(generation,validation)<1 or (maximum>1 and generation+validation>maximum) or max(generation,validation)>maximum:
        raise ValueError('Generation and validation slots must be positive integers whose sum is at most max_agents')
    return generation,validation

@contextlib.contextmanager
def run_lock(run):
    import fcntl
    with (Path(run)/'.lock').open('a') as f:
        try: fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError as e: raise ValueError('This run is already executing') from e
        try: yield
        finally: fcntl.flock(f,fcntl.LOCK_UN)

def call_provider(provider,prompt,run,assignment):
    from .providers import complete
    path=Path(run)/'config.json'; settings=read_json(path) if path.is_file() else {}
    role=_CURRENT_ROLE.get()
    tool_settings=settings.get('role_tools',{}).get(role) if role else None
    return complete(provider,prompt,run,assignment,tool_settings=tool_settings,sequence=_CURRENT_SEQUENCE.get())

def ask_parsed(provider,prompt,run,assignment,parse,contract=''):
    """Call the provider and parse its answer; on a format problem, re-ask once.

    The correction quotes the parse error and the previous answer, which fixes
    most fence, prose, and missing-field slips at the cost of one extra call.
    Both raw responses are kept in the sequence folder for inspection. Returns
    (parsed, input_chars, output_chars); raises FormatError if both fail.
    """
    from .parsing import FormatError
    response=call_provider(provider,prompt,run,assignment); input_chars=len(prompt); output_chars=len(response)
    try: return parse(response),input_chars,output_chars
    except FormatError as first:
        problem=str(first)
    sequence=current_sequence()
    if sequence: write(Path(sequence)/'response.txt',response)
    correction=(prompt+'\n\nFORMAT CORRECTION REQUIRED. Your previous answer could not be used: '+problem+'\n'
                +(contract+'\n' if contract else '')
                +'Return only the corrected complete output, with no Markdown fences or commentary. Previous answer (may be truncated):\n'
                +response[:12000])
    retry=call_provider(provider,correction,run,assignment+'-format-retry')
    input_chars+=len(correction); output_chars+=len(retry)
    try: return parse(retry),input_chars,output_chars
    except FormatError as second:
        if sequence: write(Path(sequence)/'response_retry.txt',retry)
        raise FormatError(f'{second} (after one format correction)') from second

def _facts_only(cfg,run):
    job_path=Path(run)/'job.json'
    job=read_json(job_path) if job_path.exists() else {}
    return cfg.get('writer_context',job.get('writer_context','source'))=='facts_only'

def _verified_extractions(run,assignments):
    run=Path(run); output=run/'extractions.jsonl'; metadata=run/'extraction.json'; input_meta=run/'extraction_input.json'
    if not output.is_file() or not metadata.is_file() or not input_meta.is_file():
        raise ValueError('Facts-only generation requires a completed extraction stage; run `wordfactory extract PROJECT RUN` first')
    info=read_json(metadata); input_info=read_json(input_meta)
    if input_info.get('assignments_sha256')!=file_hash(run/'assignments.jsonl'):
        raise ValueError('Extraction is stale: assignments changed; rerun extraction')
    if info.get('extraction_sha256')!=file_hash(output): raise ValueError('Extraction artifact changed; rerun extraction')
    if info.get('assignments_sha256')!=input_info.get('assignments_sha256') or not info.get('complete'):
        raise ValueError('Extraction is incomplete or stale; rerun extraction')
    values=list(rows(output)); expected={item['id'] for item in assignments}; found={item.get('id') for item in values}
    if len(values)!=len(found) or found!=expected: raise ValueError('Extraction artifact must contain exactly one result per assignment')
    result={item['id']:item for item in values}
    for item in result.values():
        if not isinstance(item.get('facts'),list) or not item['facts'] or any(not isinstance(fact,str) or not fact.strip() for fact in item['facts']):
            raise ValueError('Extraction facts must be a nonempty list of strings')
    return result

def _extract_locked(root,run):
    root=Path(root).resolve(); run=Path(run).resolve()
    if not run.is_relative_to((root/'runs').resolve()): raise ValueError('Select a generation run belonging to this project')
    cfg=read_json(run/'config.json')
    if not _facts_only(cfg,run): return 'This project uses source context; no extraction stage is configured.'
    assignments=list(rows(run/'assignments.jsonl'))
    if not assignments: raise ValueError('Generation run contains no assignments')
    assignment_hash=file_hash(run/'assignments.jsonl'); input_meta=run/'extraction_input.json'
    if input_meta.exists() and read_json(input_meta).get('assignments_sha256')!=assignment_hash:
        raise ValueError('Assignments changed after extraction started; prepare a new generation run')
    dump(input_meta,{'assignments_sha256':assignment_hash,'source_sha256':read_json(run/'job.json').get('source_sha256')})
    output=run/'extractions.jsonl'; existing=list(rows(output)) if output.exists() else []
    expected={item['id'] for item in assignments}; present={item.get('id') for item in existing}
    if len(existing)!=len(present) or not present<=expected: raise ValueError('Existing extraction results conflict with assignments')
    for item in existing:
        if not isinstance(item.get('facts'),list) or not item['facts'] or any(not isinstance(fact,str) or not fact.strip() for fact in item['facts']): raise ValueError('Existing extraction artifact is malformed')
    if present==expected:
        if not (run/'extraction.json').exists():
            provider=cfg.get('roles',{}).get('coordinator',cfg.get('provider',{}))
            dump(run/'extraction.json',{'complete':True,'assignments_sha256':assignment_hash,'extraction_sha256':file_hash(output),'source_sha256':read_json(run/'job.json').get('source_sha256'),'model':provider.get('model') or 'unknown','completed':stamp(),'recovered_after_interruption':True})
        _verified_extractions(run,assignments); return 'Extraction already complete.'
    provider=cfg.get('roles',{}).get('coordinator',cfg.get('provider',{})); batch_size=provider.get('extraction_batch_size',10)
    if type(batch_size) is not int or batch_size<1: raise ValueError('Coordinator extraction_batch_size must be a positive integer')
    done=present; pending=[item for item in assignments if item['id'] not in done]
    batches=[{'id':str(i//batch_size+1),'assignments':pending[i:i+batch_size]} for i in range(0,len(pending),batch_size)]
    instruction_path=run/'extraction_instructions.md'
    if not instruction_path.exists(): write(instruction_path,'Extract objective facts needed for generation. Return JSONL objects with id and nonempty facts array. Do not write examples.\n')
    instructions=instruction_path.read_text(encoding='utf-8')
    def worker(batch):
        from .parsing import FormatError, records
        prompt=(instructions+'\nFor each source, return one object with its id and a facts array. Preserve names, dates, quantities, relationships, and constraints. Summarize; do not quote source text. Do not add other fields.\nAssignments: '
                +json.dumps(batch['assignments'],ensure_ascii=False))
        index_by_id={source['id']:source['source_index'] for source in batch['assignments']}
        def parse(response):
            results=[]
            for item in records(response,required=('id','facts'),id_field='id',expected_ids=index_by_id,what='extraction'):
                if not isinstance(item['facts'],list) or not item['facts'] or any(not isinstance(fact,str) or not fact.strip() for fact in item['facts']):
                    raise FormatError(f'Extraction {item["id"]} needs a nonempty facts array of strings')
                results.append({'id':item['id'],'source_index':index_by_id[item['id']],'facts':item['facts']})
            return results
        return ask_parsed(provider,prompt,run,'extract-'+batch['id'],parse,
                          'Return JSONL: one {"id": ..., "facts": [...]} object per assignment id.')
    def commit(batch,result):
        existing.extend(result); by_id={item['id']:item for item in existing}
        jsonl(output,(by_id[item['id']] for item in assignments if item['id'] in by_id))
    result=parallel_stage(run,'coordinator',provider,batches,1,worker,commit)
    values=list(rows(output)) if output.exists() else []
    if len(values)==len(assignments):
        dump(run/'extraction.json',{'complete':True,'assignments_sha256':assignment_hash,'extraction_sha256':file_hash(output),'source_sha256':read_json(run/'job.json').get('source_sha256'),'model':provider.get('model') or 'unknown','completed':stamp()})
        event(run,'extraction_complete',assignments=len(values),model=provider.get('model') or 'unknown')
    return result

def extract(root,run):
    root=Path(root).resolve(); run=Path(run).resolve()
    if not run.is_relative_to((root/'runs').resolve()): raise ValueError('Select a generation run belonging to this project')
    with run_lock(run):
        return _extract_locked(root,run)

FATAL_CATEGORIES={'usage_cap','authentication','configuration','disk'}
RETRYABLE_CATEGORIES={'incomplete','timeout','provider_error','rate_limit','format','error'}
_DISK_ERRNOS={28,122,30}  # ENOSPC, EDQUOT, EROFS

def failure_category(exc):
    """Map a worker exception to a policy category.

    ProviderError carries its own category. FormatError means the model's output
    was unusable and a fresh attempt may succeed. A bare ValueError raised
    outside parsing is treated as a configuration problem, because retrying it
    cannot help. Full disks stop the stage at once: every later write would fail.
    """
    from .parsing import FormatError
    if isinstance(exc,OSError) and getattr(exc,'errno',None) in _DISK_ERRNOS: return 'disk'
    category=getattr(exc,'category',None)
    if isinstance(category,str): return category
    if isinstance(exc,FormatError) or isinstance(exc,json.JSONDecodeError): return 'format'
    from .providers import classify
    guessed=classify(str(exc))
    if guessed!='error': return guessed
    if isinstance(exc,ValueError): return 'configuration'
    # Unknown exception types fail the item without retry; they are usually bugs.
    return type(exc).__name__

def _resilience(run):
    path=Path(run)/'config.json'
    settings=(read_json(path) if path.is_file() else {}).get('resilience',{})
    retries=settings.get('retries',2); streak=settings.get('max_consecutive_failures',6)
    if type(retries) is not int or retries<0 or type(streak) is not int or streak<1:
        raise ValueError('resilience.retries must be >=0 and resilience.max_consecutive_failures >=1')
    return retries,streak,float(settings.get('backoff_seconds',2.0)),float(settings.get('rate_limit_backoff_seconds',30.0))

def _rate_settings(run):
    path=Path(run)/'config.json'
    settings=(read_json(path) if path.is_file() else {}).get('resilience',{})
    return int(settings.get('rate_limit_retries',8)),float(settings.get('rate_limit_max_backoff_seconds',300.0))

_MB=1024*1024

def check_free_space(run,slots=1):
    """Fail fast with a readable message instead of ENOSPC deep inside a worker.

    Each concurrent CLI provider call can stage several MB in the temporary
    directory (OpenCode unpacks a ~5.4 MB native library per process), so the
    temp requirement scales with the number of parallel slots.
    """
    needed={'run':64*_MB,'tmp':max(32,8*slots)*_MB}
    for label,path in (('run',Path(run)),('tmp',Path(tempfile.gettempdir()))):
        try: free=shutil.disk_usage(path).free
        except OSError: continue
        if free<needed[label]:
            where='the run directory' if label=='run' else f'the temporary directory {path} (often a RAM-backed tmpfs)'
            raise RuntimeError(f'Only {free//_MB} MB free in {where}; need {needed[label]//_MB} MB for {slots} parallel slot(s). Free space before resuming. Nothing was sent to the provider.')

STAGE_ROLES={'extract':'coordinator','coordinate':'coordinator','run':'generation','repair':'generation','review':'validation'}

def run_preflight(run,role,provider=None):
    """Fail fast on a provider that cannot work, before a stage starts workers.

    Called by the CLI and TUI stage entry points (not by parallel_stage, so
    tests that drive stages with faked providers never reach a real one).
    Usage caps, bad credentials, bad configuration and missing executables
    raise with the provider's name. Transient problems (timeouts, rate limits,
    server errors, an odd reply) are only logged; workers retry those.
    Returns 'ok', 'warning', 'skipped' or 'manual'.
    Disable with resilience.preflight=false in the run's config.json.
    """
    from .providers import preflight
    run=Path(run); path=run/'config.json'
    if not (read_json(path) if path.is_file() else {}).get('resilience',{}).get('preflight',True): return 'skipped'
    provider=provider if provider is not None else run_providers(run).get(role) or {}
    if provider.get('type','manual')=='manual': return 'manual'
    label=provider_label(provider)
    try: preflight(provider,run)
    except Exception as exc:
        category='configuration' if isinstance(exc,(ValueError,OSError)) and not hasattr(exc,'category') else failure_category(exc)
        detail=safe_error(exc,provider)
        if category in FATAL_CATEGORIES:
            event(run,'preflight_failed',role=role,provider=label,reason=category,detail=detail)
            raise RuntimeError(f'Pre-flight check failed for {role} provider {label} ({category}): {detail[:300]}. '
                               f'No assignments were attempted. Fix the provider or switch it in Runs → Change one role provider, then resume.') from exc
        event(run,'preflight_warning',role=role,provider=label,reason=category,detail=detail)
        return 'warning'
    event(run,'preflight_ok',role=role,provider=label)
    return 'ok'

def parallel_stage(run,role,provider,items,limit,worker,commit):
    """Run worker over items with bounded concurrency.

    Transient failures are retried in place with backoff. An item that still
    fails is recorded and left uncommitted, so a later resume retries it, and
    the remaining items keep running. The stage stops submitting new work on a
    fatal failure (usage cap, authentication, configuration, full disk), after
    max_consecutive_failures in a row (a broken provider or prompt), or on
    interrupt. In every non-clean case it raises after saving completed work.
    """
    run=Path(run); attempt=run/'attempts'/uuid.uuid4().hex
    event(attempt,'attempt_start',role=role,provider=provider.get('type'),model=provider.get('model'),slots=limit)
    event(run,'attempt_start',attempt=str(attempt),role=role,provider=provider.get('type'),model=provider.get('model'),slots=limit)
    if provider.get('type','manual')=='manual':
        event(attempt,'paused',reason='manual handoff'); event(run,'paused',role=role,reason='manual handoff'); return 'Manual job prepared; use the role instructions and import the results.'
    retries,max_streak,backoff,rate_backoff=_resilience(run)
    rate_retries,rate_cap=_rate_settings(run)
    check_free_space(run,limit)
    failed=[]; fatal=None; interrupted=False; user_stopped=False; streak=0; completed=0
    stop=threading.Event(); cooldown=[0.0]
    def stop_reason():
        if interrupted: return 'interrupted'
        if user_stopped: return 'stopped by user'
        if fatal: return 'fatal failure: '+fatal
        if streak>=max_streak: return f'{streak} consecutive failures'
        return None
    with concurrent.futures.ThreadPoolExecutor(max_workers=limit) as pool:
        iterator=iter(items); active={}
        def submit_next():
            try: item=next(iterator)
            except StopIteration: return False
            sequence=attempt/'sequences'/uuid.uuid4().hex; event(sequence,'sequence_start',role=role,assignment=item['id'],model=provider.get('model'))
            def run_worker():
                token=_CURRENT_SEQUENCE.set(sequence)
                role_token=_CURRENT_ROLE.set({'repair':'generation','review':'validation'}.get(role,role))
                try:
                    number=0; rate_number=0
                    while True:
                        # A throttle hit by any worker pauses every worker (rolling token window).
                        wait=cooldown[0]-time.monotonic()
                        if wait>0 and stop.wait(wait): raise RuntimeError("stopped while waiting out a rate limit")
                        try: return worker(item)
                        except Exception as exc:
                            category=failure_category(exc)
                            if category not in RETRYABLE_CATEGORIES or stop.is_set(): raise
                            # Only provider-originated 'error' is worth retrying; see failure_category.
                            if category=='error' and not hasattr(exc,'category'): raise
                            if category=='rate_limit':
                                # Throttling is not an item failure: exponential capped backoff on its own budget.
                                if rate_number>=rate_retries: raise
                                delay=min(rate_cap,rate_backoff*(2**rate_number))+random.uniform(0,rate_backoff/2)
                                rate_number+=1; n=rate_number
                                cooldown[0]=max(cooldown[0],time.monotonic()+delay)
                            else:
                                if number>=retries: raise
                                delay=backoff*(2**number)+random.uniform(0,backoff/2)
                                number+=1; n=number
                            event(sequence,'retry',attempt=n,reason=category,detail=safe_error(exc,provider),delay_seconds=round(delay,2))
                            if category!='rate_limit' and stop.wait(delay): raise
                finally:
                    _CURRENT_SEQUENCE.reset(token)
                    _CURRENT_ROLE.reset(role_token)
            active[pool.submit(run_worker)]=(item,sequence); return True
        for _ in range(limit):
            if not submit_next(): break
        while active:
            try: done,_=concurrent.futures.wait(active,timeout=0.5,return_when=concurrent.futures.FIRST_COMPLETED)
            except KeyboardInterrupt:
                interrupted=True; stop.set(); event(attempt,'interrupt_requested'); event(run,'interrupt_requested',role=role)
                continue
            if STOP_REQUESTED.is_set() and not user_stopped:
                user_stopped=True; stop.set()
                event(attempt,'stop_requested',in_flight=len(active)); event(run,'stop_requested',role=role,in_flight=len(active))
            if not done: continue
            for future in done:
                item,sequence=active.pop(future)
                try:
                    result,ins,outs=future.result(); commit(item,result)
                    details={'assignment':item['id'],'role':role,'model':provider.get('model'),'estimated_input_tokens':ins//4,'estimated_output_tokens':outs//4}
                    event(sequence,'complete',**details); event(attempt,'assignment_complete',sequence=str(sequence),**details); event(run,'assignment_complete',sequence=str(sequence),**details)
                    completed+=1; streak=0
                except Exception as e:
                    category=failure_category(e); failed.append(item['id'])
                    details={'assignment':item['id'],'role':role,'reason':category,'detail':safe_error(e,provider)}
                    event(sequence,'failed',**details); event(attempt,'assignment_failed',sequence=str(sequence),**details); event(run,'assignment_failed',sequence=str(sequence),**details)
                    if category in FATAL_CATEGORIES and not fatal: fatal=f'{category}: {safe_error(e,provider)[:300]}'
                    streak+=1
            if stop_reason(): stop.set()
            else:
                while len(active)<limit and submit_next(): pass
    if interrupted:
        event(attempt,'paused',reason='interrupted'); event(run,'paused',role=role,reason='interrupted')
        raise KeyboardInterrupt
    if failed or fatal or stop.is_set():
        reason=stop_reason() or 'assignment failure'
        event(attempt,'paused',reason=reason,failed=len(failed),completed=completed)
        event(run,'paused',role=role,reason=reason,failed=len(failed),completed=completed)
        raise RuntimeError(f'{role} paused after {len(failed)} failure(s) ({reason}); {completed} completed this attempt and were saved. '
                           f'Provider used: {provider_label(provider)} (from this run\'s config; change it in Runs → Change one role provider). '
                           f'Failed items stay pending; resume to retry them. '
                           f'Details: {attempt}/events.jsonl')
    event(attempt,'complete',role=role); event(run,'stage_complete',role=role)
    return f'{role.title()} complete.'

def coordinate(root,run):
    run=Path(run); cfg=read_json(run/'config.json'); provider=cfg.get('roles',{}).get('coordinator',cfg['provider'])
    mode=cfg.get('role_modes',{}).get('coordinator','chat')
    if mode not in ('chat','code'): raise ValueError('Coordinator mode must be chat or code')
    batch_size=provider.get('batch_size',20); context_chars=provider.get('context_chars',32000); protected=provider.get('protected_plans',6)
    if type(batch_size) is not int or batch_size<1: raise ValueError('Coordinator batch_size must be a positive integer')
    if type(context_chars) is not int or context_chars<1 or type(protected) is not int or protected<1: raise ValueError('Coordinator context_chars and protected_plans must be positive integers')
    with run_lock(run):
        assignments=list(rows(run/'assignments.jsonl')); output=run/'plan.jsonl'
        facts_only=_facts_only(cfg,run)
        if facts_only:
            extracted=_verified_extractions(run,assignments)
            assignments=[{'id':item['id'],'source_index':item.get('source_index'),'count':item['count'],'facts':extracted[item['id']]['facts']} for item in assignments]
        planning_input=hashlib.sha256(json.dumps(assignments,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
        input_path=run/'plan_input.json'
        if output.exists() and not input_path.exists():
            raise ValueError('Existing coordinator plan lacks an input digest; reconcile it before continuing')
        if output.exists() and read_json(input_path).get('sha256')!=planning_input:
            raise ValueError('Coordinator plan is stale for these assignments or extracted facts; reconcile it before continuing')
        if not output.exists(): dump(input_path,{'sha256':planning_input,'writer_context':'facts_only' if facts_only else 'source'})
        if (run/'candidates.jsonl').exists() and list(rows(run/'candidates.jsonl')): raise ValueError('Generation already started; plan a new run instead')
        existing=list(rows(output)) if output.exists() else []; expected={x['id'] for x in assignments}
        if any(not isinstance(x.get('instruction'),str) for x in existing) or len({x.get('id') for x in existing})!=len(existing) or not {x.get('id') for x in existing}<=expected: raise ValueError('Existing plan is malformed; reconcile it before resuming')
        done={x['id'] for x in existing}; pending=[x for x in assignments if x['id'] not in done]
        if not pending: return 'Coordinator plan already complete.'
        items=[{'id':str(i//batch_size+1),'assignments':pending[i:i+batch_size]} for i in range(0,len(pending),batch_size)]
        instructions=(run/'coordinator_instructions.md').read_text(encoding='utf-8')
        def worker(item):
            prior=list(existing); history=json.dumps(prior,ensure_ascii=False)
            if len(history)>context_chars and len(prior)>protected:
                from .compaction import save, summarize_in_chunks
                older=prior[:-protected]; tail=prior[-protected:]
                summary=summarize_in_chunks(older,lambda prompt,index:call_provider(provider,prompt,run,'compaction-'+item['id']+'-'+str(index)),run,context_chars)
                messages=[{'role':'assistant','content':json.dumps(plan,ensure_ascii=False)} for plan in prior]
                reduced=save(run,messages,summary,protected)
                history=json.dumps(reduced,ensure_ascii=False)
                event(run,'coordinator_context_compacted',batch=item['id'])
            prompt=(instructions+'\nPrior work context: '+history+'\nReturn JSONL, exactly one object for every assignment with id and a brief instruction field. '
                    'Preserve every ID; do not write examples.\nAssignments: '+json.dumps(item['assignments'],ensure_ascii=False))
            from .parsing import FormatError, records
            expected_batch={x['id'] for x in item['assignments']}
            def parse(response):
                plans=[]
                for obj in records(response,required=('id','instruction'),id_field='id',expected_ids=expected_batch,what='plan'):
                    if not isinstance(obj['instruction'],str) or not obj['instruction'].strip(): raise FormatError(f'Plan {obj["id"]} needs a nonempty instruction string')
                    plans.append({'id':obj['id'],'instruction':obj['instruction']})
                return plans
            return ask_parsed(provider,prompt,run,'coordinator-'+item['id'],parse,
                              'Return JSONL: one {"id": ..., "instruction": "..."} object per assignment id.')
        def commit(item,result): existing.extend(result); jsonl(output,existing)
        return parallel_stage(run,'coordinator',provider,items,1,worker,commit)

def execute(root,run):
    run=Path(run); cfg=read_json(run/'config.json'); provider=cfg.get('roles',{}).get('generation',cfg['provider']); limit,_=agent_limits(cfg)
    if (run/'job.json').exists() and read_json(run/'job.json').get('kind') in ('repair','review'): raise ValueError('Use the matching repair or review stage to resume this run')
    with run_lock(run):
        assignments=list(rows(run/'assignments.jsonl')); output=run/'candidates.jsonl'; existing=list(rows(output)) if output.exists() else []
        facts_only=_facts_only(cfg,run)
        extracted=_verified_extractions(run,assignments) if facts_only else {}
        known={a['id'] for a in assignments}
        if len(known)!=len(assignments): raise ValueError('Assignment IDs must be unique')
        if any(x.get('_assignment_id') not in known for x in existing): raise ValueError('Output contains unknown assignment IDs; reconcile candidates before resuming')
        groups=collections.defaultdict(list)
        for item in existing: groups[item['_assignment_id']].append(item)
        checkpoint_dir=run/'checkpoints'/'generation'; checkpoint_dir.mkdir(parents=True,exist_ok=True)
        def checkpoint(assignment_id): return checkpoint_dir/(hashlib.sha256(assignment_id.encode()).hexdigest()+'.jsonl')
        for a in assignments:
            path=checkpoint(a['id'])
            if path.exists():
                saved=list(rows(path)); previous=groups[a['id']]
                if any(x.get('_assignment_id')!=a['id'] for x in saved) or len(saved)>a['count'] or saved[:len(previous)]!=previous:
                    raise ValueError('Candidate output conflicts with a saved checkpoint; reconcile before resuming')
                groups[a['id']]=saved
            if len(groups[a['id']])>a['count']: raise ValueError('Too many records for an assignment; reconcile before resuming')
        def materialize():
            if any(groups.values()): jsonl(output,(item for a in assignments for item in groups[a['id']]))
        # Restore durable checkpoints left after an interrupted materialization.
        if sum(len(group) for group in groups.values())>len(existing): materialize()
        items=[]
        for assignment in assignments:
            remaining=assignment['count']-len(groups[assignment['id']])
            if remaining<1: continue
            if facts_only:
                items.append({'id':assignment['id'],'source_index':assignment.get('source_index'),'count':remaining,'facts':extracted[assignment['id']]['facts']})
            else: items.append({**assignment,'count':remaining})
        instructions=(run/'instructions.md').read_text(encoding='utf-8')
        plan_file=run/'plan.jsonl'; plan_rows=list(rows(plan_file)) if plan_file.exists() else []; plans={x['id']:x['instruction'] for x in plan_rows}
        if plan_file.exists() and (len(plans)!=len(plan_rows) or set(plans)!=known): raise ValueError('Coordinator plan is incomplete or malformed; resume planning before generation')
        if facts_only and plan_file.exists():
            plan_input=run/'plan_input.json'
            sanitized=[{'id':a['id'],'source_index':a.get('source_index'),'count':a['count'],'facts':extracted[a['id']]['facts']} for a in assignments]
            digest=hashlib.sha256(json.dumps(sanitized,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
            if not plan_input.exists() or read_json(plan_input).get('sha256')!=digest: raise ValueError('Coordinator plan is stale for these extracted facts; rerun planning')
        def worker(a):
            prompt=instructions+'\nAssignment: '+json.dumps(a,ensure_ascii=False)
            if a['id'] in plans: prompt+='\nCoordinator instruction for this assignment: '+plans[a['id']]
            from .parsing import records
            fields=[f for f in cfg.get('fields',[]) if isinstance(f,str)]
            def parse(response):
                parsed=[]
                for item in records(response,required=fields,count=a['count'],what='example'):
                    # Internal fields are Wordfactory's to set; never trust a model's copy.
                    item={k:v for k,v in item.items() if not str(k).startswith('_')}
                    item['_assignment_id']=a['id']; item['_model']=provider.get('model') or 'unknown'; parsed.append(item)
                return parsed
            return ask_parsed(provider,prompt,run,a['id'],parse,
                              f'Return exactly {a["count"]} JSON object(s), one per line, each with fields {fields}.')
        def commit(a,result):
            updated=groups[a['id']]+result
            jsonl(checkpoint(a['id']),updated); groups[a['id']]=updated
        try:
            return parallel_stage(run,'generation',provider,items,limit,worker,commit)
        finally:
            materialize()

def prepare_review(root,source):
    root=Path(root); source=Path(source).resolve(); run=new_run(root,'review_prepare')
    def op():
        original_hash=file_hash(source); data=list(rows(source))
        if not data: raise ValueError('No records to review')
        if file_hash(source)!=original_hash: raise ValueError('Source changed during review preparation')
        jsonl(run/'candidates.jsonl',data)
        generation_instructions=source.parent/'instructions.md'
        if generation_instructions.exists(): write(run/'instructions.md',generation_instructions.read_text(encoding='utf-8'))
        original_job=source.parent/'job.json'; provenance=read_json(original_job) if original_job.exists() else {'source':str(source),'source_provenance':{'kind':'local','dataset':str(source)},'source_sha256':original_hash}
        provenance.update({'kind':'review','derived_from':str(source),'input_sha256':original_hash}); dump(run/'job.json',provenance)
        prior=source.parent/'original_assignments.jsonl'
        if not prior.exists(): prior=source.parent/'assignments.jsonl'
        jsonl(run/'original_assignments.jsonl',rows(prior) if prior.exists() else [])
        jsonl(run/'assignments.jsonl',[])
        instructions=root/'review_instructions.md'; write(run/'review_instructions.md',instructions.read_text(encoding='utf-8') if instructions.exists() else 'Assess the example and report concrete issues.\n')
        event(run,'review_prepared',source=str(source),records=len(data),source_sha256=original_hash)
        return run
    return finish(run,'review_prepare',op)

def review(root,run):
    run=Path(run); cfg=read_json(run/'config.json'); provider=cfg.get('roles',{}).get('validation',cfg['provider']); _,limit=agent_limits(cfg)
    with run_lock(run):
        kind=read_json(run/'job.json').get('kind') if (run/'job.json').exists() else None
        is_repair=kind=='repair'; is_derived=kind in ('repair','review')
        candidate_path=run/('proposed.jsonl' if is_repair else 'candidates.jsonl')
        candidates=list(rows(candidate_path))
        if not is_derived:
            expected={a['id']:a['count'] for a in rows(run/'assignments.jsonl')}; actual=collections.Counter(x.get('_assignment_id') for x in candidates)
            if set(actual)-set(expected) or any(actual[k]!=v for k,v in expected.items()): raise ValueError('Generation is incomplete or assignments do not match; reconcile before review')
        source_hash=file_hash(candidate_path)
        output=run/'agent_reviews.jsonl'; metadata=run/'agent_review_input.json'
        if metadata.exists() and read_json(metadata).get('sha256')!=source_hash: raise ValueError('Candidates changed since review started; create a new generation run or archive the old review files')
        if output.exists() and not metadata.exists(): raise ValueError('Review metadata missing; reconcile review output before resuming')
        if not metadata.exists(): dump(metadata,{'sha256':source_hash})
        existing=list(rows(output)) if output.exists() else []; by_line={x['line']:x for x in existing}
        if len(by_line)!=len(existing) or any(type(n) is not int or not 1<=n<=len(candidates) for n in by_line): raise ValueError('Review output contains invalid or duplicate line numbers')
        checkpoint_dir=run/'checkpoints'/'validation'; checkpoint_dir.mkdir(parents=True,exist_ok=True)
        for path in checkpoint_dir.glob('*.json'):
            saved=read_json(path); line=saved.get('line')
            if type(line) is not int or not 1<=line<=len(candidates) or path.name!=str(line)+'.json': raise ValueError('Invalid review checkpoint')
            if line in by_line and by_line[line]!=saved: raise ValueError('Review output conflicts with a saved checkpoint')
            by_line[line]=saved
        def materialize():
            if by_line: jsonl(output,(by_line[n] for n in sorted(by_line)))
        if len(by_line)>len(existing): materialize()
        done=set(by_line); assignment_path=run/('original_assignments.jsonl' if is_derived else 'assignments.jsonl'); assignments={a['id']:a for a in rows(assignment_path)} if assignment_path.exists() else {}
        items=[]
        for line,row in enumerate(candidates,1):
            if line not in done:
                assignment=assignments.get(row.get('_assignment_id'))
                items.append({'id':str(line),'line':line,'candidate':{k:v for k,v in row.items() if not k.startswith('_')},'source':assignment.get('source') if assignment else None})
        instructions=(run/'review_instructions.md').read_text(encoding='utf-8')
        def worker(item):
            prompt=instructions+'\nReview the following candidate and its source. Return exactly one JSON object with status pass, fail, or review, and a findings array. If status is pass, findings must be empty. For fail, include findings with severity fail; for review, include findings with severity review or warning. Every finding needs severity and message.\n'+json.dumps({'candidate':item['candidate'],'source':item['source']},ensure_ascii=False)
            from .parsing import FormatError, single
            def parse(response):
                obj=single(response,required=('status','findings'),what='review')
                if obj.get('status') not in ('pass','fail','review') or not isinstance(obj.get('findings'),list): raise FormatError('status must be pass, fail, or review, and findings must be an array')
                if any(not isinstance(f,dict) or f.get('severity') not in ('fail','warning','review') or not isinstance(f.get('message'),str) for f in obj['findings']): raise FormatError('Every finding needs severity fail, warning, or review, and a message string')
                if obj['status']=='pass' and obj['findings']: raise FormatError('A pass review cannot contain findings')
                if obj['status']!='fail' and any(f['severity']=='fail' for f in obj['findings']): raise FormatError('A finding with severity fail requires status fail')
                return obj
            obj,ins,outs=ask_parsed(provider,prompt,run,item['id'],parse,
                                    'Return one JSON object: {"status": "pass"|"fail"|"review", "findings": [{"severity": ..., "message": ...}]}.')
            return {'line':item['line'],'status':obj['status'],'findings':obj['findings'],'model':provider.get('model') or 'unknown'},ins,outs
        def commit(item,result):
            dump(checkpoint_dir/(str(item['line'])+'.json'),result); by_line[item['line']]=result
        try:
            return parallel_stage(run,'validation',provider,items,limit,worker,commit)
        finally:
            materialize()

def text_fields(row): return [(k,v) for k,v in row.items() if isinstance(v,str) and not k.startswith('_')]

def affect_counts(record):
    """Countable voice markers: what a repair must not quietly strip."""
    texts=[m.get('content') or '' for m in (record.get('messages') or []) if isinstance(m,dict) and m.get('role')=='assistant']
    text='\n'.join(texts)
    return {'bang':text.count('!'),'first_person':len(re.findall(r"\bI(?:'d|'m|'ve|'ll| would| had| am| have| think| find| like| noticed| make)\b",text))}

def prose_length(value):
    """Characters outside fenced code blocks: a long code sample is never padding."""
    return len(re.sub(r'(?ms)^```[^\n]*\n.*?^```[ \t]*$','',value))

def scan_text_fields(row):
    # Conversation arrays contain message metadata and content; only inspect content.
    fields=list(text_fields(row))
    for field,value in row.items():
        if field.startswith('_') or not isinstance(value,list): continue
        for index,message in enumerate(value):
            if isinstance(message,dict) and isinstance(message.get('content'),str): fields.append((f'{field}[{index}].content',message['content']))
    return fields

def valid_tool_calls(value):
    if not isinstance(value,list) or not value: return False
    for call in value:
        if not isinstance(call,dict): return False
        function=call.get('function')
        if not isinstance(function,dict) or not isinstance(function.get('name'),str) or not function['name']: return False
        if not isinstance(function.get('arguments'),(str,dict,list)): return False
    return True

def rules_digest(root):
    root=Path(root); h=hashlib.sha256()
    paths=[root/'project.json',root/'config.json',root/'banned.txt']+sorted((root/'validators').glob('*.py'))
    for p in paths:
        if p.exists(): h.update(p.name.encode()+b'\0'+p.read_bytes()+b'\0')
    return h.hexdigest()

def validate(root,source,stage_name=None):
    root=Path(root); initial_rules=rules_digest(root); cfg=config(root)
    if rules_digest(root)!=initial_rules: raise ValueError('Rules changed while validation was starting')
    run=new_run(root,'validate'); source=Path(source)
    def op():
        input_hash=file_hash(source)
        data=list(rows(source)); settings=cfg['validators']; bans=list(cfg.get('banned',[])); bp=root/'banned.txt'
        if not data: raise ValueError('Input contains no records')
        if bp.exists(): bans += [x.strip() for x in bp.read_text().splitlines() if x.strip() and not x.lstrip().startswith('#')]
        ban_options=cfg.get('ban_matching',{}); case_sensitive=ban_options.get('case_sensitive',False); whole_word=ban_options.get('whole_word',True)
        if type(case_sensitive) is not bool or type(whole_word) is not bool: raise ValueError('ban_matching options must be booleans')
        if any(not isinstance(b,str) or not b.strip() for b in bans): raise ValueError('Banned phrases must be nonempty strings')
        patterns=[(b,re.compile((r'(?<!\w)' if whole_word else '')+re.escape(b)+(r'(?!\w)' if whole_word else ''),0 if case_sensitive else re.I)) for b in bans]
        exceptions=cfg.get('ban_exceptions',[])
        if not isinstance(exceptions,list) or any(not isinstance(x,str) or not x.strip() for x in exceptions): raise ValueError('ban_exceptions must contain nonempty strings')
        exception_patterns=[re.compile(re.escape(x),0 if case_sensitive else re.I) for x in exceptions]
        plugins=[]
        for p in sorted((root/'validators').glob('*.py')):
            spec=importlib.util.spec_from_file_location('wf_plugin_'+p.stem,p); mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
            record_validator=getattr(mod,'validate',None); dataset_validator=getattr(mod,'validate_dataset',None)
            if not callable(record_validator) and not callable(dataset_validator): raise ValueError(f'{p.name} must export validate(record, config) and/or validate_dataset(records, config)')
            plugins.append((p.name,record_validator if callable(record_validator) else None,dataset_validator if callable(dataset_validator) else None))
        available={'required','schema','duplicates','identical_pair','length','tone_preserved','banned','python_syntax','javascript_syntax','plugins','agent_review'}
        stages=cfg.get('validation_stages') or [{'name':'default','rules':['required','schema','duplicates','identical_pair','length','tone_preserved','banned','javascript_syntax','plugins','agent_review']}]
        if not isinstance(stages,list) or not stages: raise ValueError('validation_stages must be a non-empty list')
        names=set()
        for stage in stages:
            if not isinstance(stage,dict) or not isinstance(stage.get('name'),str) or not stage['name'] or stage['name'] in names: raise ValueError('Validation stage names must be unique, non-empty strings')
            names.add(stage['name']); rule_list=stage.get('rules')
            if not isinstance(rule_list,list) or any(not isinstance(rule,str) or (rule not in available and not (rule.startswith('plugin:') and rule[7:] in {name for name,_,_ in plugins})) for rule in rule_list): raise ValueError(f'Invalid rules in validation stage {stage["name"]}')
        if stage_name is not None:
            available_names=', '.join(stage['name'] for stage in stages)
            stages=[stage for stage in stages if stage['name']==stage_name]
            if not stages:
                detail=f'Available stages: {available_names}. ' if available_names else ''
                raise ValueError(f'Unknown validation stage {stage_name!r}. {detail}Omit the stage name to run all configured stages.')
        findings=[{'line':i,'findings':[]} for i in range(1,len(data)+1)]; dataset_findings=[]; dataset_plugins_done=set()
        agent_reviews={}; review_file=source.parent/'agent_reviews.jsonl'; review_meta=source.parent/'agent_review_input.json'
        if review_file.exists():
            if not review_meta.exists() or read_json(review_meta).get('sha256') != file_hash(source): raise ValueError('Agent reviews are stale for these candidates')
            review_rows=list(rows(review_file)); agent_reviews={r['line']:r for r in review_rows}
            if len(review_rows)!=len(data) or len(agent_reviews)!=len(data) or set(agent_reviews)!=set(range(1,len(data)+1)): raise ValueError('Agent review is incomplete; resume it before validating')
            if stage_name is None and not any('agent_review' in stage['rules'] for stage in stages): raise ValueError('Agent reviews exist but no validation stage includes agent_review')
        for stage in stages:
            seen={}; enabled=set(stage['rules']); current_stage=stage['name']; before=sum(len(x['findings']) for x in findings)
            for i,row in enumerate(data,1):
                issues=findings[i-1]['findings']
                def add(rule,msg,severity='fail'): issues.append({'stage':current_stage,'rule':rule,'message':msg,'severity':severity})
                if 'required' in enabled and settings.get('required'):
                    for field in cfg['fields']:
                        if field not in row or row[field] is None or row[field]=='': add('required',f'Missing or empty {field}')
                if 'schema' in enabled:
                    if cfg['type']=='dpo':
                        for field in cfg['fields']:
                            if field not in row: continue
                            value=row[field]
                            if not isinstance(value,(str,list)): add('schema',f'{field} must be a string or message list')
                            elif isinstance(value,list) and (not value or any(not isinstance(m,dict) or not isinstance(m.get('role'),str) or not isinstance(m.get('content'),str) for m in value)): add('schema',f'{field} must contain messages with string role and content')
                    if cfg['type']=='sft' and 'messages' in row:
                        messages=row['messages']
                        def valid_message(message):
                            if not isinstance(message,dict) or not isinstance(message.get('role'),str): return False
                            if not isinstance(message.get('content'),str):
                                if message.get('role')!='assistant' or message.get('content') is not None or 'content' not in message or not valid_tool_calls(message.get('tool_calls')): return False
                            if 'tool_calls' in message and not valid_tool_calls(message['tool_calls']): return False
                            return True
                        if not isinstance(messages,list) or not messages or any(not valid_message(m) for m in messages): add('schema','messages require role and string content; assistant content may be null only with valid tool_calls')
                if 'identical_pair' in enabled and cfg['type']=='dpo' and row.get('chosen') == row.get('rejected') and row.get('chosen') is not None: add('identical_pair','chosen and rejected are identical')
                key=json.dumps({k:v for k,v in row.items() if not k.startswith('_')},sort_keys=True,ensure_ascii=False)
                if 'duplicates' in enabled and settings.get('duplicates') and key in seen: add('duplicate',f'Duplicate of line {seen[key]}')
                seen[key]=i
                assistant_fields={f'messages[{j}].content' for j,message in enumerate(row.get('messages',[])) if isinstance(message,dict) and message.get('role')=='assistant'} if cfg['type']=='sft' and isinstance(row.get('messages'),list) else None
                for field,value in scan_text_fields(row):
                    if 'length' in enabled and (assistant_fields is None or field in assistant_fields) and settings.get('min_chars',0) and len(value)<settings['min_chars']: add('length',f'{field} shorter than minimum')
                    if 'length' in enabled and (assistant_fields is None or field in assistant_fields) and settings.get('max_chars',0):
                        fenced='```' in value; prose=prose_length(value)
                        if prose>settings['max_chars']:
                            add('length',f'{field} longer than maximum'+(f' (prose {prose} chars, code excluded)' if fenced else ''))
                        elif fenced and len(value)>settings['max_chars']*settings.get('code_max_factor',4):
                            add('length',f'{field} longer than maximum (total {len(value)} chars including code)')
                    if 'banned' in enabled and settings.get('banned'):
                        protected=[(m.start(),m.end()) for pattern in exception_patterns for m in pattern.finditer(value)]
                        for ban,pat in patterns:
                            if any(not any(start<=match.start() and match.end()<=end for start,end in protected) for match in pat.finditer(value)): add('banned',f'{field}: {ban}')
                if 'tone_preserved' in enabled:
                    tone_before=row.get('_affect_before'); tone_after=row.get('_affect_after')
                    if isinstance(tone_before,dict) and isinstance(tone_after,dict):
                        for key,label,severity in (('bang','exclamation marks','fail'),('first_person','first-person phrases','review')):
                            lost=int(tone_before.get(key) or 0)-int(tone_after.get(key) or 0)
                            if lost>0: add('tone_preserved',f'lost {lost} {label} ({tone_before.get(key)} -> {tone_after.get(key)})',severity)
                if 'python_syntax' in enabled:
                    for field,value in scan_text_fields(row):
                        for block in re.findall(r'(?im)^```(?:python|py)\s*\n(.*?)^```\s*$',value,re.S):
                            try:
                                with warnings.catch_warnings(record=True) as parse_warnings:
                                    warnings.simplefilter('always',SyntaxWarning)
                                    ast.parse(block)
                            except SyntaxError as e: add('python_syntax',f'{field}: line {e.lineno}: {e.msg}')
                            else:
                                for warning in parse_warnings:
                                    line=warning.lineno or '?'
                                    add('python_syntax_warning',f'{field}: line {line}: {warning.message}','review')
                if 'javascript_syntax' in enabled:
                    node=shutil.which('node')
                    for field,value in scan_text_fields(row):
                        for block in re.findall(r'(?im)^```(?:javascript|js|mjs)\s*\n(.*?)^```\s*$',value,re.S):
                            if not node: raise ValueError('JavaScript syntax validation requires Node.js on PATH')
                            try: result=subprocess.run([node,'--check','--input-type=module'],input=block,text=True,capture_output=True,timeout=10)
                            except subprocess.TimeoutExpired as e: raise ValueError('JavaScript syntax check timed out') from e
                            if result.returncode:
                                error=next((line.strip() for line in result.stderr.splitlines() if 'SyntaxError:' in line),'Invalid JavaScript syntax')
                                add('javascript_syntax',f'{field}: {error}')
                if 'plugins' in enabled or any(rule.startswith('plugin:') for rule in enabled):
                    for name,fn,_ in plugins:
                        if 'plugins' not in enabled and 'plugin:'+name not in enabled: continue
                        if fn is None: continue
                        for issue in fn(row,cfg) or []:
                            if not isinstance(issue,dict) or issue.get('severity') not in ('fail','warning','review') or not issue.get('message'): raise ValueError(f'{name}: invalid finding')
                            issues.append({'rule':name,**issue,'stage':current_stage})
                if 'agent_review' in enabled and row.get('_repair_model') and i not in agent_reviews:
                    add('agent_review','Repair has not received a new agent review','review')
                if 'agent_review' in enabled and i in agent_reviews:
                    review_row=agent_reviews[i]
                    for finding in review_row['findings']: issues.append({'rule':'agent_review',**finding,'stage':current_stage})
                    if review_row['status'] in ('fail','review') and not any(x['severity']==review_row['status'] and x['rule']=='agent_review' for x in issues): add('agent_review','Reviewer marked this example '+review_row['status'],review_row['status'])
            if 'plugins' in enabled or any(rule.startswith('plugin:') for rule in enabled):
                for name,_,dataset_fn in plugins:
                    if name in dataset_plugins_done or dataset_fn is None: continue
                    if 'plugins' not in enabled and 'plugin:'+name not in enabled: continue
                    dataset_plugins_done.add(name)
                    for issue in dataset_fn(data,cfg) or []:
                        if not isinstance(issue,dict) or issue.get('severity') not in ('fail','warning','review') or not issue.get('message'): raise ValueError(f'{name}: invalid dataset finding')
                        dataset_findings.append({'rule':name,**issue,'stage':current_stage})
            event(run,'validation_stage_complete',stage=current_stage,findings=sum(len(x['findings']) for x in findings)-before)
        for row in findings:
            issues=row['findings']; row['status']='fail' if any(x['severity']=='fail' for x in issues) else 'review' if issues else 'pass'
        if file_hash(source)!=input_hash or rules_digest(root)!=initial_rules: raise ValueError('Input or rules changed during validation; run it again')
        jsonl(run/'findings.jsonl',findings)
        dump(run/'dataset_findings.json',dataset_findings)
        metadata={'source':str(source.resolve()),'sha256':input_hash,'rules_sha256':initial_rules,'findings_sha256':file_hash(run/'findings.jsonl'),'dataset_findings_sha256':file_hash(run/'dataset_findings.json'),'partial_stage':stage_name,'agent_reviews_sha256':file_hash(review_file) if review_file.exists() else None}
        dump(run/'input.json',metadata)
        from .reporting import validation_report
        report=validation_report(run,findings,dataset_findings,metadata)
        event(run,'validation_summary',counts=dict(collections.Counter(x['status'] for x in findings)),dataset_findings=len(dataset_findings),report=str(report))
        return run
    return finish(run,'validate',op)

def frequencies(root,source,n=1):
    run=new_run(root,'frequencies')
    def op():
        counter=collections.Counter()
        for row in rows(source):
            for _,value in scan_text_fields(row):
                words=re.findall(r"[\w]+(?:['’][\w]+)?",value.lower()); counter.update(' '.join(words[i:i+n]) for i in range(len(words)-n+1))
        dump(run/'frequencies.json',counter.most_common()); return run
    return finish(run,'frequencies',op)

def export(root,source,validation=None,allow_fail=False):
    root=Path(root); source=Path(source); cfg=config(root); run=new_run(root,'export')
    def op():
        source_hash=file_hash(source); data=list(rows(source)); findings=[]; dataset_findings=[]
        if file_hash(source)!=source_hash: raise ValueError('Source changed while export was starting')
        if validation:
            vr=Path(validation); meta=read_json(vr/'input.json')
            if source_hash!=meta['sha256']: raise ValueError('Validation is stale: source changed; validate again')
            findings_path=vr/'findings.jsonl'
            if not meta.get('findings_sha256') or file_hash(findings_path)!=meta['findings_sha256']: raise ValueError('Validation findings changed or lack a digest; validate again')
            findings=list(rows(findings_path))
            if meta.get('dataset_findings_sha256') is not None:
                dataset_findings_path=vr/'dataset_findings.json'
                if not dataset_findings_path.is_file() or file_hash(dataset_findings_path)!=meta['dataset_findings_sha256']: raise ValueError('Dataset validation findings changed or lack a digest; validate again')
                dataset_findings=read_json(dataset_findings_path)
                if not isinstance(dataset_findings,list): raise ValueError('Dataset validation findings must be a list')
            if meta.get('partial_stage') is not None: raise ValueError('Run all validation stages before export')
            if meta.get('rules_sha256')!=rules_digest(root): raise ValueError('Validation is stale: project rules changed; validate again')
            review_file=source.parent/'agent_reviews.jsonl'; review_digest=file_hash(review_file) if review_file.exists() else None
            if meta.get('agent_reviews_sha256')!=review_digest: raise ValueError('Validation is stale: agent reviews changed; validate again')
            if len(findings)!=len(data) or [f.get('line') for f in findings]!=list(range(1,len(data)+1)) or any(f.get('status') not in ('pass','fail','review') for f in findings): raise ValueError('Validation findings do not match input')
            if not allow_fail and any(x['status']=='fail' for x in findings): raise ValueError('Validation has failed records; fix them or explicitly allow failures')
            if not allow_fail and any(x.get('severity')=='fail' for x in dataset_findings): raise ValueError('Dataset-level validation has failures; fix them or explicitly allow failures')
        else: raise ValueError('Select a validation run before export')
        output=root/'exports'/('dataset-'+run.name+'.jsonl')
        clean=[{k:v for k,v in x.items() if not k.startswith('_')} for x in data]; jsonl(output,clean)
        job=source.parent/'job.json'; info=read_json(job) if job.exists() else {}
        manifest={'created':stamp(),'source_file':str(source.resolve()),'source_dataset':info.get('source_provenance',{}).get('dataset',info.get('source',cfg.get('source','unknown'))),'source_provenance':info.get('source_provenance'),'source_sha256':info.get('source_sha256'),'model':info.get('model',cfg['model']),'records':len(data),'output_sha256':file_hash(output),'estimated_tokens_char_div_4':sum(len(json.dumps(x,ensure_ascii=False)) for x in clean)//4,'validation_run':str(Path(validation).resolve()),'models_by_line':{str(i):x['_model'] for i,x in enumerate(data,1) if x.get('_model')},'repair_models_by_line':{str(i):x['_repair_model'] for i,x in enumerate(data,1) if x.get('_repair_model')}}
        dump(output.with_suffix('.manifest.json'),manifest)
        statuses=dict(collections.Counter(x['status'] for x in findings)); models=dict(collections.Counter(x.get('_model') or manifest['model'] or 'unknown' for x in data))
        stages=cfg.get('validation_stages') or [{'name':'default','rules':['required','schema','duplicates','identical_pair','length','tone_preserved','banned','javascript_syntax','plugins','agent_review']}]
        job_instructions=source.parent/'instructions.md'; purpose=job_instructions.read_text(encoding='utf-8') if job_instructions.exists() else (root/'instructions.md').read_text(encoding='utf-8')
        card=(f"# {cfg['name']}\n\n## Dataset overview\n\n- Type: {cfg['type']}\n- Records: {len(data)}\n- Source: {manifest['source_dataset']}\n"
              f"- Source SHA-256: {manifest['source_sha256'] or 'not recorded'}\n- Models by record count: {json.dumps(models,ensure_ascii=False)}\n"
              f"- Estimated tokens (characters / 4): {manifest['estimated_tokens_char_div_4']}\n\n## Purpose and generation instructions\n\n{purpose}\n\n"
              f"## Validation\n\n- Results: {json.dumps(statuses)}\n- Dataset-level findings: {json.dumps(dataset_findings,ensure_ascii=False)}\n- Stages: {json.dumps(stages,ensure_ascii=False)}\n"
              f"- Rules and full findings: {Path(validation).resolve()}\n- Exported with failures allowed: {allow_fail}\n\n"
              "## Intended use and limitations\n\nAdd human-reviewed details here, including source licensing, known biases, and evaluation results.\n")
        write(output.with_suffix('.card.md'),card)
        event(run,'exported',output=str(output),records=len(data)); return output
    return finish(run,'export',op)
