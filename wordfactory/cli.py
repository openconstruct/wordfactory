from __future__ import annotations
import argparse, json, sys
from pathlib import Path
from . import core

def main():
    p=argparse.ArgumentParser(prog='wordfactory',description='Local synthetic data factory')
    sub=p.add_subparsers(dest='cmd')
    s=sub.add_parser('init'); s.add_argument('project'); s.add_argument('--name',default='Wordfactory project')
    s=sub.add_parser('tui'); s.add_argument('project')
    s=sub.add_parser('import'); s.add_argument('project'); s.add_argument('source')
    s=sub.add_parser('import-hf'); s.add_argument('project'); s.add_argument('dataset'); s.add_argument('--split',default='train'); s.add_argument('--subset')
    s=sub.add_parser('finish'); s.add_argument('project'); s.add_argument('source'); s.add_argument('--name'); s.add_argument('--note',default=''); s.add_argument('--validation')
    s=sub.add_parser('finished'); s.add_argument('project')
    s=sub.add_parser('assemble'); s.add_argument('project'); s.add_argument('output'); s.add_argument('items',nargs='+')
    s=sub.add_parser('prepare'); s.add_argument('project'); s.add_argument('source'); s.add_argument('--count',type=int,default=1)
    s=sub.add_parser('extract'); s.add_argument('project'); s.add_argument('run'); s.add_argument('--no-preflight',action='store_true',help='Skip the one-request provider check before starting')
    s=sub.add_parser('run'); s.add_argument('project'); s.add_argument('run'); s.add_argument('--no-preflight',action='store_true',help='Skip the one-request provider check before starting')
    s=sub.add_parser('status'); s.add_argument('run')
    s=sub.add_parser('install-profiles'); s.add_argument('project')
    s=sub.add_parser('profile'); s.add_argument('project'); s.add_argument('name'); s.add_argument('--run')
    s=sub.add_parser('switch-provider'); s.add_argument('project'); s.add_argument('run'); s.add_argument('role',choices=['coordinator','generation','validation']); s.add_argument('provider')
    s=sub.add_parser('chat'); s.add_argument('project'); s.add_argument('--message-file',help='Read message from a file; defaults to stdin')
    s=sub.add_parser('apply-proposal'); s.add_argument('project'); s.add_argument('proposal'); s.add_argument('--confirm',action='store_true',required=True)
    s=sub.add_parser('coordinate'); s.add_argument('project'); s.add_argument('run'); s.add_argument('--no-preflight',action='store_true',help='Skip the one-request provider check before starting')
    s=sub.add_parser('repair-prepare'); s.add_argument('project'); s.add_argument('source'); s.add_argument('validation'); s.add_argument('--fail-only',action='store_true')
    s=sub.add_parser('repair'); s.add_argument('project'); s.add_argument('run'); s.add_argument('--no-preflight',action='store_true',help='Skip the one-request provider check before starting')
    s=sub.add_parser('review-prepare'); s.add_argument('project'); s.add_argument('source')
    s=sub.add_parser('review'); s.add_argument('project'); s.add_argument('run'); s.add_argument('--no-preflight',action='store_true',help='Skip the one-request provider check before starting')
    s=sub.add_parser('preflight',help='Send one tiny request to each role provider of a run and report whether it works'); s.add_argument('project'); s.add_argument('run'); s.add_argument('--role',choices=['coordinator','generation','validation'])
    s=sub.add_parser('validate'); s.add_argument('project'); s.add_argument('source'); s.add_argument('--stage')
    s=sub.add_parser('sample'); s.add_argument('project'); s.add_argument('source'); s.add_argument('--count',type=int,default=10); s.add_argument('--compare',default='auto',help='Earlier JSONL, auto, or none')
    s=sub.add_parser('contractions'); s.add_argument('project'); s.add_argument('source')
    s=sub.add_parser('frequencies'); s.add_argument('project'); s.add_argument('source'); s.add_argument('--ngram',type=int,choices=range(1,6),default=1)
    s=sub.add_parser('stats'); s.add_argument('project'); s.add_argument('source',nargs='?',help='Export JSONL or directory; defaults to all exports')
    s=sub.add_parser('card'); s.add_argument('project'); s.add_argument('source')
    s=sub.add_parser('tokenizer-import',help='Copy a tokenizer + chat template into the project (HF repo id or local folder)'); s.add_argument('project'); s.add_argument('source'); s.add_argument('--name'); s.add_argument('--revision'); s.add_argument('--template',help='Override chat template file'); s.add_argument('--header'); s.add_argument('--turn-end'); s.add_argument('--eos')
    s=sub.add_parser('tokenizers',help='List imported tokenizers'); s.add_argument('project')
    tok_opts=lambda s: (s.add_argument('--tokenizer'), s.add_argument('--max-len',type=int), s.add_argument('--tools-json'), s.add_argument('--tools-mode',choices=['full','subset']), s.add_argument('--limit',type=int,default=0))
    s=sub.add_parser('tokens',help='Exact token counts, supervised tokens and over-length records for a JSONL'); s.add_argument('project'); s.add_argument('source'); tok_opts(s)
    s=sub.add_parser('mix',help='Assemble finished items by token budget from a JSON spec'); s.add_argument('project'); s.add_argument('spec')
    s=sub.add_parser('tokenize',help='Final step: write train/val ids/mask/offs for the trainer'); s.add_argument('project'); s.add_argument('source'); s.add_argument('output'); tok_opts(s); s.add_argument('--holdout',type=int); s.add_argument('--seed',type=int); s.add_argument('--subset-min',type=int); s.add_argument('--subset-max',type=int)
    s=sub.add_parser('export'); s.add_argument('project'); s.add_argument('source'); s.add_argument('--validation',required=True); s.add_argument('--allow-fail',action='store_true')
    a=p.parse_args()
    if not a.cmd: p.print_help(); return
    if a.cmd in core.STAGE_ROLES and not getattr(a,'no_preflight',False):
        try: core.run_preflight(a.run,core.STAGE_ROLES[a.cmd])
        except (RuntimeError,ValueError,OSError,KeyError,json.JSONDecodeError) as e:
            print(f'Wordfactory: {e}',file=sys.stderr); sys.exit(1)
    try:
        if a.cmd=='init': result=core.init(a.project,a.name)
        elif a.cmd=='tui':
            from .tui import run
            run(a.project); return
        elif a.cmd=='import': result=core.import_source(a.project,a.source)
        elif a.cmd=='import-hf': result=core.import_hf(a.project,a.dataset,a.split,a.subset)
        elif a.cmd=='finish':
            from .finished import register
            result=register(a.project,a.source,a.name,a.validation,a.note)
        elif a.cmd=='finished':
            from .finished import list_sets
            result=json.dumps(list_sets(a.project),ensure_ascii=False,indent=2)
        elif a.cmd=='assemble':
            from .finished import assemble
            result=assemble(a.project,a.output,a.items)
        elif a.cmd=='prepare': result=core.prepare(a.project,a.source,a.count)
        elif a.cmd=='preflight':
            roles=[a.role] if a.role else ['coordinator','generation','validation']
            lines=[]
            for role in roles:
                try: lines.append(f'{role}: {core.run_preflight(a.run,role)}')
                except RuntimeError as e: lines.append(f'{role}: FAILED: {e}')
            result='\n'.join(lines)
            if any(': FAILED:' in x for x in lines): print(result); sys.exit(1)
        elif a.cmd=='extract': result=core.extract(a.project,a.run)
        elif a.cmd=='run': result=core.execute(a.project,a.run)
        elif a.cmd=='status': result=json.dumps(core.run_status(a.run),indent=2)
        elif a.cmd=='install-profiles': result=core.install_presets(a.project)
        elif a.cmd=='profile': result=core.select_profile(a.project,a.name,a.run)
        elif a.cmd=='switch-provider': result=core.switch_provider(a.project,a.run,a.role,a.provider)
        elif a.cmd=='chat':
            from .coordinator_chat import ask
            result=ask(a.project,Path(a.message_file).read_text(encoding='utf-8') if a.message_file else sys.stdin.read())
        elif a.cmd=='apply-proposal':
            from .coordinator_chat import apply
            result=f'Applied {apply(a.project,a.proposal)} file(s)'
        elif a.cmd=='coordinate': result=core.coordinate(a.project,a.run)
        elif a.cmd=='repair-prepare':
            from .repair import prepare
            result=prepare(a.project,a.source,a.validation,not a.fail_only)
        elif a.cmd=='repair':
            from .repair import execute
            result=execute(a.project,a.run)
        elif a.cmd=='review-prepare': result=core.prepare_review(a.project,a.source)
        elif a.cmd=='review': result=core.review(a.project,a.run)
        elif a.cmd=='validate': result=core.validate(a.project,a.source,a.stage)
        elif a.cmd=='sample':
            from .sampling import sample
            result=sample(a.project,a.source,a.count,None if a.compare=='none' else a.compare)
        elif a.cmd=='contractions':
            from .contractions import propose
            result=propose(a.project,a.source)
        elif a.cmd=='frequencies': result=core.frequencies(a.project,a.source,a.ngram)
        elif a.cmd=='stats':
            from .dataset_stats import run as dataset_stats
            result=dataset_stats(a.project,a.source)
        elif a.cmd=='card':
            from .card import generate
            result=generate(a.project,a.source)
        elif a.cmd=='tokenizer-import':
            from .tokenization import import_tokenizer
            result=import_tokenizer(a.project,a.source,a.name,a.revision,a.header,a.turn_end,a.eos,a.template)
        elif a.cmd=='tokenizers':
            from .tokenization import list_tokenizers
            result='\n'.join(list_tokenizers(a.project)) or 'No tokenizers imported'
        elif a.cmd=='tokens':
            from .tokenization import count
            result=count(a.project,a.source,a.tokenizer,a.max_len,a.tools_json,a.tools_mode,a.limit)
        elif a.cmd=='mix':
            from .mix import mix
            result=mix(a.project,a.spec)
        elif a.cmd=='tokenize':
            from .tokenization import tokenize
            result=tokenize(a.project,a.source,a.output,a.tokenizer,a.max_len,a.holdout,a.seed,a.tools_json,a.tools_mode,a.subset_min,a.subset_max,a.limit)
        else: result=core.export(a.project,a.source,a.validation,a.allow_fail)
        print(result)
    except KeyboardInterrupt:
        print('Wordfactory: interrupted; completed work was saved. Inspect the run before resuming.',file=sys.stderr); sys.exit(130)
    except (ValueError,OSError,RuntimeError,KeyError,SyntaxError,json.JSONDecodeError) as e:
        print(f'Wordfactory: {e}',file=sys.stderr); sys.exit(1)
