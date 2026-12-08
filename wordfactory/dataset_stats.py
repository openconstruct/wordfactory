"""Read-only corpus statistics for exported JSONL datasets."""
from __future__ import annotations

import math
from collections import Counter
from pathlib import Path

from . import core


def _assistant_turns(row):
    messages=row.get('messages')
    if isinstance(messages,list):
        return [message['content'] for message in messages
                if isinstance(message,dict) and message.get('role')=='assistant'
                and isinstance(message.get('content'),str) and message['content'].strip()
                and not message.get('tool_calls') and not message.get('function_call')]
    values=[]
    for key in ('chosen','rejected','answer','response','output'):
        value=row.get(key)
        if isinstance(value,str) and value.strip(): values.append(value)
    return values


def _user_turn_count(row,assistant_turns):
    messages=row.get('messages')
    if isinstance(messages,list):
        count=sum(1 for message in messages if isinstance(message,dict) and message.get('role') in ('user','human'))
        return count if count else (1 if assistant_turns else 0)
    return 1 if assistant_turns else 0


def _percentile(values,p):
    if not values: return None
    ordered=sorted(values)
    return ordered[max(0,math.ceil(p*len(ordered))-1)]


def _length_summary(values):
    if not values: return {'count':0,'mean':None,'median':None,'min':None,'max':None,'percentiles':{}}
    ordered=sorted(values)
    return {'count':len(ordered),'mean':round(sum(ordered)/len(ordered),2),'median':_percentile(ordered,.5),
            'min':ordered[0],'max':ordered[-1],
            'percentiles':{f'p{int(p*100)}':_percentile(ordered,p) for p in (.1,.25,.5,.75,.9,.95,.99)}}


def analyze(records,targets=None):
    targets=targets or {}; turn_counts=[]; response_lengths=[]; conversation_means=[]; ending_questions=0
    tool_call_depths=[]; tools_by_name=Counter()
    for row in records:
        turns=_assistant_turns(row); count=_user_turn_count(row,turns); turn_counts.append(count)
        messages=row.get('messages')
        calls=[call for message in messages if isinstance(message,dict) and message.get('role')=='assistant'
               for call in message.get('tool_calls',[]) if isinstance(call,dict)] if isinstance(messages,list) else []
        tool_call_depths.append(len(calls))
        for call in calls:
            function=call.get('function',{})
            if isinstance(function,dict) and isinstance(function.get('name'),str): tools_by_name[function['name']]+=1
        lengths=[len(turn) for turn in turns]
        response_lengths.extend(lengths)
        if lengths: conversation_means.append(sum(lengths)/len(lengths))
        ending_questions+=sum(turn.rstrip().endswith('?') for turn in turns)
    labels=('0','1','2','3-4','5-10','11+')
    buckets=Counter()
    for count in turn_counts:
        label='0' if count==0 else str(count) if count<=2 else '3-4' if count<=4 else '5-10' if count<=10 else '11+'
        buckets[label]+=1
    conversations=len(turn_counts)
    distribution={label:{'count':buckets[label],'percent':round(100*buckets[label]/conversations,2) if conversations else 0.0}
                  for label in labels}
    call_labels=('0','1','2','3','4','5+')
    call_buckets=Counter('5+' if count>=5 else str(count) for count in tool_call_depths)
    tool_call_distribution={label:{'count':call_buckets[label],'percent':round(100*call_buckets[label]/conversations,2) if conversations else 0.0}
                            for label in call_labels}
    turn_stats=_length_summary(response_lengths); conversation_stats=_length_summary([round(x,2) for x in conversation_means])
    length_bands={}
    for label,band in targets.get('assistant_turn_length_bands_percent',{}).items():
        try: lower,upper=(int(part) for part in label.split('-',1))
        except (AttributeError,TypeError,ValueError): raise ValueError(f'Invalid assistant turn length band {label!r}; use MIN-MAX characters')
        if not isinstance(band,dict): raise ValueError(f'assistant_turn_length_bands_percent.{label} must have min and max')
        minimum=band.get('min'); maximum=band.get('max')
        count=sum(lower<=length<=upper for length in response_lengths)
        percent=round(100*count/len(response_lengths),2) if response_lengths else 0.0
        length_bands[label]={'count':count,'percent':percent,'target':{'min':minimum,'max':maximum}}
    target_mean=targets.get('conversation_mean_assistant_length_chars',
                            targets.get('assistant_turn_mean_chars',{}))
    target_shape=targets.get('turn_distribution_percent',{})
    tolerance=targets.get('turn_distribution_tolerance_pp',2.0)
    checks=[]
    if target_mean and turn_stats['mean'] is not None:
        minimum=target_mean.get('min'); maximum=target_mean.get('max')
        if isinstance(minimum,(int,float)) and isinstance(maximum,(int,float)):
            actual=conversation_stats['mean'] if 'conversation_mean_assistant_length_chars' in targets else turn_stats['mean']
            metric='conversation_mean_assistant_length_chars' if 'conversation_mean_assistant_length_chars' in targets else 'assistant_turn_mean_chars'
            checks.append({'metric':metric,'target':{'min':minimum,'max':maximum},
                           'actual':actual,'within_target':minimum<=actual<=maximum})
    if isinstance(target_shape,dict):
        for label,expected in target_shape.items():
            if label not in distribution or not isinstance(expected,(int,float)): continue
            label_tolerance=(tolerance.get(label,tolerance.get('default',2.0)) if isinstance(tolerance,dict) else tolerance)
            if not isinstance(label_tolerance,(int,float)) or label_tolerance<0: raise ValueError('turn_distribution_tolerance_pp must be a non-negative number or label map')
            actual=distribution[label]['percent']; delta=round(actual-expected,2)
            checks.append({'metric':f'turn_distribution_percent.{label}','target':expected,'actual':actual,
                           'delta_percentage_points':delta,'tolerance_percentage_points':label_tolerance,
                           'within_target':abs(delta)<=label_tolerance})
    for label,band in length_bands.items():
        minimum=band['target']['min']; maximum=band['target']['max']; actual=band['percent']
        if isinstance(minimum,(int,float)) and isinstance(maximum,(int,float)) and response_lengths:
            checks.append({'metric':f'assistant_turn_length_band_percent.{label}','target':{'min':minimum,'max':maximum},
                           'actual':actual,'within_target':minimum<=actual<=maximum})
    depth_target=targets.get('tool_call_depth_4_5_percent')
    if isinstance(depth_target,dict) and conversations:
        actual=round(100*sum(4<=count<=5 for count in tool_call_depths)/conversations,2)
        minimum=depth_target.get('min'); maximum=depth_target.get('max')
        if isinstance(minimum,(int,float)) and isinstance(maximum,(int,float)):
            checks.append({'metric':'tool_call_depth_4_5_percent','target':{'min':minimum,'max':maximum},
                           'actual':actual,'within_target':minimum<=actual<=maximum})
    question_target=targets.get('question_ending_rate_percent')
    if isinstance(question_target,(int,float)) and response_lengths:
        tolerance=targets.get('question_ending_tolerance_pp',2.0)
        actual=round(100*ending_questions/len(response_lengths),2); delta=round(actual-question_target,2)
        checks.append({'metric':'question_ending_rate_percent','target':question_target,'actual':actual,
                       'delta_percentage_points':delta,'tolerance_percentage_points':tolerance,
                       'within_target':abs(delta)<=tolerance})
    return {'records':conversations,'assistant_turns':len(response_lengths),'assistant_turns_ending_question':ending_questions,
            'assistant_turn_question_rate_percent':round(100*ending_questions/len(response_lengths),2) if response_lengths else 0.0,
            'assistant_turn_length_chars':turn_stats,'conversation_mean_assistant_length_chars':conversation_stats,
            'assistant_turn_length_bands_percent':length_bands,'user_turn_distribution':distribution,
            'tool_call_depth_distribution':tool_call_distribution,'tool_calls_by_name':dict(tools_by_name),
            'target_checks':checks}


def quality_findings(records,config):
    """Dataset-level plugin for aggregate length and conversation-shape targets."""
    targets=config.get('quality_targets',{})
    if not targets: return []
    results=analyze(records,targets); findings=[]
    for check in results['target_checks']:
        if check['within_target']: continue
        if check['metric'] in ('assistant_turn_mean_chars','conversation_mean_assistant_length_chars'):
            label='Mean of per-conversation assistant-turn means' if check['metric']=='conversation_mean_assistant_length_chars' else 'Assistant-turn mean'
            message=(f"{label} is {check['actual']} characters; target is "
                     f"{check['target']['min']}–{check['target']['max']} across the dataset.")
            rule='assistant_turn_mean'
        elif check['metric']=='tool_call_depth_4_5_percent':
            message=(f"{check['actual']}% of records contain 4–5 tool calls; target is "
                     f"{check['target']['min']}–{check['target']['max']}%.")
            rule='tool_call_depth_mix'
        elif check['metric'].startswith('assistant_turn_length_band_percent.'):
            band=check['metric'].split('.',1)[1]
            message=(f"{check['actual']}% of assistant text turns are {band} characters; target is "
                     f"{check['target']['min']}–{check['target']['max']}%.")
            rule='assistant_turn_length_band'
        else:
            message=(f"{check['metric']} is {check['actual']}%; target is {check['target']}% "
                     f"(delta {check['delta_percentage_points']:+.2f} percentage points).")
            rule='conversation_turn_shape'
        findings.append({'severity':'review','rule':rule,'message':message})
    return findings


def _sources(root,source=None):
    root=Path(root).resolve()
    if source is None: paths=sorted((root/'exports').glob('*.jsonl'))
    else:
        target=Path(source)
        if not target.is_absolute() and (root/target).exists(): target=root/target
        target=target.resolve()
        paths=sorted(target.glob('*.jsonl')) if target.is_dir() else [target]
    paths=[path for path in paths if path.is_file() and path.suffix.lower()=='.jsonl']
    if not paths: raise ValueError('No exported JSONL datasets found; pass an export path or assemble a dataset first')
    return root,paths


def run(project,source=None):
    root,paths=_sources(project,source); cfg=core.config(root); run_dir=core.new_run(root,'dataset_stats')
    reports=[]
    for path in paths:
        data=list(core.rows(path)); reports.append({'file':str(path),'sha256':core.file_hash(path),'statistics':analyze(data,cfg.get('quality_targets',{}))})
    report={'project':cfg.get('name','Wordfactory project'),'targets':cfg.get('quality_targets',{}),'datasets':reports}
    core.dump(run_dir/'stats.json',report)
    lines=[f"# Dataset statistics: {report['project']}",'']
    for item in reports:
        stats=item['statistics']; lengths=stats['assistant_turn_length_chars']; conv=stats['conversation_mean_assistant_length_chars']
        lines += [f"## {Path(item['file']).name}",'',f"- Records: {stats['records']:,}",f"- Assistant turns: {stats['assistant_turns']:,}",
                  f"- Assistant turn length: mean {lengths['mean']} chars, median {lengths['median']}, p10/p90 {lengths['percentiles'].get('p10')}/{lengths['percentiles'].get('p90')}, max {lengths['max']}",
                  f"- Per-conversation mean assistant length: mean {conv['mean']} chars, median {conv['median']}, p10/p90 {conv['percentiles'].get('p10')}/{conv['percentiles'].get('p90')}",
                  f"- Assistant turns ending in a question: {stats['assistant_turn_question_rate_percent']}%",'- User-turn distribution:']
        lines.extend(f"  - {label} turns: {value['count']:,} ({value['percent']}%)" for label,value in stats['user_turn_distribution'].items())
        lines.append('- Tool-call depth distribution:')
        lines.extend(f"  - {label} calls: {value['count']:,} ({value['percent']}%)" for label,value in stats['tool_call_depth_distribution'].items())
        lines.append(f"- Tool call counts by name: {stats['tool_calls_by_name']}")
        if stats['assistant_turn_length_bands_percent']:
            lines.append(f"- Targeted assistant-turn length bands: {stats['assistant_turn_length_bands_percent']}")
        lines.append('- Target checks:')
        lines.extend(f"  - {'OK' if check['within_target'] else 'REVIEW'} {check['metric']}: actual {check['actual']}, target {check['target']}" for check in stats['target_checks'])
        lines.append('')
    core.write(run_dir/'stats.md','\n'.join(lines))
    core.event(run_dir,'dataset_stats_complete',datasets=len(reports),records=sum(item['statistics']['records'] for item in reports))
    return run_dir
