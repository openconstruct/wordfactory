"""Context compaction primitives; original transcripts remain authoritative."""
import json
from pathlib import Path
from .core import write, event

def compact(messages, summary, keep_last=6):
    if keep_last < 1: raise ValueError('keep_last must be positive')
    if len(messages) <= keep_last: return list(messages)
    if not summary.strip(): raise ValueError('A handover summary is required')
    return [{'role':'system','content':'Earlier context handover:\n'+summary.strip()}]+messages[-keep_last:]

def save(run,messages,summary,keep_last=6):
    run=Path(run); folder=run/'compactions'; folder.mkdir(parents=True,exist_ok=True)
    number=len(list(folder.glob('*.original.json')))+1; prefix=folder/f'{number:04d}'
    reduced=compact(messages,summary,keep_last)
    write(str(prefix)+'.original.json',json.dumps(messages,ensure_ascii=False,indent=2)+'\n')
    write(str(prefix)+'.context.json',json.dumps(reduced,ensure_ascii=False,indent=2)+'\n')
    event(run,'compaction',original=str(prefix)+'.original.json',context=str(prefix)+'.context.json',original_chars=len(json.dumps(messages)),context_chars=len(json.dumps(reduced)))
    return reduced

def summarize_in_chunks(history,summarize,run,max_chars=32000):
    """Carry a handover across bounded pieces; never discard original context."""
    if type(max_chars) is not int or max_chars<1: raise ValueError('Compaction context limit must be positive')
    raw=json.dumps(history,ensure_ascii=False); chunk_size=max(1024,max_chars//2); handover=''
    folder=Path(run)/'compactions'; folder.mkdir(parents=True,exist_ok=True)
    for i,start in enumerate(range(0,len(raw),chunk_size),1):
        chunk=raw[start:start+chunk_size]
        prompt=('Update the factual handover using the next sequential piece of history. '
                'Preserve decisions, constraints, exact identifiers and unresolved work. '
                'The history may be a fragment of serialized JSON. Do not invent details.\n'
                'Previous handover:\n'+(handover or '(none)')+'\nNext history fragment:\n'+chunk)
        handover=summarize(prompt,i).strip()
        if not handover: raise ValueError('Compaction returned an empty handover')
        if len(handover)>max(4096,max_chars): raise ValueError('Compaction handover exceeds its context budget')
        write(folder/f'handover-{i:04d}-{len(list(folder.glob("handover-*.md")))+1:04d}.md',handover+'\n')
        event(run,'compaction_chunk',index=i,input_chars=len(prompt),output_chars=len(handover))
    return handover
