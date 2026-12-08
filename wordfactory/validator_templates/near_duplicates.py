"""Review likely near-duplicate input prompts using hashed word shingles."""
from __future__ import annotations

import hashlib
import math
import re
import unicodedata
from collections import Counter, defaultdict


OUTPUT_KEYS={'answer','chosen','completion','output','rejected','response','result'}
INPUT_KEYS=('prompt','input','instruction','question','subject','body','email','text','source','description','message')


def _strings(value):
    if isinstance(value,str): return [value]
    if isinstance(value,dict): return [text for key,item in value.items() if not str(key).startswith('_') for text in _strings(item)]
    if isinstance(value,list): return [text for item in value for text in _strings(item)]
    return []


def _comparison_text(record):
    messages=record.get('messages')
    if isinstance(messages,list):
        inputs=[message.get('content','') for message in messages
                if isinstance(message,dict) and message.get('role') in ('user','human')]
        return ' '.join(text for text in inputs if isinstance(text,str))
    keyed=[]
    for key in INPUT_KEYS:
        if key in record: keyed.extend(_strings(record[key]))
    if keyed: return ' '.join(keyed)
    return ' '.join(text for key,value in record.items() if key.lower() not in OUTPUT_KEYS and not key.startswith('_') for text in _strings(value))


def _shingles(text,size):
    normalized=unicodedata.normalize('NFKC',text).casefold()
    words=re.findall(r"[\w]+(?:['’][\w]+)?",normalized)
    if len(words)<size: return None
    result=set()
    for index in range(len(words)-size+1):
        token='\x1f'.join(words[index:index+size]).encode('utf-8')
        result.add(int.from_bytes(hashlib.blake2b(token,digest_size=8).digest(),'big'))
    return result


def validate(record,config):
    return []


def validate_dataset(records,config):
    options=config.get('near_duplicates',{})
    if options.get('enabled',True) is False: return []
    threshold=options.get('threshold',0.85); shingle_size=options.get('shingle_words',3)
    min_words=options.get('min_words',8); max_records=options.get('max_records',20000); max_findings=options.get('max_findings',500)
    if type(threshold) not in (int,float) or not 0.5<=threshold<1: raise ValueError('near_duplicates.threshold must be between 0.5 and 1')
    if type(shingle_size) is not int or shingle_size<1: raise ValueError('near_duplicates.shingle_words must be a positive integer')
    if type(min_words) is not int or min_words<1 or type(max_records) is not int or max_records<1 or type(max_findings) is not int or max_findings<1: raise ValueError('near_duplicates limits must be positive integers')
    if len(records)>max_records:
        return [{'severity':'warning','rule':'near_duplicate_scan_skipped',
                 'message':f'Near-duplicate scan skipped: {len(records)} records exceeds configured max_records={max_records}.'}]
    shingles=[]; skipped=[]; frequencies=Counter()
    for line,record in enumerate(records,1):
        text=_comparison_text(record); words=re.findall(r"[\w]+(?:['’][\w]+)?",unicodedata.normalize('NFKC',text).casefold())
        if len(words)<min_words:
            shingles.append(None); skipped.append(line); continue
        value=_shingles(text,shingle_size)
        shingles.append(value)
        if value: frequencies.update(value)
    index=defaultdict(list); findings=[]
    for current,value in enumerate(shingles):
        if not value: continue
        ordered=sorted(value,key=lambda item:(frequencies[item],item))
        prefix_length=min(len(ordered),max(1,len(ordered)-math.ceil(threshold*len(ordered))+1))
        candidates=set()
        for token in ordered[:prefix_length]: candidates.update(index[token])
        for previous in sorted(candidates):
            other=shingles[previous]
            intersection=len(value & other); similarity=intersection/(len(value)+len(other)-intersection)
            if similarity>=threshold:
                findings.append({'severity':'review','rule':'near_duplicate',
                                 'message':f'Possible near-duplicate input at line {current+1} versus line {previous+1} ({similarity:.3f} Jaccard on {shingle_size}-word shingles).'})
                if len(findings)>=max_findings:
                    findings.append({'severity':'warning','rule':'near_duplicate_findings_truncated',
                                     'message':f'Near-duplicate result limit max_findings={max_findings} was reached; additional matches may be unlisted.'})
                    return findings
        for token in ordered[:prefix_length]: index[token].append(current)
    return findings
