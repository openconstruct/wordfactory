"""Conservative US-English contraction proposals, with protected spans."""
import difflib, hashlib, re
from pathlib import Path
from . import core

# Intentionally exclude ambiguous 'I have' and possessive/auxiliary 'is/has'.
RULES=((r'\bdo not\b',"don't"),(r'\bdoes not\b',"doesn't"),(r'\bdid not\b',"didn't"),(r'\bcannot\b',"can't"),(r'\bwill not\b',"won't"),(r'\bI am\b',"I'm"),(r'\bwe are\b',"we're"),(r'\byou are\b',"you're"),(r'\bthey are\b',"they're"))
PROTECTED=re.compile(r'```[\s\S]*?```|~~~[\s\S]*?~~~|`[^`\n]*`|"[^"\n]*"|“[^”]*”|(?<!\w)\'[^\'\n]+\'(?!\w)')

def contract(text):
    def apply(segment):
        for pattern,replacement in RULES:
            def replace(match):
                original=match.group()
                if original.isupper(): return replacement.upper()
                if original[0].isupper(): return replacement[0].upper()+replacement[1:]
                return replacement
            segment=re.sub(pattern,replace,segment,flags=re.I)
        return segment
    parts=[]; pos=0
    for match in PROTECTED.finditer(text):
        parts.extend((apply(text[pos:match.start()]),match.group())); pos=match.end()
    parts.append(apply(text[pos:])); return ''.join(parts)

def propose(root,source):
    source=Path(source); run=core.new_run(root,'contractions')
    def op():
        output=[]; changes=[]
        for index,row in enumerate(core.rows(source),1):
            row=dict(row)
            for key,value in core.text_fields(row):
                modified=contract(value)
                if modified!=value:
                    changes.append({'line':index,'field':key,'before':value,'after':modified,'diff':'\n'.join(difflib.unified_diff(value.splitlines(),modified.splitlines(),fromfile='original',tofile='proposed',lineterm=''))})
                    row[key]=modified
            output.append(row)
        core.jsonl(run/'proposed.jsonl',output); core.jsonl(run/'changes.jsonl',changes)
        core.dump(run/'derivation.json',{'source':str(source.resolve()),'source_sha256':core.file_hash(source),'output_sha256':core.file_hash(run/'proposed.jsonl')})
        original_job=source.parent/'job.json'
        if original_job.exists():
            job=core.read_json(original_job); job['derived_from']=str(source.resolve()); core.dump(run/'job.json',job)
        core.event(run,'proposals',source=str(source.resolve()),records=len(output),changes=len(changes)); return run
    return core.finish(run,'contractions',op)
