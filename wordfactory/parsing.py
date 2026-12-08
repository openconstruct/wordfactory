"""Tolerant extraction of JSON objects from model output.

Models wrap answers in Markdown fences, pretty-print objects across lines, or
add a sentence before or after. These helpers recover the top-level JSON
objects while leaving every content check to the caller, and raise
FormatError (a retryable category) when the output is unusable.
"""
from __future__ import annotations
import json


class FormatError(ValueError):
    """Model output could not be parsed into the requested shape."""
    category = 'format'


def json_objects(text):
    """Return the top-level JSON objects found in text, in order.

    Scans for '{', decodes greedily, and resumes after each decoded object, so
    nested objects are never reported separately when their parent decodes.
    Arrays of objects at top level are flattened, which tolerates a model that
    returns `[{...}, {...}]` instead of JSONL.
    """
    if not isinstance(text, str):
        raise FormatError('Model output is not text')
    decoder = json.JSONDecoder(); found = []; i = 0; n = len(text)
    while i < n:
        brace = text.find('{', i); bracket = text.find('[', i)
        candidates = [x for x in (brace, bracket) if x >= 0]
        if not candidates:
            break
        start = min(candidates)
        try:
            value, end = decoder.raw_decode(text, start)
        except json.JSONDecodeError:
            i = start + 1; continue
        if isinstance(value, dict):
            found.append(value)
        elif isinstance(value, list) and value and all(isinstance(x, dict) for x in value):
            found.extend(value)
        else:
            # A bare list of scalars, or [] inside prose; not a record.
            i = start + 1; continue
        i = end
    return found


def records(text, required=(), id_field=None, expected_ids=None, count=None, what='record'):
    """Parse JSONL-ish output into dicts and check the structural contract.

    required: keys each object must contain.
    id_field/expected_ids: every expected id must appear exactly once.
    count: exact number of objects expected.
    """
    objects = json_objects(text)
    if required:
        objects = [o for o in objects if all(k in o for k in required)] or objects
        bad = [o for o in objects if not all(k in o for k in required)]
        if bad:
            missing = sorted(set(required) - set(bad[0]))
            raise FormatError(f'Each {what} must contain {list(required)}; one was missing {missing}')
    if not objects:
        raise FormatError(f'Response contained no JSON {what} objects')
    if id_field is not None and expected_ids is not None:
        expected = set(expected_ids)
        ids = [o.get(id_field) for o in objects]
        unknown = sorted({str(x) for x in ids if x not in expected})
        dupes = sorted({str(x) for x in ids if ids.count(x) > 1})
        missing = sorted(expected - set(ids))
        if unknown or dupes or missing:
            raise FormatError(f'Return each {id_field} exactly once; missing={missing[:10]}, '
                              f'unknown={unknown[:10]}, duplicated={dupes[:10]}')
    if count is not None and len(objects) != count:
        raise FormatError(f'Expected {count} {what} object(s), received {len(objects)}')
    return objects


def single(text, required=(), what='object'):
    """Return the one object that carries the required keys."""
    objects = json_objects(text)
    matching = [o for o in objects if all(k in o for k in required)]
    if not matching:
        raise FormatError(f'Return one JSON {what} with keys {list(required)}')
    if len(matching) > 1 and any(m != matching[0] for m in matching[1:]):
        raise FormatError(f'Return exactly one JSON {what}; received {len(matching)}')
    return matching[0]
