"""Tool-call schema and transcript checks for tool-calling SFT records."""
from __future__ import annotations

import re


SPECS = {
    'Read': ({'path': 'str'}, {'offset': 'int', 'limit': 'int'}),
    'Write': ({'path': 'str', 'content': 'str'}, {}),
    'Edit': ({'path': 'str', 'old': 'str', 'new': 'str'}, {'replace_all': 'bool'}),
    'Glob': ({'pattern': 'str'}, {'path': 'str'}),
    'Grep': ({'pattern': 'str'}, {'path': 'str', 'glob': 'str', 'type': 'str',
        'output_mode': 'str', 'before': 'int', 'after': 'int', 'context': 'int',
        'head_limit': 'int', 'offset': 'int', 'ignore_case': 'bool',
        'line_numbers': 'bool', 'multiline': 'bool'}),
    'Bash': ({'argv': 'strlist'}, {'cwd': 'str', 'timeout_s': 'number'}),
    'WebSearch': ({'query': 'str'}, {'count': 'int'}),
    'WebFetch': ({'url': 'str'}, {'max_chars': 'int'}),
    'GmailSearch': ({}, {'query': 'str', 'max_results': 'int'}),
    'GmailRead': ({'id': 'str'}, {}),
    'GmailSend': ({'to': 'str', 'subject': 'str', 'body': 'str'}, {'thread_id': 'str'}),
    'GmailDraft': ({'to': 'str', 'subject': 'str', 'body': 'str'}, {'thread_id': 'str'}),
    'CalendarList': ({}, {'calendar_id': 'str', 'max_results': 'int'}),
    'CalendarCreate': ({'summary': 'str', 'start': 'str', 'end': 'str'},
        {'calendar_id': 'str', 'description': 'str'}),
    'BloggerPost': ({'title': 'str', 'content_html': 'str'}, {'draft': 'bool'}),
    'ChatRead': ({'space': 'str'}, {'page_size': 'int'}),
    'ChatSend': ({'space': 'str', 'text': 'str'}, {'thread': 'str'}),
    'mcp__memory__memory_search': ({'query': 'str'}, {'limit': 'int'}),
    'mcp__memory__memory_add': ({'text': 'str'}, {'extract': 'bool', 'metadata': 'object',
        'idempotency_key': 'str', 'guard': 'bool'}),
    'mcp__memory__memory_list': ({}, {'limit': 'int'}),
    'mcp__memory__memory_delete': ({'memory_id': 'str'}, {}),
    'mcp__mem2__mem2_search': ({'query': 'str'}, {'limit': 'int', 'date_from': 'date', 'date_to': 'date'}),
    'mcp__mem2__mem2_list_dates': ({}, {}),
    'mcp__mem2__mem2_get_chunk': ({'source_file': 'str', 'chunk_index': 'int'}, {}),
}


def _matches(value, kind):
    if kind == 'str': return isinstance(value, str)
    if kind == 'int': return type(value) is int
    if kind == 'bool': return type(value) is bool
    if kind == 'number': return type(value) in (int, float)
    if kind == 'object': return isinstance(value, dict)
    if kind == 'strlist': return isinstance(value, list) and all(isinstance(item, str) for item in value)
    if kind == 'date': return isinstance(value, str) and re.fullmatch(r'\d{4}-\d{2}-\d{2}', value) is not None
    return False


def _check_call(call, location):
    problems = []
    if not isinstance(call, dict): return [f'{location} must be an object']
    if call.get('type') != 'function': problems.append(f'{location}.type must be function')
    function = call.get('function')
    if not isinstance(function, dict): return problems + [f'{location}.function must be an object']
    name = function.get('name')
    if name not in SPECS: return problems + [f'{location} uses unknown tool {name!r}']
    args = function.get('arguments')
    if not isinstance(args, dict): return problems + [f'{location} arguments must be a native JSON object']
    required, optional = SPECS[name]
    for key, kind in required.items():
        if key not in args: problems.append(f'{location} {name} is missing required argument {key}')
        elif not _matches(args[key], kind): problems.append(f'{location} {name}.{key} must be {kind}')
    for key, value in args.items():
        if key not in required and key not in optional: problems.append(f'{location} {name} has unknown argument {key}')
        elif key in optional and not _matches(value, optional[key]): problems.append(f'{location} {name}.{key} must be {optional[key]}')
    if name == 'Grep' and 'output_mode' in args and args['output_mode'] not in ('content', 'files_with_matches', 'count'):
        problems.append(f'{location} Grep.output_mode must be content, files_with_matches, or count')
    return problems


def validate(record, config):
    problems = []
    if not isinstance(record, dict) or set(record) != {'messages'}:
        return [{'severity': 'fail', 'rule': 'tool_record_shape', 'message': 'Tool-SFT records must have only the top-level messages key.'}]
    messages = record.get('messages')
    if not isinstance(messages, list) or not messages:
        return [{'severity': 'fail', 'rule': 'tool_record_shape', 'message': 'messages must be a nonempty list.'}]
    if not isinstance(messages[0], dict) or messages[0].get('role') != 'user':
        problems.append('Conversation must begin with a user message.')
    pending = []
    saw_user = False
    for index, message in enumerate(messages):
        place = f'message {index + 1}'
        if not isinstance(message, dict):
            problems.append(f'{place} must be an object.')
            continue
        role = message.get('role')
        if role in ('system', 'developer'):
            problems.append(f'{place} uses role {role}; runtime injects system tool schemas, so training records omit them.')
        if role == 'user':
            saw_user = True
            if set(message) != {'role', 'content'} or not isinstance(message.get('content'), str):
                problems.append(f'{place} user messages contain only string role and content.')
        elif role == 'assistant':
            calls = message.get('tool_calls')
            if calls is not None:
                if not set(message)<= {'role','content','tool_calls'}:
                    problems.append(f'{place} assistant tool-call messages may contain only role, content, and tool_calls.')
                if not isinstance(calls, list) or not calls:
                    problems.append(f'{place} tool_calls must be a nonempty list.')
                else:
                    if pending: problems.append(f'{place} starts new tool calls before previous results arrived.')
                    for call_index, call in enumerate(calls, 1):
                        problems.extend(_check_call(call, f'{place} tool call {call_index}'))
                        function = call.get('function', {}) if isinstance(call, dict) else {}
                        pending.append({'id': call.get('id') if isinstance(call, dict) else None,
                                        'name': function.get('name') if isinstance(function, dict) else None})
                if message.get('content') not in ('', None) and not isinstance(message.get('content'), str):
                    problems.append(f'{place} assistant content must be text or empty when tool_calls are present.')
            elif pending:
                problems.append(f'{place} assistant response arrived before all pending tool results.')
            if 'tool_calls' not in message:
                if set(message) != {'role','content'} or not isinstance(message.get('content'), str):
                    problems.append(f'{place} final assistant messages contain only string role and content.')
        elif role == 'tool':
            if not set(message)<= {'role','content','tool_call_id','name'}:
                problems.append(f'{place} tool result has fields outside the tool transcript schema.')
            if not isinstance(message.get('content'), str) or not message.get('content'):
                problems.append(f'{place} tool result must be a nonempty string.')
            if not pending:
                problems.append(f'{place} has a tool result with no preceding call.')
            else:
                expected = pending.pop(0)
                call_id = message.get('tool_call_id')
                if call_id is not None and expected['id'] is not None and call_id != expected['id']:
                    problems.append(f'{place} tool_call_id does not match the preceding call order.')
                if message.get('name') is not None and expected['name'] is not None and message['name'] != expected['name']:
                    problems.append(f'{place} tool name does not match the preceding call order.')
        else:
            problems.append(f'{place} has unsupported role {role!r}.')
        if pending and role not in ('assistant', 'tool'):
            problems.append(f'{place} interrupts pending tool results.')
    if pending: problems.append(f'{len(pending)} tool call(s) have no matching tool result.')
    if not saw_user: problems.append('Conversation needs a user message.')
    final = messages[-1] if isinstance(messages[-1], dict) else {}
    if final.get('role') != 'assistant' or not isinstance(final.get('content'), str) or not final.get('content').strip() or final.get('tool_calls'):
        problems.append('Conversation must end with a nonempty assistant answer after its tool results.')
    return [{'severity': 'fail', 'rule': 'tool_transcript', 'message': problem} for problem in problems]


def validate_dataset(records, config):
    from wordfactory.dataset_stats import quality_findings
    return quality_findings(records, config)
