"""User-approved finished datasets and deterministic JSONL assembly."""
from __future__ import annotations

import json
import os
import shutil
import tempfile
import uuid
from collections import Counter
from pathlib import Path

from . import core


def _project(root):
    root = Path(root).resolve()
    if not (root / 'project.json').is_file():
        raise ValueError('Project not found; run wordfactory init first')
    (root / 'finished').mkdir(exist_ok=True)
    (root / 'finished' / 'metadata').mkdir(exist_ok=True)
    (root / 'metadata' / 'assemblies').mkdir(parents=True, exist_ok=True)
    return root


def _jsonl_name(value, default=None):
    value = str(value or default or '').strip()
    if not value:
        raise ValueError('A filename is required')
    if Path(value).name != value or value in ('.', '..'):
        raise ValueError('Use a filename, not a path')
    if value.startswith('.'):
        raise ValueError('Filenames beginning with a dot are reserved')
    suffix = '.jsonl'
    return value[:-len(suffix)] + suffix if value.lower().endswith(suffix) else value + suffix


def _atomic_copy(source, target):
    tmp = target.with_name('.' + target.name + '.' + uuid.uuid4().hex + '.tmp')
    try:
        with source.open('rb') as src, tmp.open('wb') as dst:
            shutil.copyfileobj(src, dst, length=1024 * 1024)
            dst.flush()
            os.fsync(dst.fileno())
        os.replace(tmp, target)
    finally:
        if tmp.exists():
            tmp.unlink()


def _atomic_text_target(target):
    fd, name = tempfile.mkstemp(dir=target.parent, prefix='.' + target.name + '.')
    return fd, Path(name)


def _validation_info(root, source, validation, source_hash):
    if validation is None:
        return {'status': 'user_marked_finished'}
    run = Path(validation).resolve()
    if not run.is_relative_to((root / 'runs').resolve()):
        raise ValueError('Validation run must belong to this project')
    input_path = run / 'input.json'
    findings_path = run / 'findings.jsonl'
    if not input_path.is_file() or not findings_path.is_file():
        raise ValueError('Select a completed validation run')
    meta = core.read_json(input_path)
    if meta.get('source') != str(Path(source).resolve()) or meta.get('sha256') != source_hash:
        raise ValueError('Validation run does not match this source')
    if meta.get('partial_stage') is not None:
        raise ValueError('Run all validation stages before marking data finished')
    if meta.get('rules_sha256') != core.rules_digest(root):
        raise ValueError('Validation is stale because project rules changed')
    if meta.get('findings_sha256') != core.file_hash(findings_path):
        raise ValueError('Validation findings changed after the run')
    findings = list(core.rows(findings_path))
    if not findings or any(item.get('status') != 'pass' for item in findings):
        raise ValueError('Resolve all failed or review-needed records before marking this source finished')
    return {
        'status': 'wordfactory_validated',
        'run': str(run),
        'findings_sha256': meta['findings_sha256'],
        'records': len(findings),
    }


def register(root, source, name=None, validation=None, note=''):
    """Snapshot one source into the project's finished pool."""
    root = _project(root)
    source = Path(source).resolve()
    pool = (root / 'finished').resolve()
    if not source.is_file():
        raise ValueError('Source JSONL file does not exist')
    if source.is_relative_to(pool):
        raise ValueError('This item is already in the finished pool')
    filename = _jsonl_name(name, source.name)
    target = pool / filename
    if target.exists() or target.with_suffix('.finished.json').exists():
        raise ValueError('A finished item with this name already exists')

    run = core.new_run(root, 'finish')

    def op():
        before_hash = core.file_hash(source)
        source_info_path = source.with_suffix('.source.json')
        source_info = core.read_json(source_info_path) if source_info_path.is_file() else {}
        count = 0
        total_chars = 0
        model_counts = Counter()
        repair_model_counts = Counter()
        for row in core.rows(source):
            total_chars += len(json.dumps(row, ensure_ascii=False))
            count += 1
            model_counts[row.get('_model') or source_info.get('generation_model') or 'unknown'] += 1
            if row.get('_repair_model'):
                repair_model_counts[row['_repair_model']] += 1
        if count == 0:
            raise ValueError('Cannot finish an empty JSONL file')
        validation_info = _validation_info(root, source, validation, before_hash)
        _atomic_copy(source, target)
        digest = core.file_hash(target)
        if digest != before_hash or core.file_hash(source) != before_hash:
            target.unlink(missing_ok=True)
            raise ValueError('Source changed while it was being added to the finished pool')

        tokens_path = root / 'finished' / 'metadata' / (filename + '.tokens.jsonl')
        lineage_path = root / 'finished' / 'metadata' / (filename + '.lineage.jsonl')
        source_lineage = None
        lineage_name = source_info.get('lineage_file')
        if lineage_name:
            candidate = (root / lineage_name).resolve()
            if candidate.is_relative_to(root) and candidate.is_file():
                source_lineage = candidate
        lineage_iter = iter(core.rows(source_lineage)) if source_lineage else None
        token_fd, token_tmp = _atomic_text_target(tokens_path)
        lineage_fd, lineage_tmp = _atomic_text_target(lineage_path)
        copied_count = 0
        try:
            with os.fdopen(token_fd, 'w', encoding='utf-8') as tok, os.fdopen(lineage_fd, 'w', encoding='utf-8') as lin:
                for row in core.rows(target):
                    copied_count += 1
                    compact = json.dumps(row, ensure_ascii=False)
                    tok.write(json.dumps({'line': copied_count, 'estimated_tokens_char_div_4': len(compact) // 4}, ensure_ascii=False) + '\n')
                    if lineage_iter:
                        origin = next(lineage_iter, None)
                    else:
                        origin = None
                    lin.write(json.dumps({
                        'line': copied_count,
                        'source_file': str(source),
                        'source_line': copied_count,
                        'generation_model': row.get('_model') or source_info.get('generation_model') or 'unknown',
                        'repair_model': row.get('_repair_model'),
                        'origin': origin,
                    }, ensure_ascii=False) + '\n')
                if copied_count != count or (lineage_iter and next(lineage_iter, None) is not None):
                    raise ValueError('Source lineage does not match the number of records')
                tok.flush(); os.fsync(tok.fileno())
                lin.flush(); os.fsync(lin.fileno())
            os.replace(token_tmp, tokens_path)
            os.replace(lineage_tmp, lineage_path)
        finally:
            token_tmp.unlink(missing_ok=True)
            lineage_tmp.unlink(missing_ok=True)

        record = {
            'name': filename,
            'sha256': digest,
            'records': count,
            'estimated_tokens_char_div_4': total_chars // 4,
            'token_estimate_method': 'serialized JSON characters divided by four; approximate only',
            'token_estimates_file': str(tokens_path.relative_to(root)),
            'lineage_file': str(lineage_path.relative_to(root)),
            'source': str(source),
            'source_sha256': before_hash,
            'source_provenance': source_info,
            'generation_model': source_info.get('generation_model'),
            'generation_models_by_count': dict(model_counts),
            'repair_models_by_count': dict(repair_model_counts),
            'validation': validation_info,
            'note': str(note or '').strip(),
            'finished_at': core.stamp(),
        }
        core.dump(target.with_suffix('.finished.json'), record)
        core.event(run, 'finished_item_registered', item=str(target), source=str(source), records=count, sha256=digest, status=validation_info['status'])
        return target

    return core.finish(run, 'finish', op)


def list_sets(root):
    root = Path(root).resolve()
    pool = root / 'finished'
    if not pool.is_dir():
        return []
    result = []
    for path in sorted(pool.glob('*.jsonl')):
        meta_path = path.with_suffix('.finished.json')
        if not meta_path.is_file():
            result.append({'name': path.name, 'status': 'missing metadata'})
            continue
        meta = core.read_json(meta_path)
        result.append({
            'name': path.name,
            'records': meta.get('records'),
            'status': meta.get('validation', {}).get('status', 'unknown'),
            'source': meta.get('source'),
            'sha256': meta.get('sha256'),
            'note': meta.get('note', ''),
        })
    return result


def _finished_paths(root, sources):
    pool = (root / 'finished').resolve()
    result = []
    seen = set()
    for source in sources:
        path = Path(source)
        path = (pool / path if not path.is_absolute() else path).resolve()
        if not path.is_relative_to(pool) or path.parent != pool:
            raise ValueError('Assembly accepts files from the finished pool only')
        if path in seen:
            raise ValueError(f'Duplicate finished item selected: {path.name}')
        if path.suffix.lower() != '.jsonl' or not path.is_file():
            raise ValueError(f'Finished JSONL item not found: {path}')
        seen.add(path)
        result.append(path)
    if not result:
        raise ValueError('Select at least one finished item')
    return result


def assemble(root, output_name, sources):
    """Assemble selected finished items in order into one exported JSONL."""
    root = _project(root)
    output_name = _jsonl_name(output_name)
    items = _finished_paths(root, sources)
    output = root / 'exports' / output_name
    manifest_path = output.with_suffix('.manifest.json')
    if output.exists() or manifest_path.exists():
        raise ValueError('An export with this name already exists')
    run = core.new_run(root, 'assemble')

    def op():
        item_info = []
        for path in items:
            meta_path = path.with_suffix('.finished.json')
            if not meta_path.is_file():
                raise ValueError(f'Missing finished metadata: {path.name}')
            meta = core.read_json(meta_path)
            if core.file_hash(path) != meta.get('sha256'):
                raise ValueError(f'Finished item changed since it was registered: {path.name}')
            item_info.append((path, meta))

        output.parent.mkdir(parents=True, exist_ok=True)
        assembly_meta = root / 'metadata' / 'assemblies'
        assembly_meta.mkdir(parents=True, exist_ok=True)
        tokens_path = assembly_meta / (output_name + '.tokens.jsonl')
        lineage_path = assembly_meta / (output_name + '.lineage.jsonl')
        if tokens_path.exists() or lineage_path.exists():
            raise ValueError('Assembly metadata already exists for this output name')
        temp_paths = []
        fds = []
        for target in (output, tokens_path, lineage_path):
            fd, tmp = _atomic_text_target(target)
            fds.append(fd); temp_paths.append(tmp)
        output_tmp, tokens_tmp, lineage_tmp = temp_paths
        manifest_items = []
        total_records = 0
        total_chars = 0
        all_model_counts = Counter()
        all_repair_model_counts = Counter()
        try:
            with os.fdopen(fds[0], 'w', encoding='utf-8') as out, os.fdopen(fds[1], 'w', encoding='utf-8') as tok, os.fdopen(fds[2], 'w', encoding='utf-8') as lin:
                for path, meta in item_info:
                    start = total_records + 1
                    item_count = 0
                    item_model_counts = Counter()
                    item_repair_model_counts = Counter()
                    original_lineage = None
                    lineage_name = meta.get('lineage_file')
                    if lineage_name:
                        candidate = (root / lineage_name).resolve()
                        if candidate.is_relative_to(root) and candidate.is_file():
                            original_lineage = iter(core.rows(candidate))
                    for row in core.rows(path):
                        item_count += 1
                        clean = {key: value for key, value in row.items() if not key.startswith('_')}
                        encoded = json.dumps(clean, ensure_ascii=False, allow_nan=False)
                        out.write(encoded + '\n')
                        total_records += 1
                        chars = len(encoded)
                        total_chars += chars
                        tok.write(json.dumps({'line': total_records, 'estimated_tokens_char_div_4': chars // 4}, ensure_ascii=False) + '\n')
                        origin = next(original_lineage, None) if original_lineage else None
                        model = row.get('_model') or meta.get('generation_model') or (origin or {}).get('generation_model') or 'unknown'
                        repair_model = row.get('_repair_model') or (origin or {}).get('repair_model')
                        item_model_counts[model] += 1
                        all_model_counts[model] += 1
                        if repair_model:
                            item_repair_model_counts[repair_model] += 1
                            all_repair_model_counts[repair_model] += 1
                        lin.write(json.dumps({
                            'line': total_records,
                            'finished_item': path.name,
                            'finished_line': item_count,
                            'generation_model': model,
                            'repair_model': repair_model,
                            'origin': origin,
                        }, ensure_ascii=False) + '\n')
                    if item_count != meta.get('records'):
                        raise ValueError(f'Record count changed in finished item: {path.name}')
                    if original_lineage and next(original_lineage, None) is not None:
                        raise ValueError(f'Lineage count does not match finished item: {path.name}')
                    if core.file_hash(path) != meta.get('sha256'):
                        raise ValueError(f'Finished item changed during assembly: {path.name}')
                    end = total_records
                    manifest_items.append({
                        'name': path.name,
                        'records': item_count,
                        'output_lines': [start, end],
                        'sha256': meta['sha256'],
                        'source': meta.get('source'),
                        'source_provenance': meta.get('source_provenance'),
                        'generation_model': meta.get('generation_model'),
                        'generation_models_by_count': dict(item_model_counts),
                        'repair_models_by_count': dict(item_repair_model_counts),
                        'validation': meta.get('validation'),
                    })
                    core.event(run, 'assembly_item', item=path.name, records=item_count, output_lines=[start, end], sha256=meta['sha256'])
                for f in (out, tok, lin):
                    f.flush(); os.fsync(f.fileno())
            if total_records == 0:
                raise ValueError('Selected finished items contain no records')
            output_hash = core.file_hash(output_tmp)
            manifest = {
                'created': core.stamp(),
                'output': str(output),
                'output_sha256': output_hash,
                'records': total_records,
                'estimated_tokens_char_div_4': total_chars // 4,
                'generation_models_by_count': dict(all_model_counts),
                'repair_models_by_count': dict(all_repair_model_counts),
                'token_estimate_method': 'serialized JSON characters divided by four; approximate only',
                'items': manifest_items,
                'token_estimates_file': str(tokens_path.relative_to(root)),
                'lineage_file': str(lineage_path.relative_to(root)),
            }
            os.replace(output_tmp, output)
            os.replace(tokens_tmp, tokens_path)
            os.replace(lineage_tmp, lineage_path)
            core.dump(manifest_path, manifest)
            core.event(run, 'assembly_complete', output=str(output), records=total_records, sha256=output_hash, estimated_tokens_char_div_4=total_chars // 4)
            return output
        finally:
            for fd in fds:
                try: os.close(fd)
                except OSError: pass
            for tmp in temp_paths:
                tmp.unlink(missing_ok=True)

    return core.finish(run, 'assemble', op)
