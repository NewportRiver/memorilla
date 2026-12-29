"""R2 append-only work-unit publication and streamed content inventories."""
import hashlib
import json
import os
from pathlib import Path


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def publish(path, obj):
    """Publish once; incomplete durable temporary retained after interruption."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.incomplete.' + str(os.getpid()))
    raw = canonical(obj) + b'\n'
    with tmp.open('xb') as f:
        f.write(raw)
        f.flush()
        os.fsync(f.fileno())
    # Hard-link publication is atomic and refuses replacement of existing raw data
    # where supported. Android Termux may omit os.link; after an explicit target
    # existence check, rename is the compatible atomic publication primitive.
    if path.exists():
        marker = path.with_name(path.name + '.incomplete')
        marker.write_bytes(raw)
        raise FileExistsError(path)
    if hasattr(os, 'link'):
        os.link(tmp, path)
        tmp.unlink()
    else:
        os.rename(tmp, path)
    fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
    if path.read_bytes() != raw:
        raise RuntimeError('publication reload mismatch')
    return {'path': str(path), 'file_sha256': sha(path),
            'canonical_payload_sha256': hashlib.sha256(canonical(obj)).hexdigest()}


REQUIRED = {'experiment_identity', 'protocol_version', 'input_inventory',
            'model_inventory', 'dataset_identity', 'execution_configuration',
            'resource_authorization', 'output_inventory', 'raw_results',
            'completion_state', 'pre_integrity', 'post_integrity'}


def validate_complete(unit):
    if not REQUIRED <= unit.keys() or unit['completion_state'] != 'COMPLETED':
        raise ValueError('incomplete scientific work unit')
    for key in REQUIRED:
        if unit[key] is None or unit[key] == {} or unit[key] == [] or unit[key] == '':
            raise ValueError('missing contract field: ' + key)
    for item in unit['output_inventory'] + unit['raw_results']:
        if sha(item['path']) != item['file_sha256']:
            raise ValueError('missing or changed output/raw observation')
    return True
