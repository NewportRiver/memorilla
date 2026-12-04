"""Model-independent integrity check before loading owner-generated checkpoints.
A digest is integrity evidence, not authentication of an untrusted pickle.
"""
import hashlib
from pathlib import Path

def verified_bytes(path, expected_sha256):
    data=Path(path).read_bytes()
    if hashlib.sha256(data).hexdigest()!=expected_sha256:
        raise ValueError('checkpoint integrity mismatch')
    return data
