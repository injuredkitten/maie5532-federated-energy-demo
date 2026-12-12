"""Validate the one-household-per-client assumption used by DP accounting."""
import hashlib
import json
from pathlib import Path


def checked_household_ids(values):
    """Read JSON IDs without coercion, including at the provenance boundary."""
    if not isinstance(values, list) or any(type(value) is not int for value in values):
        raise ValueError('Each client must have a unique integer household ID')
    households = set(values)
    if len(households) != len(values):
        raise ValueError('Each client must have a unique integer household ID')
    return households


def verified_manifest(data_dir):
    root = Path(data_dir).resolve()
    manifest = json.loads((root / 'manifest.json').read_text(encoding='utf-8'))
    households = checked_household_ids([item['id'] for item in manifest['clients']])
    files = set()
    for item in manifest['clients']:
        path = (root / item['file']).resolve(strict=True)
        if not path.is_relative_to(root) or not path.is_file():
            raise ValueError('Household file must be within the dataset directory')
        # Hard links as well as alternate spellings must not provide two votes.
        stat = path.stat()
        identity = (stat.st_dev, stat.st_ino) if stat.st_ino else path
        if identity in files:
            raise ValueError('Households must use distinct data files')
        files.add(identity)
        if hashlib.sha256(path.read_bytes()).hexdigest() != item['sha256']:
            raise ValueError('Dataset checksum mismatch')

    if len(households) < 3:
        raise ValueError('At least three households are required')
    return manifest
