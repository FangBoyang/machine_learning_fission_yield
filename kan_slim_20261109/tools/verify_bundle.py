"""Verify an extracted handoff using only the Python standard library."""
import argparse
import hashlib
import json
from pathlib import Path


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    root = args.root.resolve()
    manifest = json.loads((root/'BUNDLE_MANIFEST.json').read_text(encoding='utf-8'))
    failures = []
    for entry in manifest['files']:
        path = (root / entry['path']).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            failures.append(f'Missing or invalid path: {entry["path"]}')
        elif path.stat().st_size != entry['bytes'] or digest(path) != entry['sha256']:
            failures.append(f'Content mismatch: {entry["path"]}')
    if failures:
        print('\n'.join(failures))
        raise SystemExit(1)
    print(f'OK: {len(manifest["files"])} files verified by SHA256.')


if __name__ == '__main__':
    main()
