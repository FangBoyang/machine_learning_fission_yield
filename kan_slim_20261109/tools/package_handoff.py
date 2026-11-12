"""Create and fully verify a portable project snapshot; excludes local runtimes."""
import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path
import stat
import zipfile

from verify_bundle import digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--name', default='kan_handoff_' + datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S'))
    args = parser.parse_args()
    if not args.name or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for c in args.name):
        raise ValueError('Archive name must use ASCII letters, digits, underscore or hyphen')
    root = Path(__file__).resolve().parents[1]
    exports = root/'exports'
    exports.mkdir(exist_ok=True)
    destination = exports/f'{args.name}.zip'
    if destination.exists():
        raise FileExistsError(destination)
    selected = [root/p for p in ('START_HERE.md','README.md','HANDOFF.md','NEXT_AGENT_PROMPT.txt','.gitignore')]
    selected.append(root/'output/pdf/kan_progress_20261028.pdf')
    reparse = getattr(stat, 'FILE_ATTRIBUTE_REPARSE_POINT', 0)
    for path in selected:
        metadata = path.stat(follow_symlinks=False)
        if path.is_symlink() or getattr(metadata,'st_file_attributes',0) & reparse:
            raise ValueError(f'Unexpected linked input: {path}')
    for folder in ('data','docs','pipeline','tools'):
        pending = [root/folder]
        while pending:
            directory = pending.pop()
            metadata = directory.stat(follow_symlinks=False)
            if directory.is_symlink() or getattr(metadata,'st_file_attributes',0) & reparse:
                raise ValueError(f'Unexpected linked directory: {directory}')
            with os.scandir(directory) as scan:
                for entry in scan:
                    if entry.name == '__pycache__' or entry.name.endswith('.pyc'):
                        continue
                    metadata = entry.stat(follow_symlinks=False)
                    if entry.is_symlink() or getattr(metadata,'st_file_attributes',0) & reparse:
                        raise ValueError(f'Unexpected linked input: {entry.path}')
                    if entry.is_dir(follow_symlinks=False):
                        pending.append(Path(entry.path))
                    elif entry.is_file(follow_symlinks=False):
                        selected.append(Path(entry.path))
    selected = sorted(set(selected))
    # Traversal rejects links/reparse points once per directory entry, avoiding
    # repeated resolution of every ancestor for tens of thousands of files.
    entries = []
    print(json.dumps({'stage':'inventory_complete','files':len(selected)}), flush=True)
    with zipfile.ZipFile(destination, 'x', compression=zipfile.ZIP_DEFLATED, compresslevel=6, allowZip64=True) as archive:
        for index, path in enumerate(selected, 1):
            before = path.stat()
            name = path.relative_to(root).as_posix()
            h = hashlib.sha256()
            size = 0
            with path.open('rb') as source, archive.open('kan/'+name, 'w', force_zip64=True) as target:
                for chunk in iter(lambda: source.read(1024*1024), b''):
                    h.update(chunk)
                    size += len(chunk)
                    target.write(chunk)
            after = path.stat()
            if before.st_size != size or after.st_size != size or before.st_mtime_ns != after.st_mtime_ns:
                raise RuntimeError(f'Input changed while packaging: {path}')
            entries.append({'path':name,'bytes':size,'sha256':h.hexdigest()})
            if index % 5000 == 0:
                print(json.dumps({'stage':'compressing','files_done':index,'files_total':len(selected)}), flush=True)
        manifest = {'schema_version':1, 'created_at':datetime.now(timezone(timedelta(hours=8))).isoformat(),
                    'archive_root':'kan', 'file_count':len(entries),
                    'uncompressed_bytes':sum(e['bytes'] for e in entries),
                    'excluded':['.venv','.cache','__pycache__','exports','personal agent configuration and chat logs'],
                    'files':entries}
        manifest_bytes = json.dumps(manifest, ensure_ascii=False, indent=2).encode('utf-8')
        (root/'BUNDLE_MANIFEST.json').write_bytes(manifest_bytes)
        archive.writestr('kan/BUNDLE_MANIFEST.json', manifest_bytes)
    with zipfile.ZipFile(destination) as archive:
        if len(archive.namelist()) != len(entries)+1 or len(set(archive.namelist())) != len(entries)+1:
            raise RuntimeError('Unexpected archive entries')
        for index, entry in enumerate(entries, 1):
            h = hashlib.sha256()
            with archive.open('kan/'+entry['path']) as stream:
                for chunk in iter(lambda: stream.read(1024*1024), b''):
                    h.update(chunk)
            if h.hexdigest() != entry['sha256']:
                raise RuntimeError(f'Archive verification failed: {entry["path"]}')
            if index % 5000 == 0:
                print(json.dumps({'stage':'verifying','files_done':index,'files_total':len(entries)}), flush=True)
        if archive.read('kan/BUNDLE_MANIFEST.json') != manifest_bytes:
            raise RuntimeError('Archive manifest mismatch')
    checksum = digest(destination)
    destination.with_suffix('.zip.sha256').write_text(checksum+'  '+destination.name+'\n', encoding='ascii')
    print(json.dumps({'archive':str(destination), 'sha256':checksum, 'files':len(entries),
                      'archive_bytes':destination.stat().st_size,
                      'uncompressed_bytes':manifest['uncompressed_bytes'],
                      'verification':'all archived files SHA256 matched'}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
