"""Create a verified ZIP revision, copying unchanged compressed records verbatim.

Only explicitly listed files are replaced/added; original archive stays intact.
This avoids recompressing GB of unchanged numerical results for a report edit.
"""
import argparse
import copy
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import zipfile
from verify_bundle import digest

ROOT=Path(__file__).resolve().parents[1]

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base',type=Path,required=True)
    parser.add_argument('--name',required=True)
    parser.add_argument('--file',action='append',required=True)
    args=parser.parse_args()
    if not args.name or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for c in args.name):
        raise ValueError('Use an ASCII archive name')
    destination=ROOT/'exports'/f'{args.name}.zip'
    if destination.exists():raise FileExistsError(destination)
    changes={}
    for value in args.file:
        path=(ROOT/value).resolve()
        if not path.is_relative_to(ROOT) or not path.is_file() or path.is_symlink():
            raise ValueError(value)
        changes[path.relative_to(ROOT).as_posix()]=path
    with zipfile.ZipFile(args.base) as original:
        manifest=json.loads(original.read('kan/BUNDLE_MANIFEST.json'))
        entries={row['path']:row for row in manifest['files']}
        infos=original.infolist()
        if len({i.filename for i in infos})!=len(infos):raise ValueError('Duplicate base names')
        physical=sorted(infos,key=lambda i:i.header_offset)
        ends={info.filename:(physical[n+1].header_offset if n+1<len(physical) else original.start_dir)
              for n,info in enumerate(physical)}
        for relative,path in changes.items():
            entries[relative]={'path':relative,'bytes':path.stat().st_size,'sha256':digest(path)}
        manifest.update(created_at=datetime.now(timezone(timedelta(hours=8))).isoformat(),
            file_count=len(entries),uncompressed_bytes=sum(row['bytes'] for row in entries.values()),
            files=[entries[k] for k in sorted(entries)],base_archive=args.base.name,
            revision='Parity and baseline decomposition emphasized; no model changes')
        manifest_bytes=json.dumps(manifest,ensure_ascii=False,indent=2).encode('utf-8')
        written=set()
        with args.base.open('rb') as source, zipfile.ZipFile(destination,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=6,allowZip64=True) as target:
            for info in infos:
                if info.filename=='kan/BUNDLE_MANIFEST.json':continue
                relative=info.filename.removeprefix('kan/')
                if relative not in entries:raise ValueError(info.filename)
                if relative in changes:
                    target.write(changes[relative],info.filename)
                else:
                    source.seek(info.header_offset)
                    remaining=ends[info.filename]-info.header_offset
                    if remaining<=0:raise ValueError('Invalid ZIP record interval')
                    record=copy.copy(info)
                    record.header_offset=target.fp.tell()
                    while remaining:
                        chunk=source.read(min(1024*1024,remaining))
                        if not chunk:raise EOFError(info.filename)
                        target.fp.write(chunk);remaining-=len(chunk)
                    # CPython zipfile's writer metadata must describe the copied
                    # local record; close() rebuilds a fresh central directory.
                    target.filelist.append(record)
                    target.NameToInfo[record.filename]=record
                    target.start_dir=target.fp.tell()
                    target._didModify=True
                written.add(relative)
            for relative in sorted(set(changes)-written):
                target.write(changes[relative],'kan/'+relative)
            target.writestr('kan/BUNDLE_MANIFEST.json',manifest_bytes)
    print(json.dumps({'stage':'revision_written','files':len(entries),'changed_or_added':len(changes)}),flush=True)
    with zipfile.ZipFile(destination) as archive:
        names=archive.namelist()
        assert len(names)==len(set(names))==len(entries)+1
        for index,row in enumerate(manifest['files'],1):
            h=hashlib.sha256();size=0
            with archive.open('kan/'+row['path']) as stream:
                for chunk in iter(lambda:stream.read(1024*1024),b''):
                    h.update(chunk);size+=len(chunk)
            if h.hexdigest()!=row['sha256'] or size!=row['bytes']:
                raise RuntimeError('Verification failed: '+row['path'])
            if index%10000==0:print(json.dumps({'stage':'verified','files':index}),flush=True)
        assert archive.read('kan/BUNDLE_MANIFEST.json')==manifest_bytes
    for relative,path in changes.items():
        if digest(path)!=entries[relative]['sha256']:raise RuntimeError('Changed during packaging: '+relative)
    (ROOT/'BUNDLE_MANIFEST.json').write_bytes(manifest_bytes)
    checksum=digest(destination)
    destination.with_suffix('.zip.sha256').write_text(checksum+'  '+destination.name+'\n',encoding='ascii')
    print(json.dumps({'archive':str(destination),'bytes':destination.stat().st_size,
        'files':len(entries),'sha256':checksum,'verification':'all archived files SHA256 matched'},indent=2),flush=True)

if __name__=='__main__':main()
