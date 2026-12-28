"""Restore six-task model delta into a clean directory, verifying all SHA256 values."""
import argparse
import hashlib
from pathlib import Path
import tempfile
import zipfile
from cblue_project.remaining_tasks import read_records
from cblue_project.data import sha256
p=argparse.ArgumentParser();p.add_argument('--manifest',type=Path,required=True)
p.add_argument('--destination',type=Path,required=True);a=p.parse_args()
m=read_records(a.manifest);root=a.manifest.parent
if a.destination.exists() and any(a.destination.iterdir()):raise ValueError('Destination must be empty')
with tempfile.TemporaryDirectory() as temporary:
    archive=Path(temporary)/'models.zip'
    with archive.open('wb') as out:
        for row in m['parts']:
            if Path(row['filename']).name!=row['filename']:raise ValueError('Invalid part path')
            part=root/row['filename']
            if part.stat().st_size!=row['bytes'] or sha256(part)!=row['sha256']:raise ValueError('Part checksum mismatch')
            with part.open('rb') as f:
                while block:=f.read(1024*1024):out.write(block)
    if sha256(archive)!=m['archive_sha256']:raise ValueError('Combined archive checksum mismatch')
    with zipfile.ZipFile(archive) as z:
        if set(z.namelist())!=set(m['files']):raise ValueError('Archive inventory mismatch')
        for name,row in m['files'].items():
            rel=Path(name)
            if rel.is_absolute() or '..' in rel.parts or rel.parts[:2]!=('artifacts','alltasks_20261030'):raise ValueError('Unsafe member path')
            if z.getinfo(name).file_size!=row['bytes']:raise ValueError('Member size mismatch')
            target=a.destination/rel;target.parent.mkdir(parents=True,exist_ok=True)
            with z.open(name) as source,target.open('wb') as out:
                while block:=source.read(1024*1024):out.write(block)
            if sha256(target)!=row['sha256']:raise ValueError('Member checksum mismatch')
print({'all_file_hashes_verified':True,'restored_files':len(m['files'])})
