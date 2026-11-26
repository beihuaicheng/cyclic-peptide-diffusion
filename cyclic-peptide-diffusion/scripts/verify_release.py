"""Verify code and, optionally, unpacked reproduction assets (stdlib only)."""
from pathlib import Path
import argparse,hashlib,json
ROOT=Path(__file__).resolve().parents[1]
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--assets',action='store_true');a=p.parse_args()
    manifest=json.loads((ROOT/'metadata/source_manifest.json').read_text())
    count=0
    for r in manifest:
        if r['resource']=='assets' and not a.assets:continue
        path=ROOT/r['path']
        if not path.is_file():raise FileNotFoundError(str(path)+'; unpack reproduction_assets.zip into the repository root')
        if digest(path)!=r['sha256']:raise ValueError('Checksum mismatch: '+r['path'])
        count+=1
    print(json.dumps(dict(status='passed',files_verified=count,assets_verified=a.assets),indent=2))
if __name__=='__main__':main()
