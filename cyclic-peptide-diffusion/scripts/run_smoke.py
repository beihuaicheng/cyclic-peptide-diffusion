"""Synthetic tests only; no benchmark data or trained weights required."""
from pathlib import Path
import subprocess,sys
ROOT=Path(__file__).resolve().parents[1]
for branch in ['paired_global','paired_local']:
    subprocess.run([sys.executable,str(ROOT/branch/'tests/smoke_test.py'),
                    '--out',str(ROOT/'checks'/branch)],cwd=ROOT,check=True)
subprocess.run([sys.executable,str(ROOT/'tests/smoke_absolute.py')],cwd=ROOT,check=True)
print('All three synthetic core checks passed.')
