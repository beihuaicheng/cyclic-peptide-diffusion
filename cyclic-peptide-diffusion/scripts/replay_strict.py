"""Evaluate the four frozen paired weights without training or model selection."""
from pathlib import Path
import argparse,csv,hashlib,json,subprocess,sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--seeds',nargs='+',type=int,default=[7,42,123,2026])
    p.add_argument('--device',default='cpu')
    a=p.parse_args();out=a.out.resolve()
    if out.exists():raise FileExistsError('Use a new output directory: '+str(out))
    identity=json.loads((ROOT/'metadata/strict_checkpoint_identity.json').read_text())
    for seed in a.seeds:
        ckpt=ROOT/f'models/paired_strict/seed{seed}/best.pt'
        if hashlib.sha256(ckpt.read_bytes()).hexdigest()!=identity[str(seed)]['checkpoint_sha256']:
            raise ValueError('Frozen checkpoint mismatch: '+str(seed))
    out.mkdir(parents=True)
    rows=[]
    for seed in a.seeds:
        subprocess.run([sys.executable,str(ROOT/'paired_global/run.py'),'evaluate',
            '--checkpoint',str(ROOT/f'models/paired_strict/seed{seed}/best.pt'),
            '--prepared',str(ROOT/'data/paired_strict'),'--out',str(out/f'seed{seed}'),
            '--subset','test','--unlock-test','--allow-unverified','--samples','256',
            '--seed','1729','--device',a.device],check=True)
        m=json.loads((out/f'seed{seed}/test_metrics.json').read_text())
        reference=identity[str(seed)]
        matched=all(abs(m[k]-reference[k])<=3e-6 for k in ['mae_mean','crps'])
        rows.append(dict(seed=seed,mae=m['mae_mean'],crps=m['crps'],coverage90=m['coverage_90'],
                         width90=m['width_90'],reference_within_3e_6=matched))
    with (out/'per_seed.csv').open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
    summary={k:dict(mean=float(np.mean([r[k] for r in rows])),
                   sd=float(np.std([r[k] for r in rows],ddof=1)) if len(rows)>1 else None)
             for k in ['mae','crps','coverage90','width90']}
    result=dict(status='passed' if all(r['reference_within_3e_6'] for r in rows) else 'numerical_difference',
                seeds=a.seeds,device=a.device,n_pairs=143,draws_per_seed=256,
                aggregation='single-model mean and sample SD, not a four-model mixture',metrics=summary)
    (out/'summary.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    print(json.dumps(result,indent=2))
    if result['status']!='passed':raise SystemExit(1)
if __name__=='__main__':main()
