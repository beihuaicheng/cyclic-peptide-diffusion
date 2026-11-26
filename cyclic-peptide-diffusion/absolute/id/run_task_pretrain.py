"""Source supervised full-diffusion pretraining versus target-only training."""
import argparse
import json
from pathlib import Path
import pandas as pd
from rdkit import rdBase
from mcdb.engine import train, evaluate, dump_json, sha256
from ensemble import ensemble

ROOT = Path(__file__).resolve().parent
METRICS = ['mse', 'mae', 'rmse', 'r2', 'pcc', 'scc', 'crps', 'coverage_90', 'width_90']


def audit():
    expected = json.loads((ROOT / 'input_integrity.json').read_text())
    if rdBase.rdkitVersion != expected['rdkit']:
        raise ValueError('Use the audited RDKit version: ' + expected['rdkit'])
    for name, digest in expected['files'].items():
        if sha256(ROOT / name) != digest:
            raise ValueError('Bundled input differs: ' + name)
    return expected


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', required=True)
    p.add_argument('--device', default='cuda')
    p.add_argument('--seeds', nargs='+', type=int, default=[7, 42, 123, 2026])
    p.add_argument('--pretrain-epochs', type=int, default=100)
    p.add_argument('--epochs', type=int, default=200)
    a = p.parse_args()
    if min(a.epochs, a.pretrain_epochs) < 1 or len(set(a.seeds)) != len(a.seeds):
        raise ValueError('Positive epochs and distinct seeds required')
    inputs = audit()
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=False)
    target = ROOT / 'data/id'
    source = ROOT / 'data/external/prepared'
    target_train = pd.read_csv(target / 'train.csv', usecols=['target'])
    reference = dict(mean=float(target_train.target.mean()), scale=float(target_train.target.std(ddof=0)))
    base = json.loads((ROOT / 'historical_config.json').read_text())
    status = dict(status='running', test_evaluated=False, seeds=a.seeds,
                  transfer='strict entire state_dict; all parameters trainable; fresh optimizer',
                  normalization_reference='target train labels only', input_integrity=inputs,
                  normalization=reference, pretrain_epochs=a.pretrain_epochs, target_epochs=a.epochs,
                  comparison_limit='Source pretraining adds optimizer updates; not a compute-matched causal attribution.')
    dump_json(status, out / 'status.json')
    rows = []
    try:
        for seed in a.seeds:
            cfg = dict(base, seed=seed, device=a.device, encoder_kind='original',
                       normalization_reference=reference)
            pretrain = out / ('source_pretrain_seed%d' % seed)
            print('START source_pretrain seed=%d' % seed, flush=True)
            train(source, pretrain, dict(cfg, epochs=a.pretrain_epochs))
            for group in ('target_only', 'task_pretrained'):
                current = dict(cfg, epochs=a.epochs)
                if group == 'task_pretrained':
                    current['full_model_checkpoint'] = str(pretrain / 'best.pt')
                run = out / ('%s_seed%d' % (group, seed))
                print('START %s seed=%d' % (group, seed), flush=True)
                train(target, run, current)
                met = evaluate(target, run / 'best.pt', run / 'val_eval', samples=256, device=a.device)
                rows.append(dict(group=group, seed=seed, **{k: met[k] for k in METRICS}))
                pd.DataFrame(rows).to_csv(out / 'validation_per_seed.csv', index=False)
        frame = pd.DataFrame(rows)
        summary = frame.groupby('group')[METRICS].agg(['mean', 'std'])
        summary.to_csv(out / 'validation_summary.csv')
        changes = []
        for metric in METRICS:
            pairs = frame.pivot(index='seed', columns='group', values=metric)
            delta = pairs.task_pretrained - pairs.target_only
            changes.append(dict(metric=metric, mean_change=float(delta.mean()),
                                std_change=float(delta.std(ddof=1)) if len(delta) > 1 else None,
                                n_seeds=len(delta)))
        dump_json(dict(subset='val', test_used=False,
                       comparison='task_pretrained_minus_target_only', changes=changes),
                  out / 'paired_changes.json')
        for group in ('target_only', 'task_pretrained'):
            ensemble([out / ('%s_seed%d/val_eval' % (group, seed)) for seed in a.seeds],
                     out / (group + '_ensemble'))
        print(summary.to_string(), flush=True)
    except Exception:
        status['status'] = 'failed'
        dump_json(status, out / 'status.json')
        raise
    status['status'] = 'completed'
    dump_json(status, out / 'status.json')


if __name__ == '__main__':
    main()
