"""Fixed scaffold OOD and OR Cliff test evaluation of validation-selected continued models."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from mcdb.engine import dump_json, sha256, evaluate
from run_benchmarks import ROOT, METRICS, GROUPS, audit
from test_helpers import test_ensemble


def freeze(run_root, scenarios):
    checkpoints = {}
    for name in scenarios:
        directory = run_root / name
        status = json.loads((directory / 'status.json').read_text())
        if status['status'] != 'completed' or status['test_evaluated'] is not False:
            raise ValueError('Need completed validation-only training: ' + name)
        if sorted(status['seeds']) != [7, 42, 123, 2026]:
            raise ValueError('Need the four completed seeds 7/42/123/2026')
        target = ROOT / 'data' / name
        manifest = json.loads((target / 'manifest.json').read_text())
        for group in GROUPS:
            for seed in status['seeds']:
                checkpoint = directory / ('continue_%s_seed%d' % (group, seed)) / 'best.pt'
                saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
                if saved['manifest'] != manifest or saved['config']['seed'] != seed:
                    raise ValueError('Checkpoint manifest/seed differs: ' + str(checkpoint))
                if saved['model_config']['encoder_kind'] != 'original':
                    raise ValueError('Unexpected architecture')
                for split in ('train', 'val'):
                    if saved.get('prepared_sha256', {}).get(split) != sha256(target / (split + '.csv')):
                        raise ValueError('Checkpoint target rows differ: ' + name + '/' + split)
                checkpoints[(name, group, seed)] = checkpoint
    return checkpoints


def prepare_test(name, out):
    target = ROOT / 'data' / name
    source = ROOT / 'test_data' / name / 'test.csv'
    frame = pd.read_csv(source)
    expected = pd.read_csv(target / 'test_smiles.csv', usecols=['smiles'])
    manifest = json.loads((target / 'manifest.json').read_text())
    if len(frame) != manifest['counts']['test'] or frame.smiles.tolist() != expected.smiles.tolist():
        raise ValueError('Test structures/order differ: ' + name)
    if frame.row_id.isna().any() or frame.row_id.duplicated().any() or not np.isfinite(frame.target.to_numpy(float)).all():
        raise ValueError('Invalid test identifiers/targets')
    if name == 'cliff':
        if not frame.is_cliff.isin([0, 1]).all() or int(frame.is_cliff.sum()) != manifest['evaluation_counts']['test']:
            raise ValueError('Cliff flags differ from v2 manifest')
    out.mkdir(parents=True, exist_ok=False)
    for split in ('train.csv', 'val.csv', 'manifest.json'):
        (out / split).write_bytes((target / split).read_bytes())
    (out / 'test.csv').write_bytes(source.read_bytes())
    return out


def run_tests(name, checkpoints, out, device):
    out.mkdir(parents=True, exist_ok=False)
    prepared = prepare_test(name, out / 'prepared')
    manifest = json.loads((prepared / 'manifest.json').read_text())
    rows, ensembles = [], []
    for group in GROUPS:
        evaluations = []
        for seed in (7, 42, 123, 2026):
            checkpoint = checkpoints[(name, group, seed)]
            evaluation = out / ('%s_seed%d' % (group, seed))
            print('TEST %s %s seed=%d' % (name, group, seed), flush=True)
            met = evaluate(prepared, checkpoint, evaluation, subset='test', samples=256,
                           seed=1729, device=device, unlock_test=True, paper_protocol=True)
            if met['n'] != manifest['evaluation_counts']['test']:
                raise ValueError('Test evaluation count differs')
            dump_json(dict(met, test_evaluated=True, benchmark_name=manifest['benchmark_name'],
                           official_membership=False), evaluation / 'test_metrics.json')
            rows.append(dict(group=group, seed=seed, **{k: met[k] for k in METRICS}))
            pd.DataFrame(rows).to_csv(out / 'test_per_seed.csv', index=False)
            evaluations.append(evaluation)
        met = test_ensemble(evaluations, out / (group + '_ensemble'))
        dump_json(dict(met, benchmark_name=manifest['benchmark_name'], official_membership=False,
                       evaluation_filter=manifest['evaluation_filter']),
                  out / (group + '_ensemble/test_metrics.json'))
        ensembles.append(dict(group=group, **{k: met[k] for k in METRICS}))
    frame = pd.DataFrame(rows)
    summary = frame.groupby('group')[METRICS].agg(['mean', 'std'])
    summary.to_csv(out / 'test_summary.csv')
    pd.DataFrame(ensembles).to_csv(out / 'test_ensemble_comparison.csv', index=False)
    changes = []
    for metric in METRICS:
        pair = frame.pivot(index='seed', columns='group', values=metric)
        delta = pair.task_pretrained - pair.target_only
        changes.append(dict(metric=metric, mean_change=float(delta.mean()),
                            std_change=float(delta.std(ddof=1)), n_seeds=4))
    dump_json(dict(subset='test', comparison='task_pretrained_minus_target_only', changes=changes),
              out / 'test_paired_changes.json')
    dump_json(dict(status='completed', subset='test', test_evaluated=True,
                   n=manifest['evaluation_counts']['test']), out / 'status.json')
    print(name + ': TEST single models, four-seed mean/std', flush=True)
    print(summary.to_string(), flush=True)
    print(name + ': TEST ensembles, no across-seed std', flush=True)
    print(pd.DataFrame(ensembles).to_string(index=False), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-root', default='experiments/ood_cliff_full_v1')
    p.add_argument('--scenario', choices=['ood', 'cliff', 'both'], default='both')
    p.add_argument('--out', required=True)
    p.add_argument('--device', default='cuda')
    a = p.parse_args()
    audit()
    scenarios = ['ood', 'cliff'] if a.scenario == 'both' else [a.scenario]
    test_integrity = json.loads((ROOT / 'test_data/integrity.json').read_text())
    for name in scenarios:
        if sha256(ROOT / 'test_data' / name / 'test.csv') != test_integrity[name]:
            raise ValueError('Test data hash differs: ' + name)
    checkpoints = freeze(Path(a.run_root).resolve(), scenarios)
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=False)
    # Record weights and protocol before parsing either test target table.
    dump_json(dict(selection='existing validation-selected continued best.pt only',
                   checkpoint_sha256={'%s_%s_seed%d' % k: sha256(v) for k, v in checkpoints.items()},
                   test_csv_sha256=test_integrity, scenarios=scenarios, samples=256, eval_seed=1729,
                   training=False, test_selection=False, interval_calibration=False,
                   official_membership=False), out / 'frozen_protocol.json')
    state = dict(status='running', subset='test', scenarios=scenarios, test_evaluated=False)
    dump_json(state, out / 'status.json')
    try:
        for name in scenarios:
            run_tests(name, checkpoints, out / name, a.device)
    except Exception:
        state['status'] = 'failed'
        dump_json(state, out / 'status.json')
        raise
    state.update(status='completed', test_evaluated=True)
    dump_json(state, out / 'status.json')


if __name__ == '__main__':
    main()
