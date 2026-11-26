"""Evaluate frozen continuation checkpoints on the fixed 743-row test set."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from mcdb.engine import (dump_json, sha256, load_checkpoint, resolve_device,
                         seed_all, predict, metrics_from_samples)
from run_task_pretrain import ROOT, METRICS, audit

GROUPS = ('target_only', 'task_pretrained')


def save_predictions(frame, samples, metrics, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    frame.to_csv(out / 'test_predictions.csv', index=False)
    np.savez_compressed(out / 'test_samples.npz', samples=samples)
    dump_json(metrics, out / 'test_metrics.json')


def test_ensemble(runs, out):
    frames, draws = [], []
    for run in map(Path, runs):
        frame = pd.read_csv(run / 'test_predictions.csv')
        samples = np.load(run / 'test_samples.npz')['samples']
        report = json.loads((run / 'test_metrics.json').read_text())
        if report['subset'] != 'test' or samples.ndim != 2 or len(samples) != len(frame):
            raise ValueError('Invalid test predictions')
        if not np.isfinite(samples).all() or not np.allclose(samples.mean(axis=1), frame.pred_mean, atol=1e-5):
            raise ValueError('Invalid samples or prediction means')
        if frames:
            for col in ('row_id', 'smiles', 'target'):
                if not frame[col].equals(frames[0][col]):
                    raise ValueError('Test row mismatch: ' + col)
            if samples.shape != draws[0].shape:
                raise ValueError('Equal predictive draws required')
        frames.append(frame)
        draws.append(samples)
    mixture = np.concatenate(draws, axis=1)
    metrics, mean, median = metrics_from_samples(mixture, frames[0].target.to_numpy(float))
    metrics.update(subset='test', test_evaluated=True, n_models=len(runs),
                   ensemble='equal_weight_predictive_mixture',
                   std_across_seeds='not_applicable_to_one_ensemble',
                   source_runs=[str(Path(r).resolve()) for r in runs])
    frame = frames[0][['row_id', 'smiles', 'target']].copy()
    frame['pred_mean'], frame['pred_median'] = mean, median
    save_predictions(frame, mixture, metrics, out)
    return metrics


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-root', default='experiments/task_continue_v1')
    p.add_argument('--test-csv', required=True, help='Prepared 743-row test.csv from the earlier aux/fusion package')
    p.add_argument('--out', required=True)
    p.add_argument('--device', default='cuda')
    a = p.parse_args()
    audit()
    run_root = Path(a.run_root).resolve()
    status = json.loads((run_root / 'status.json').read_text())
    if status['status'] != 'completed' or status['test_evaluated'] is not False:
        raise ValueError('Use the completed validation-only continuation run')
    seeds = status['seeds']
    if sorted(seeds) != [7, 42, 123, 2026]:
        raise ValueError('Expected the four completed seeds 7/42/123/2026')
    prepared = ROOT / 'data/id'
    manifest = json.loads((prepared / 'manifest.json').read_text())
    checkpoints = {}
    # Freeze all eight validation-selected checkpoints before loading test targets.
    for group in GROUPS:
        for seed in seeds:
            checkpoint = run_root / ('continue_%s_seed%d' % (group, seed)) / 'best.pt'
            saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
            if saved['config']['seed'] != seed or saved['model_config']['encoder_kind'] != 'original':
                raise ValueError('Wrong checkpoint seed / model')
            if saved['manifest'] != manifest:
                raise ValueError('Checkpoint manifest differs')
            for split in ('train', 'val'):
                if saved.get('prepared_sha256', {}).get(split) != sha256(prepared / (split + '.csv')):
                    raise ValueError('Checkpoint prepared data differs: ' + split)
            checkpoints[(group, seed)] = checkpoint
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=False)
    test_path = Path(a.test_csv).resolve()
    frozen = dict(status='frozen_before_test_target_loading', selection='existing validation-selected best.pt',
                  checkpoint_sha256={'%s_seed%d' % k: sha256(v) for k, v in checkpoints.items()},
                  test_csv_sha256=sha256(test_path), seeds=seeds, draws=256, eval_seed=1729,
                  training=False, test_selection=False, interval_calibration=False)
    dump_json(frozen, out / 'frozen_protocol.json')
    state = dict(status='running', subset='test', test_evaluated=False)
    dump_json(state, out / 'status.json')
    try:
        frame = pd.read_csv(test_path)
        expected = pd.read_csv(prepared / 'test_smiles.csv', usecols=['smiles'])
        if len(frame) != 743 or frame.smiles.tolist() != expected.smiles.tolist():
            raise ValueError('Test CSV must match the bundled 743 structures in the same order')
        if frame.row_id.duplicated().any() or not np.isfinite(frame.target.to_numpy(float)).all():
            raise ValueError('Invalid test identifiers / labels')
        # Hash the ordered structure-label table so reported results can be traced.
        device = resolve_device(a.device)
        rows, ensembles = [], []
        for group in GROUPS:
            evaluations = []
            for seed in seeds:
                checkpoint = checkpoints[(group, seed)]
                print('TEST %s seed=%d' % (group, seed), flush=True)
                model, saved = load_checkpoint(checkpoint, device)
                seed_all(1729, saved['config'].get('threads', 1), saved['config'].get('deterministic', True))
                pred, samples, met = predict(model, frame, saved['target_mean'], saved['target_scale'], device,
                                             n_draws=256, sampling_steps=saved['config']['sampling_steps'],
                                             batch_size=saved['config']['eval_batch_size'], seed=1729)
                met.update(subset='test', test_evaluated=True, n_draws=256,
                           checkpoint_sha256=sha256(checkpoint), test_csv_sha256=frozen['test_csv_sha256'])
                evaluation = out / ('%s_seed%d' % (group, seed))
                save_predictions(pred, samples, met, evaluation)
                rows.append(dict(group=group, seed=seed, **{k: met[k] for k in METRICS}))
                pd.DataFrame(rows).to_csv(out / 'test_per_seed.csv', index=False)
                evaluations.append(evaluation)
            met = test_ensemble(evaluations, out / (group + '_ensemble'))
            ensembles.append(dict(group=group, **{k: met[k] for k in METRICS}))
        summary = pd.DataFrame(rows).groupby('group')[METRICS].agg(['mean', 'std'])
        summary.to_csv(out / 'test_summary.csv')
        pd.DataFrame(ensembles).to_csv(out / 'test_ensemble_comparison.csv', index=False)
        print('TEST: individual models, mean and sample std', flush=True)
        print(summary.to_string(), flush=True)
        print('TEST: four-model ensembles (no across-seed std)', flush=True)
        print(pd.DataFrame(ensembles).to_string(index=False), flush=True)
    except Exception:
        state['status'] = 'failed'
        dump_json(state, out / 'status.json')
        raise
    dump_json(dict(status='completed', subset='test', test_evaluated=True, n=743), out / 'status.json')


if __name__ == '__main__':
    main()
