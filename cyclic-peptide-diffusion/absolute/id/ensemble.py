"""Equal-weight validation ensemble, with strict alignment and mixture intervals."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from mcdb.engine import metrics_from_samples, dump_json


def ensemble(runs, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    frames, draws = [], []
    for run in map(Path, runs):
        frame = pd.read_csv(run / 'val_predictions.csv')
        samples = np.load(run / 'val_samples.npz')['samples']
        report = json.loads((run / 'val_metrics.json').read_text())
        if report.get('subset') != 'val':
            raise ValueError('Only validation predictions are accepted')
        if samples.ndim != 2 or len(samples) != len(frame) or not np.isfinite(samples).all():
            raise ValueError('Invalid prediction samples: ' + str(run))
        if not np.allclose(samples.mean(axis=1), frame['pred_mean'].to_numpy(float), atol=1e-5):
            raise ValueError('Prediction means disagree with samples: ' + str(run))
        if frames:
            for col in ('row_id', 'smiles', 'target'):
                if col not in frame or not frame[col].equals(frames[0][col]):
                    raise ValueError('Prediction row mismatch: ' + col)
            if samples.shape != draws[0].shape:
                raise ValueError('Equal draws per seed required for equal mixture weights')
        frames.append(frame)
        draws.append(samples)
    # Concatenate predictive draws, rather than averaging independent draws:
    # this retains between-model uncertainty for CRPS and intervals.
    mixture = np.concatenate(draws, axis=1)
    metrics, mean, median = metrics_from_samples(mixture, frames[0].target.to_numpy(float))
    metrics.update(subset='val', n_models=len(runs), ensemble='equal_weight_predictive_mixture',
                   test_evaluated=False, std_across_seeds='not_applicable_to_one_ensemble')
    pred = frames[0][[c for c in ('row_id', 'smiles', 'target') if c in frames[0]]].copy()
    pred['pred_mean'], pred['pred_median'] = mean, median
    pred.to_csv(out / 'val_predictions.csv', index=False)
    np.savez_compressed(out / 'val_samples.npz', samples=mixture)
    dump_json(dict(metrics, source_runs=[str(Path(r).resolve()) for r in runs]), out / 'val_metrics.json')
    return metrics


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runs', nargs='+', required=True, help='val_eval directories, not checkpoint directories')
    p.add_argument('--out', required=True)
    a = p.parse_args()
    print(json.dumps(ensemble(a.runs, a.out), indent=2))
