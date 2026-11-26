import json
from pathlib import Path
import numpy as np
import pandas as pd
from mcdb.engine import dump_json, metrics_from_samples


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


