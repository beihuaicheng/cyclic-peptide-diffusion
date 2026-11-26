import hashlib
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import rdBase

from .pretrained import model_batch, initialize_encoder
from .model import SingleMoleculeVDiffusion


def dump_json(obj, path):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding='utf-8')


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def seed_all(seed, threads=1, deterministic=True):
    if deterministic:
        # Must be set before the first CUDA BLAS operation. Required by
        # torch.use_deterministic_algorithms(True) on CUDA >= 10.2.
        os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(max(1, int(threads)))
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(bool(deterministic))


def resolve_device(name):
    if name in (None, '', 'auto'):
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    return torch.device(name)


def environment():
    return {'python': '%d.%d.%d' % tuple(__import__('sys').version_info[:3]),
            'torch': str(torch.__version__), 'rdkit': str(rdBase.rdkitVersion),
            'cuda_available': bool(torch.cuda.is_available())}


def batches(frame, batch_size, shuffle, rng):
    idx = np.arange(len(frame))
    if shuffle: rng.shuffle(idx)
    for start in range(0, len(idx), batch_size):
        yield frame.iloc[idx[start:start + batch_size]]


def empirical_crps(samples, y):
    # E|X-y| - 1/2 E|X-X'|, efficiently via sorted samples.
    x = np.sort(samples, axis=1)
    first = np.mean(np.abs(x - y[:, None]), axis=1)
    n = x.shape[1]
    weights = (2 * np.arange(1, n + 1) - n - 1).astype(float)
    pair_term = (2.0 / (n * n)) * np.sum(x * weights[None, :], axis=1)
    return float(np.mean(first - 0.5 * pair_term))


def rank_average(values):
    return pd.Series(values).rank(method='average').to_numpy(dtype=float)


def corr(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 2 or np.std(a) == 0 or np.std(b) == 0: return float('nan')
    return float(np.corrcoef(a, b)[0, 1])


def metrics_from_samples(samples, y):
    mean = samples.mean(axis=1)
    median = np.median(samples, axis=1)
    err = mean - y
    mse = float(np.mean(err ** 2)); mae = float(np.mean(np.abs(err)))
    sst = float(np.sum((y - np.mean(y)) ** 2))
    r2 = float(1.0 - np.sum(err ** 2) / sst) if sst > 0 else float('nan')
    out = {
        'n': int(len(y)), 'mse': mse, 'mae': mae, 'rmse': float(math.sqrt(mse)), 'r2': r2,
        'pcc': corr(mean, y), 'scc': corr(rank_average(mean), rank_average(y)),
        'mae_median': float(np.mean(np.abs(median - y))), 'crps': empirical_crps(samples, y),
    }
    for level in (50, 80, 90):
        lo = (100 - level) / 200.0; hi = 1.0 - lo
        ql, qh = np.quantile(samples, [lo, hi], axis=1)
        out['coverage_%d' % level] = float(np.mean((y >= ql) & (y <= qh)))
        out['width_%d' % level] = float(np.mean(qh - ql))
    return out, mean, median


@torch.no_grad()
def predict(model, frame, mean_y, scale_y, device, n_draws=256, sampling_steps=50, batch_size=32, seed=1729):
    rng = np.random.RandomState(seed)
    rows, all_samples = [], []
    # Use one torch generator for reproducible sampling.
    gen = torch.Generator(device=device.type if device.type == 'cuda' else 'cpu')
    gen.manual_seed(int(seed))
    for batch in batches(frame, batch_size, False, rng):
        g = model_batch(model, batch['smiles'].tolist(), device)
        z = model.sample(g, n_draws=n_draws, sampling_steps=sampling_steps, generator=gen)
        samp = z.cpu().numpy() * scale_y + mean_y
        all_samples.append(samp)
        rows.append(batch.copy())
    samples = np.concatenate(all_samples, axis=0)
    data = pd.concat(rows, ignore_index=True)
    y = data['target'].to_numpy(float)
    met, pred_mean, pred_median = metrics_from_samples(samples, y)
    data['pred_mean'] = pred_mean; data['pred_median'] = pred_median
    data['pred_std'] = samples.std(axis=1, ddof=1)
    for q in (5, 10, 25, 75, 90, 95):
        data['q%02d' % q] = np.quantile(samples, q / 100.0, axis=1)
    return data, samples, met


def load_manifest(prepared):
    p = Path(prepared) / 'manifest.json'
    if not p.exists(): raise FileNotFoundError('Missing manifest.json in prepared benchmark')
    return json.loads(p.read_text(encoding='utf-8'))


def train(prepared, run_dir, cfg):
    prepared, run = Path(prepared), Path(run_dir)
    manifest = load_manifest(prepared)
    if run.exists() and any(run.iterdir()):
        raise FileExistsError('Run directory is non-empty; use a new directory: %s' % run)
    run.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(prepared / 'train.csv'); val_df = pd.read_csv(prepared / 'val.csv')
    if manifest.get('validation_filter') == 'cliff_points_only':
        if not val_df.is_cliff.isin([0, 1]).all():
            raise ValueError('Invalid cliff flags')
        val_df = val_df[val_df.is_cliff.eq(1)].copy()
        if len(val_df) != manifest['evaluation_counts']['val']:
            raise ValueError('Cliff validation count differs from frozen protocol')
    mean_y = float(train_df['target'].mean())
    scale_y = float(train_df['target'].std(ddof=0))
    if cfg.get('normalization_reference'):
        mean_y = float(cfg['normalization_reference']['mean'])
        scale_y = float(cfg['normalization_reference']['scale'])
    if not np.isfinite(scale_y) or scale_y <= 1e-12: raise ValueError('Invalid training target scale')
    device = resolve_device(cfg.get('device', 'auto'))
    if cfg.get('baseline_checkpoint'):
        baseline = torch.load(cfg['baseline_checkpoint'], map_location='cpu', weights_only=True)
        if baseline['manifest'] != manifest:
            raise ValueError('Baseline manifest differs')
        if abs(baseline['target_mean'] - mean_y) > 1e-10 or abs(baseline['target_scale'] - scale_y) > 1e-10:
            raise ValueError('Baseline normalization differs')
        for split, digest in baseline.get('prepared_sha256', {}).items():
            if sha256(prepared / (split + '.csv')) != digest:
                raise ValueError('Baseline prepared rows differ: ' + split)
    seed_all(cfg['seed'], cfg.get('threads', 1), cfg.get('deterministic', True))
    model = SingleMoleculeVDiffusion(hidden=cfg['hidden'], depth=cfg['depth'],
                                     denoiser_hidden=cfg['denoiser_hidden'], time_dim=cfg['time_dim'],
                                     diffusion_steps=cfg['diffusion_steps'],
                                     aux_mse_weight=cfg.get('aux_mse_weight', 0.0),
                                     encoder_kind=cfg.get('encoder_kind', 'original')).to(device)
    if cfg.get('full_model_checkpoint'):
        saved = torch.load(cfg['full_model_checkpoint'], map_location='cpu', weights_only=True)
        if saved['model_config'] != model.config:
            raise ValueError('Full-model transfer requires identical architecture')
        if abs(saved['target_mean'] - mean_y) > 1e-10 or abs(saved['target_scale'] - scale_y) > 1e-10:
            raise ValueError('Full-model transfer normalization mismatch')
        if saved['environment']['rdkit'] != rdBase.rdkitVersion:
            raise ValueError('RDKit version differs from pretraining')
        model.load_state_dict(saved['model'], strict=True)
        dump_json(dict(kind='complete_supervised_diffusion', strict=True,
                       checkpoint_sha256=sha256(cfg['full_model_checkpoint']),
                       loaded_parameter_tensors=len(dict(model.named_parameters())),
                       optimizer_reset=True, source_normalization_preserved=True),
                  run / 'full_model_load_report.json')
    if cfg.get('baseline_checkpoint'):
        from .fusion import initialize_fusion
        dump_json(initialize_fusion(model, cfg), run / 'warmstart_report.json')
    if model.encoder_kind == 'gin':
        report = initialize_encoder(model, cfg['encoder_checkpoint'])
        dump_json(report, run / 'encoder_load_report.json')
    parameters = [p for p in model.parameters() if p.requires_grad]
    if model.encoder_kind == 'gin':
        encoder_ids = {id(p) for p in model.encoder.gin.parameters()}
        parameters = [dict(params=model.encoder.gin.parameters(), lr=cfg['encoder_lr']),
                      dict(params=[p for p in model.parameters() if id(p) not in encoder_ids], lr=cfg['lr'])]
    opt = torch.optim.AdamW(parameters, lr=cfg['lr'], weight_decay=cfg.get('weight_decay', 0.0))
    history, best, bad, best_epoch = [], float('inf'), 0, None
    rng = np.random.RandomState(cfg['seed'])
    start = time.time()
    if cfg.get('baseline_checkpoint') or cfg.get('full_model_checkpoint'):
        model.eval()
        pred, _, met = predict(model, val_df, mean_y, scale_y, device,
                               n_draws=cfg['validation_draws'], sampling_steps=cfg['sampling_steps'],
                               batch_size=cfg['eval_batch_size'], seed=cfg['eval_seed'])
        best, best_epoch = met[cfg['selection_metric']], 0
        torch.save({'model': model.state_dict(), 'model_config': model.config, 'config': cfg,
                    'target_mean': mean_y, 'target_scale': scale_y, 'epoch': 0,
                    'best_validation_score': best, 'manifest': manifest, 'environment': environment(),
                    'prepared_sha256': {s: sha256(prepared / (s + '.csv')) for s in ('train', 'val')}}, run / 'best.pt')
        pred.to_csv(run / 'best_validation_predictions.csv', index=False)
        dump_json(met, run / 'best_validation_metrics.json')
    for epoch in range(1, int(cfg['epochs']) + 1):
        model.train(); losses = []
        for batch in batches(train_df, cfg['batch_size'], True, rng):
            g = model_batch(model, batch['smiles'].tolist(), device)
            y = torch.tensor((batch['target'].to_numpy(float) - mean_y) / scale_y, dtype=torch.float32, device=device)
            opt.zero_grad(set_to_none=True); loss = model.loss(g, y); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.get('grad_clip', 5.0)); opt.step()
            losses.append(float(loss.detach().cpu()))
        loss_name = 'train_total_loss' if model.mean_head is not None else 'train_v_loss'
        entry = {'epoch': epoch, loss_name: float(np.mean(losses))}
        if model.encoder_kind == 'fusion':
            entry['fusion_gate'] = float(torch.tanh(model.encoder.gate).detach().cpu())
        do_val = epoch == 1 or epoch % int(cfg['validate_every']) == 0 or epoch == int(cfg['epochs'])
        if do_val:
            model.eval()
            pred, samples, met = predict(model, val_df, mean_y, scale_y, device,
                                         n_draws=cfg['validation_draws'], sampling_steps=cfg['sampling_steps'],
                                         batch_size=cfg['eval_batch_size'], seed=cfg['eval_seed'])
            entry.update({'val_' + k: v for k, v in met.items()})
            score = met['mse'] if cfg['selection_metric'] == 'mse' else met['crps']
            if score < best - 1e-10:
                best, bad, best_epoch = score, 0, epoch
                state = {'model': model.state_dict(), 'model_config': model.config, 'config': cfg,
                         'target_mean': mean_y, 'target_scale': scale_y, 'epoch': epoch,
                         'best_validation_score': best, 'manifest': manifest, 'environment': environment(),
                         'prepared_sha256': {x: sha256(prepared / (x + '.csv')) for x in ('train', 'val')}}
                torch.save(state, run / 'best.pt')
                pred.to_csv(run / 'best_validation_predictions.csv', index=False)
                dump_json(met, run / 'best_validation_metrics.json')
            else:
                bad += 1
            print(json.dumps(entry, ensure_ascii=False), flush=True)
        history.append(entry); pd.DataFrame(history).to_csv(run / 'history.csv', index=False)
        if bad >= int(cfg['patience_evaluations']): break
    report = {'status': 'training_completed', 'scenario': manifest['scenario'], 'best_epoch': best_epoch,
              'selection_metric': cfg['selection_metric'], 'best_validation_score': best,
              'epochs_run': int(epoch), 'parameter_count': int(sum(p.numel() for p in model.parameters())),
              'test_evaluated': False, 'elapsed_seconds': time.time() - start,
              'target_normalization': {'kind': 'target_train_reference' if cfg.get('normalization_reference') else 'train_only_zscore', 'mean': mean_y, 'scale': scale_y},
              'environment': environment()}
    dump_json(cfg, run / 'config.json'); dump_json(manifest, run / 'data_manifest.json'); dump_json(report, run / 'training_report.json')
    return report


def load_checkpoint(path, device):
    ckpt = torch.load(path, map_location='cpu', weights_only=True)
    if ckpt['environment']['rdkit'] != rdBase.rdkitVersion:
        raise RuntimeError('RDKit version differs from training (%s vs %s)' % (ckpt['environment']['rdkit'], rdBase.rdkitVersion))
    model = SingleMoleculeVDiffusion(**ckpt['model_config']).to(device)
    model.load_state_dict(ckpt['model']); model.eval(); return model, ckpt


def evaluate(prepared, checkpoint, out_dir, subset='val', samples=256, seed=1729,
             device='auto', unlock_test=False, paper_protocol=True):
    if subset == 'test' and not unlock_test:
        raise ValueError('Test is locked. Use only after model settings are frozen, then pass --unlock-test.')
    manifest = load_manifest(prepared); frame = pd.read_csv(Path(prepared) / ('%s.csv' % subset))
    applied_filter = 'all_rows'
    if manifest['scenario'] == 'cliff' and paper_protocol:
        if 'is_cliff' not in frame.columns:
            raise ValueError('Paper Cliff metrics are reported only on cliff datapoints, but no cliff flag was detected. Inspect the official CSV and pass --cliff-col during prepare. Use --all-cliff-test only for a non-paper diagnostic.')
        if frame['is_cliff'].isna().any():
            raise ValueError('Cliff flag contains unknown values; cannot reproduce paper protocol safely')
        frame = frame[frame['is_cliff'].astype(int) == 1].reset_index(drop=True)
        applied_filter = 'cliff_points_only'
        if 'evaluation_counts' in manifest:
            expected = manifest['evaluation_counts'].get(subset)
        else:
            expected = {'val': 284, 'test': 290}.get(subset)
        if expected is not None and len(frame) != expected:
            raise ValueError('Cliff count differs from frozen protocol: %d vs %d' % (len(frame), expected))
    dev = resolve_device(device); model, ckpt = load_checkpoint(checkpoint, dev)
    if ckpt['manifest']['scenario'] != manifest['scenario']:
        raise ValueError('Checkpoint scenario differs from prepared data')
    for split, digest in ckpt.get('prepared_sha256', {}).items():
        if sha256(Path(prepared) / (split + '.csv')) != digest:
            raise ValueError('Prepared data differs: ' + split)
    seed_all(seed, ckpt['config'].get('threads', 1), ckpt['config'].get('deterministic', True))
    pred, values, met = predict(model, frame, ckpt['target_mean'], ckpt['target_scale'], dev,
                                n_draws=samples, sampling_steps=ckpt['config']['sampling_steps'],
                                batch_size=ckpt['config']['eval_batch_size'], seed=seed)
    out = Path(out_dir)
    if out.exists(): raise FileExistsError('Output directory exists; preserve results and use a new directory')
    out.mkdir(parents=True)
    pred.to_csv(out / ('%s_predictions.csv' % subset), index=False)
    np.savez_compressed(out / ('%s_samples.npz' % subset), samples=values)
    report = dict(met, scenario=manifest['scenario'], subset=subset, evaluation_filter=applied_filter,
                  n_draws=int(samples), seed=int(seed), checkpoint_sha256=sha256(checkpoint),
                  intervals='raw model predictive quantiles; not conformally calibrated')
    dump_json(report, out / ('%s_metrics.json' % subset)); return report
