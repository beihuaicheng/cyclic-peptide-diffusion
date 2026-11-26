"""Training/validation loop. Test metrics are never computed by train()."""
from pathlib import Path
import copy
import json
import os
import platform
import random
import time
import warnings
import numpy as np
import pandas as pd
import torch
from rdkit import rdBase
from .data import dump_json, sha256, audit_splits
from .model import ConditionalVDiffusion, encode_frame
from .pretraining import (load_pretrained_encoder, pretrained_optimizer_groups,
                          set_encoder_backbone_trainable)


DEFAULTS = dict(hidden=96, depth=3, denoiser_hidden=128, time_dim=32, diffusion_steps=200,
                sampling_steps=50, batch_size=16, eval_batch_size=32, epochs=200,
                learning_rate=0.0003, weight_decay=0.0001, gradient_clip=1.0,
                eval_every=5, patience_evaluations=12, validation_samples=128,
                 seed=42, evaluation_seed=1729, selection_metric='crps',
                 use_local_edits=False, local_context_hops=2,
                 pretrained_encoder_checkpoint=None, encoder_learning_rate=None,
                 freeze_encoder_epochs=0, require_pretraining_leakage_audit=True,
                 device='auto', threads=2, deterministic=True)
MODEL_KEYS = ['hidden', 'depth', 'denoiser_hidden', 'time_dim', 'diffusion_steps', 'use_local_edits']


def environment():
    return {'python': platform.python_version(), 'torch': str(torch.__version__),
            'rdkit': rdBase.rdkitVersion, 'numpy': np.__version__, 'pandas': pd.__version__,
            'cuda_available': torch.cuda.is_available()}


def seed_all(seed, threads=2, deterministic=True):
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.set_num_threads(int(threads))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(bool(deterministic))


def resolve_device(name):
    if name == 'auto':
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    d = torch.device(name)
    if d.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable; use --device cpu or install matching PyTorch')
    return d


def empirical_crps(samples, y):
    """CRPS for the empirical predictive distribution, row-wise (lower is better)."""
    samples = np.asarray(samples, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    m = samples.shape[1]
    ordered = np.sort(samples, axis=1)
    weights = 2 * np.arange(1, m + 1) - m - 1
    return np.mean(np.abs(samples - y[:, None]), axis=1) - (ordered * weights).sum(axis=1) / (m * m)


def summarize_samples(samples, frame):
    if not np.isfinite(samples).all():
        raise FloatingPointError('Nonfinite predictive sample; diagnose instead of clipping it silently')
    out = frame[[c for c in ['pair_id', 'record_id_a', 'record_id_b', 'source', 'rule_id',
                             'split', 'protocol_status', 'pair_ready_for_confirmed_training'] if c in frame]].copy()
    out['pred_mean'] = samples.mean(axis=1)
    out['pred_median'] = np.median(samples, axis=1)
    out['pred_std'] = samples.std(axis=1, ddof=1)
    out['p_delta_positive'] = (samples > 0).mean(axis=1)
    for q in [0.05, 0.10, 0.25, 0.75, 0.90, 0.95]:
        out['q%02d' % int(q * 100)] = np.quantile(samples, q, axis=1)
    if 'delta' not in frame:
        return out, None
    y = frame['delta'].to_numpy(dtype=float)
    out['true_delta'] = y
    out['absolute_error_mean'] = np.abs(out['pred_mean'] - y)
    out['squared_error_mean'] = (out['pred_mean'] - y) ** 2
    out['absolute_error_median'] = np.abs(out['pred_median'] - y)
    out['crps'] = empirical_crps(samples, y)
    for level, lo, hi in [(50, 25, 75), (80, 10, 90), (90, 5, 95)]:
        out['covered_%d' % level] = ((y >= out['q%02d' % lo]) & (y <= out['q%02d' % hi])).astype(int)
        out['width_%d' % level] = out['q%02d' % hi] - out['q%02d' % lo]
    return out, aggregate_metrics(out)


def aggregate_metrics(pred):
    out = {'n_pairs': int(len(pred)), 'mae_mean': float(pred['absolute_error_mean'].mean()),
           'rmse_mean': float(np.sqrt(pred['squared_error_mean'].mean())),
           'mae_median': float(pred['absolute_error_median'].mean()), 'crps': float(pred['crps'].mean())}
    for level in [50, 80, 90]:
        out['coverage_%d' % level] = float(pred['covered_%d' % level].mean())
        out['width_%d' % level] = float(pred['width_%d' % level].mean())
    for col in ['source', 'rule_id']:
        if col in pred:
            out['macro_' + col + '_mae_mean'] = float(pred.groupby(col)['absolute_error_mean'].mean().mean())
            out['macro_' + col + '_crps'] = float(pred.groupby(col)['crps'].mean().mean())
    return out


def save_groups(pred, directory, prefix):
    if 'true_delta' not in pred:
        return
    for col in ['source', 'rule_id']:
        if col in pred:
            table = []
            for group, sub in pred.groupby(col, sort=True):
                row = {col: group}; row.update(aggregate_metrics(sub)); table.append(row)
            pd.DataFrame(table).to_csv(Path(directory) / (prefix + '_by_' + col + '.csv'), index=False)


@torch.no_grad()
def predict_frame(model, frame, scale, device, samples, steps, batch_size, seed, cache=None, context_hops=2):
    model.eval()
    cache = {} if cache is None else cache
    gen = torch.Generator(device=device).manual_seed(int(seed))
    outputs = []
    for first in range(0, len(frame), batch_size):
        part = frame.iloc[first:first + batch_size]
        d, sym = encode_frame(model, part, cache, device, context_hops=context_hops)
        draws = model.sample(d, sym, samples, steps, generator=gen)
        outputs.append(draws.cpu().numpy() * scale)
    if not outputs:
        raise ValueError('No rows to predict')
    values = np.concatenate(outputs)
    pred, metrics = summarize_samples(values, frame.reset_index(drop=True))
    return pred, metrics, values


def verify_prepared(prepared, allow_unverified):
    prepared = Path(prepared)
    manifest = json.loads((prepared / 'manifest.json').read_text(encoding='utf-8'))
    if manifest['unverified_pairs'] and not allow_unverified:
        raise ValueError('This prepared data contains unverified protocols; explicitly add --allow-unverified for prototype training')
    for name, expected in manifest['output_sha256'].items():
        if sha256(prepared / (name + '.csv')) != expected:
            raise ValueError('Frozen prepared file changed: %s.csv. Create a new version instead.' % name)
    # Inspect membership/keys, not test labels, for leakage. Do not compute test metrics.
    all_members = pd.read_csv(prepared / 'pairs_all.csv', usecols=['split', 'key_a', 'key_b', 'rule_id'])
    audit_splits(all_members, strict_rules=manifest['strict_rule_holdout'])
    return manifest


def train(prepared, run, config=None, allow_unverified=False):
    cfg = DEFAULTS.copy(); cfg.update(config or {})
    unknown = set(cfg) - set(DEFAULTS)
    if unknown:
        raise ValueError('Unknown configuration keys: %s' % sorted(unknown))
    if cfg['selection_metric'] not in ('crps', 'mae_mean', 'mae_median'):
        raise ValueError('Predeclare selection_metric as crps, mae_mean, or mae_median')
    if cfg['sampling_steps'] > cfg['diffusion_steps'] or cfg['eval_every'] < 1 or cfg['epochs'] < 1:
        raise ValueError('Invalid diffusion or evaluation schedule')
    if int(cfg['local_context_hops']) < 0:
        raise ValueError('local_context_hops must be >= 0')
    if int(cfg['freeze_encoder_epochs']) < 0:
        raise ValueError('freeze_encoder_epochs must be >= 0')
    manifest = verify_prepared(prepared, allow_unverified)
    if cfg['use_local_edits'] and not manifest.get('local_edit_mappings_available', False):
        raise ValueError('v2 local-edit conditioning requires a newly prepared dataset that preserves graph_edit_mappings_json')
    has_pretraining = bool(cfg['pretrained_encoder_checkpoint'])
    if not has_pretraining and int(cfg['freeze_encoder_epochs']):
        raise ValueError('freeze_encoder_epochs requires pretrained_encoder_checkpoint')
    if has_pretraining and int(cfg['freeze_encoder_epochs']) >= int(cfg['epochs']):
        raise ValueError('freeze_encoder_epochs must be smaller than epochs so the encoder is fine-tuned')
    prepared, run = Path(prepared), Path(run)
    if (run / 'config.json').exists():
        raise FileExistsError('Run directory exists; use a new run name for every experiment')
    run.mkdir(parents=True, exist_ok=True)
    if rdBase.rdkitVersion != manifest['rdkit']:
        raise RuntimeError('RDKit changed after preparation. Recreate preparation under a frozen environment.')
    seed_all(cfg['seed'], cfg['threads'], cfg['deterministic'])
    device = resolve_device(cfg['device'])
    train_df = pd.read_csv(prepared / 'train.csv')
    val_df = pd.read_csv(prepared / 'val.csv')
    scale = manifest['normalization']['scale']
    train_rms = float(np.sqrt(np.mean(np.square(train_df['delta']))))
    if not np.isclose(scale, train_rms, rtol=1e-10, atol=1e-12):
        raise AssertionError('Scale is not the training-only RMS')
    model = ConditionalVDiffusion(**{k: cfg[k] for k in MODEL_KEYS}).to(device)
    pretraining = None
    if has_pretraining:
        pretraining = load_pretrained_encoder(
            model, cfg['pretrained_encoder_checkpoint'], prepared / 'manifest.json',
            require_leakage_audit=bool(cfg['require_pretraining_leakage_audit']))
        encoder_lr = cfg['encoder_learning_rate']
        encoder_lr = float(encoder_lr) if encoder_lr is not None else float(cfg['learning_rate']) * 0.1
        if encoder_lr <= 0:
            raise ValueError('encoder_learning_rate must be positive')
        cfg['encoder_learning_rate'] = encoder_lr
        set_encoder_backbone_trainable(model, int(cfg['freeze_encoder_epochs']) == 0)
        groups = pretrained_optimizer_groups(model, encoder_lr, cfg['learning_rate'])
        opt = torch.optim.AdamW(groups, weight_decay=cfg['weight_decay'])
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=cfg['learning_rate'], weight_decay=cfg['weight_decay'])
    dump_json(cfg, run / 'config.json')
    dump_json(manifest, run / 'data_manifest.json')
    dump_json(environment(), run / 'environment.json')
    parameter_count = sum(p.numel() for p in model.parameters())
    best, bad, best_epoch, history, cache = float('inf'), 0, 0, [], {}
    rng = np.random.default_rng(cfg['seed'])
    start = time.monotonic()
    for epoch in range(1, cfg['epochs'] + 1):
        if has_pretraining and epoch == int(cfg['freeze_encoder_epochs']) + 1:
            set_encoder_backbone_trainable(model, True)
        encoder_frozen = bool(has_pretraining and epoch <= int(cfg['freeze_encoder_epochs']))
        model.train()
        order = rng.permutation(len(train_df)); loss_sum = 0.0
        for first in range(0, len(order), cfg['batch_size']):
            part = train_df.iloc[order[first:first + cfg['batch_size']]]
            opt.zero_grad(set_to_none=True)
            d, sym = encode_frame(model, part, cache, device, context_hops=cfg['local_context_hops'])
            x0 = torch.tensor(part['delta'].to_numpy(dtype=np.float32) / scale, device=device)
            loss = model.loss(x0, d, sym)
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite training loss')
            loss.backward()
            grad = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg['gradient_clip'])
            if not torch.isfinite(grad):
                raise FloatingPointError('Nonfinite gradient norm')
            opt.step(); loss_sum += float(loss.detach()) * len(part)
        entry = {'epoch': epoch, 'train_v_loss': loss_sum / len(train_df),
                 'encoder_backbone_frozen': encoder_frozen}
        if epoch == 1 or epoch % cfg['eval_every'] == 0 or epoch == cfg['epochs']:
            pred, metrics, _ = predict_frame(model, val_df, scale, device, cfg['validation_samples'],
                                             cfg['sampling_steps'], cfg['eval_batch_size'], cfg['evaluation_seed'], cache,
                                             context_hops=cfg['local_context_hops'])
            entry.update({'val_' + k: v for k, v in metrics.items()})
            score = metrics[cfg['selection_metric']]
            if score < best - 1e-8:
                best, bad, best_epoch = score, 0, epoch
                state = {'model': model.state_dict(), 'model_config': model.config, 'config': cfg,
                          'scale': scale, 'epoch': epoch, 'best_validation_score': best,
                          'data_manifest': manifest, 'environment': environment(),
                          'pretraining': pretraining}
                torch.save(state, run / 'best.pt')
                pred.to_csv(run / 'best_validation_predictions.csv', index=False)
                save_groups(pred, run, 'best_validation')
            else:
                bad += 1
            print(json.dumps(entry, ensure_ascii=False), flush=True)
        history.append(entry)
        pd.DataFrame(history).to_csv(run / 'history.csv', index=False)
        if bad >= cfg['patience_evaluations']:
            break
    report = {'status': 'training_completed', 'best_epoch': best_epoch,
              'selection_metric': cfg['selection_metric'], 'best_validation_score': best,
              'epochs_run': epoch, 'parameter_count': parameter_count, 'test_evaluated': False,
              'scope': manifest['scope'], 'elapsed_seconds': time.monotonic() - start,
              'experimental_noise_identified': False,
              'local_edit_masks_used': bool(cfg['use_local_edits']),
              'local_context_hops': int(cfg['local_context_hops']),
              'model_variant': 'v2_global_plus_local_edit' if cfg['use_local_edits'] else 'v1_global_pair',
              'pretrained_encoder_used': bool(has_pretraining),
              'freeze_encoder_epochs': int(cfg['freeze_encoder_epochs']),
              'encoder_learning_rate': cfg['encoder_learning_rate'] if has_pretraining else None,
              'pretraining': pretraining}
    dump_json(report, run / 'training_report.json')
    return report


def load_checkpoint(path, device):
    # Only load your own checkpoints; never load untrusted model files.
    ckpt = torch.load(path, map_location='cpu', weights_only=True)
    if rdBase.rdkitVersion != ckpt['environment']['rdkit']:
        raise RuntimeError('RDKit differs from training; keep graph featurization fixed')
    model = ConditionalVDiffusion(**ckpt['model_config']).to(device)
    model.load_state_dict(ckpt['model']); model.eval()
    return model, ckpt


def evaluate(checkpoint, prepared, output, subset='val', unlock_test=False,
             allow_unverified=False, samples=256, seed=1729, device='auto'):
    if subset == 'test' and not unlock_test:
        raise ValueError('Test metrics are locked. Finalize model/settings and explicitly pass --unlock-test.')
    manifest = verify_prepared(prepared, allow_unverified)
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    if (output / ('%s_metrics.json' % subset)).exists():
        raise FileExistsError('Evaluation output exists. Preserve results and use a new output directory')
    device = resolve_device(device)
    model, ckpt = load_checkpoint(checkpoint, device)
    if manifest['output_sha256'] != ckpt['data_manifest']['output_sha256']:
        raise ValueError('Checkpoint and prepared data/split differ')
    seed_all(seed, ckpt['config']['threads'], ckpt['config']['deterministic'])
    frame = pd.read_csv(Path(prepared) / (subset + '.csv'))
    pred, metrics, values = predict_frame(model, frame, ckpt['scale'], device, samples,
                                         ckpt['config']['sampling_steps'], ckpt['config']['eval_batch_size'], seed,
                                         context_hops=ckpt['config'].get('local_context_hops', 2))
    pred.to_csv(output / ('%s_predictions.csv' % subset), index=False)
    np.savez_compressed(output / ('%s_samples.npz' % subset), samples=values,
                        pair_id=frame['pair_id'].astype(str).to_numpy(dtype=str))
    save_groups(pred, output, subset)
    report = dict(metrics, scope=manifest['scope'], subset=subset, n_draws=samples,
                  seed=seed, checkpoint_sha256=sha256(checkpoint),
                  experimental_noise_identified=False,
                  local_edit_masks_used=bool(getattr(model, 'use_local_edits', False)),
                  local_context_hops=int(ckpt['config'].get('local_context_hops', 2)),
                  model_variant='v2_global_plus_local_edit' if getattr(model, 'use_local_edits', False) else 'v1_global_pair',
                  intervals='raw model predictive quantiles, not certified calibration')
    dump_json(report, output / ('%s_metrics.json' % subset))
    return report


def predict_new(checkpoint, input_csv, output, samples=256, seed=1729, device='auto'):
    frame = pd.read_csv(input_csv)
    if not {'smiles_a', 'smiles_b'} <= set(frame):
        raise ValueError('New-pair input requires smiles_a and smiles_b, with optional pair_id; no labels needed')
    if len(frame) == 0:
        raise ValueError('Empty prediction input')
    if 'pair_id' not in frame:
        frame['pair_id'] = ['new_%06d' % (i + 1) for i in range(len(frame))]
    device = resolve_device(device)
    model, ckpt = load_checkpoint(checkpoint, device)
    keep = ['pair_id', 'smiles_a', 'smiles_b']
    if getattr(model, 'use_local_edits', False):
        if 'graph_edit_mappings_json' not in frame.columns:
            raise ValueError('v2 prediction additionally requires graph_edit_mappings_json using atom indices for the supplied SMILES')
        keep.append('graph_edit_mappings_json')
    # Explicit whitelist: never condition on labels even when supplied by mistake.
    frame = frame[keep]
    seed_all(seed, ckpt['config']['threads'], ckpt['config']['deterministic'])
    pred, _, values = predict_frame(model, frame, ckpt['scale'], device, samples,
                                    ckpt['config']['sampling_steps'], ckpt['config']['eval_batch_size'], seed,
                                    context_hops=ckpt['config'].get('local_context_hops', 2))
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    pred.to_csv(output / 'predictions.csv', index=False)
    np.savez_compressed(output / 'samples.npz', samples=values, pair_id=frame['pair_id'].astype(str).to_numpy(dtype=str))
    dump_json({'n_pairs': len(frame), 'scope': ckpt['data_manifest']['scope'],
               'note': 'No applicability-domain or chemical-edit validity certification; inspect new structures.',
               'samples': samples, 'seed': seed, 'checkpoint_sha256': sha256(checkpoint)}, output / 'prediction_info.json')
    return len(frame)
