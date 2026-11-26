"""Matched continuation of both arms of the completed supervised transfer pilot."""
import argparse
import json
from pathlib import Path
import pandas as pd
import torch
from mcdb.engine import train, evaluate, dump_json, sha256
from run_task_pretrain import ROOT, METRICS, audit
from ensemble import ensemble

GROUPS = ('target_only', 'task_pretrained')


def validate_runs(previous, prepared, seeds):
    previous, prepared = Path(previous), Path(prepared)
    status = json.loads((previous / 'status.json').read_text())
    if status['status'] != 'completed' or status['test_evaluated'] is not False:
        raise ValueError('Use a completed validation-only task_pretrain run')
    manifest = json.loads((prepared / 'manifest.json').read_text())
    target_train = pd.read_csv(prepared / 'train.csv', usecols=['target'])
    mean = float(target_train.target.mean())
    scale = float(target_train.target.std(ddof=0))
    result = {}
    matched = ['hidden', 'depth', 'denoiser_hidden', 'time_dim', 'diffusion_steps',
               'sampling_steps', 'epochs', 'batch_size', 'eval_batch_size', 'lr',
               'weight_decay', 'aux_mse_weight', 'grad_clip', 'validate_every',
               'validation_draws', 'selection_metric', 'patience_evaluations',
               'eval_seed', 'threads', 'deterministic']
    for seed in seeds:
        if seed not in status['seeds']:
            raise ValueError('Seed missing from previous completed run: %d' % seed)
        pair = []
        for group in GROUPS:
            path = previous / ('%s_seed%d' % (group, seed)) / 'best.pt'
            saved = torch.load(path, map_location='cpu', weights_only=True)
            if saved['config']['seed'] != seed or saved['model_config']['encoder_kind'] != 'original':
                raise ValueError('Checkpoint seed / architecture mismatch: ' + str(path))
            if saved['manifest'] != manifest:
                raise ValueError('Checkpoint target manifest differs')
            for split in ('train', 'val'):
                if saved.get('prepared_sha256', {}).get(split) != sha256(prepared / (split + '.csv')):
                    raise ValueError('Checkpoint target rows differ: ' + split)
            if abs(saved['target_mean'] - mean) > 1e-10 or abs(saved['target_scale'] - scale) > 1e-10:
                raise ValueError('Checkpoint target normalization differs')
            if saved['config']['selection_metric'] != 'mse':
                raise ValueError('This continuation comparison requires MSE selection')
            if group == 'task_pretrained':
                report = json.loads((path.parent / 'full_model_load_report.json').read_text())
                if report.get('kind') != 'complete_supervised_diffusion' or report.get('strict') is not True:
                    raise ValueError('Missing complete supervised transfer provenance')
            result[(group, seed)] = (path.resolve(), saved)
            pair.append(saved)
        if pair[0]['model_config'] != pair[1]['model_config']:
            raise ValueError('Paired model architectures differ')
        for key in matched:
            if pair[0]['config'].get(key) != pair[1]['config'].get(key):
                raise ValueError('Paired training configuration differs: ' + key)
    return result


def continuation_config(saved, checkpoint, epochs, device):
    cfg = dict(saved['config'])
    # Old source-stage paths are not needed: only the supplied final weights are read.
    for key in ('baseline_checkpoint', 'full_model_checkpoint', 'encoder_checkpoint'):
        cfg.pop(key, None)
    cfg.update(epochs=epochs, lr=3e-5, device=device,
               full_model_checkpoint=str(checkpoint),
               normalization_reference=dict(mean=saved['target_mean'], scale=saved['target_scale']))
    return cfg


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--previous-root', required=True, help='Completed experiments/task_full_v1 directory')
    p.add_argument('--out', required=True)
    p.add_argument('--epochs', type=int, default=50)
    p.add_argument('--seeds', nargs='+', type=int, default=[7, 42, 123, 2026])
    p.add_argument('--device', default='cuda')
    a = p.parse_args()
    if a.epochs < 1 or len(set(a.seeds)) != len(a.seeds):
        raise ValueError('Positive epochs and distinct seeds required')
    audit()
    prepared = ROOT / 'data/id'
    runs = validate_runs(a.previous_root, prepared, a.seeds)
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=False)
    status = dict(status='running', test_evaluated=False, seeds=a.seeds,
                  previous_root=str(Path(a.previous_root).resolve()), epochs=a.epochs, lr=3e-5,
                  checkpoint_sha256={'%s_seed%d' % key: sha256(value[0]) for key, value in runs.items()},
                  protocol='Fresh AdamW per arm, all parameters trainable; epoch0 eligible; paired continuation budget',
                  limitation='Earlier external pretraining adds source updates; total historical compute is not matched')
    dump_json(status, out / 'status.json')
    rows = []
    try:
        # Re-evaluate starting weights with the same draws and seed as final reporting.
        # Do not rely on prediction files copied from a different run.
        for stage in ('before', 'after'):
            for group in GROUPS:
                evaluations = []
                for seed in a.seeds:
                    checkpoint, saved = runs[(group, seed)]
                    if stage == 'before':
                        evaluation = out / ('before_%s_seed%d' % (group, seed))
                    else:
                        run = out / ('continue_%s_seed%d' % (group, seed))
                        print('START continue_%s seed=%d' % (group, seed), flush=True)
                        cfg = continuation_config(saved, checkpoint, a.epochs, a.device)
                        train(prepared, run, cfg)
                        checkpoint = run / 'best.pt'
                        evaluation = run / 'val_eval'
                    met = evaluate(prepared, checkpoint, evaluation, samples=256,
                                   seed=saved['config']['eval_seed'], device=a.device)
                    rows.append(dict(stage=stage, group=group, seed=seed, **{k: met[k] for k in METRICS}))
                    pd.DataFrame(rows).to_csv(out / 'validation_per_seed.csv', index=False)
                    evaluations.append(evaluation)
                ensemble(evaluations, out / ('%s_%s_ensemble' % (stage, group)))
        frame = pd.DataFrame(rows)
        summary = frame.groupby(['stage', 'group'])[METRICS].agg(['mean', 'std'])
        summary.to_csv(out / 'validation_summary.csv')
        comparisons = {}
        for stage in ('before', 'after'):
            changes = []
            for metric in METRICS:
                pivot = frame[frame.stage.eq(stage)].pivot(index='seed', columns='group', values=metric)
                delta = pivot.task_pretrained - pivot.target_only
                lower = metric in ('mse', 'mae', 'rmse', 'crps')
                higher = metric in ('r2', 'pcc', 'scc')
                changes.append(dict(metric=metric, mean_change=float(delta.mean()),
                                    std_change=float(delta.std(ddof=1)) if len(delta) > 1 else None,
                                    n_seeds=len(delta),
                                    seeds_improved=int((delta < 0 if lower else delta > 0).sum()) if lower or higher else None))
            comparisons[stage] = changes
        dump_json(dict(subset='val', test_used=False,
                       comparison='task_pretrained_minus_target_only', changes=comparisons), out / 'paired_changes.json')
        improvement = []
        for group in GROUPS:
            for metric in METRICS:
                pivot = frame[frame.group.eq(group)].pivot(index='seed', columns='stage', values=metric)
                delta = pivot.after - pivot.before
                improvement.append(dict(group=group, metric=metric, mean_change=float(delta.mean()),
                                        std_change=float(delta.std(ddof=1)) if len(delta) > 1 else None))
        dump_json(dict(subset='val', comparison='after_minus_before', changes=improvement),
                  out / 'continuation_changes.json')
        print(summary.to_string(), flush=True)
    except Exception:
        status['status'] = 'failed'
        dump_json(status, out / 'status.json')
        raise
    status['status'] = 'completed'
    dump_json(status, out / 'status.json')


if __name__ == '__main__':
    main()
