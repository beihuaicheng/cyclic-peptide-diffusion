"""Independent scaffold OOD/OR Cliff supervised pretraining and matched continuation."""
import argparse
import json
from pathlib import Path
import pandas as pd
from rdkit import rdBase
from mcdb.engine import train, evaluate, dump_json, sha256
from ensemble import ensemble

ROOT = Path(__file__).resolve().parent
METRICS = ['mse', 'mae', 'rmse', 'r2', 'pcc', 'scc', 'crps', 'coverage_90', 'width_90']
GROUPS = ('target_only', 'task_pretrained')


def audit():
    expected = json.loads((ROOT / 'input_integrity.json').read_text())
    if rdBase.rdkitVersion != expected['rdkit']:
        raise ValueError('Use RDKit ' + expected['rdkit'])
    for name, digest in expected['files'].items():
        if sha256(ROOT / name) != digest:
            raise ValueError('Frozen input differs: ' + name)
    return expected


def summarize(rows, out):
    frame = pd.DataFrame(rows)
    frame.to_csv(out / 'validation_per_seed.csv', index=False)
    summary = frame.groupby(['stage', 'group'])[METRICS].agg(['mean', 'std'])
    summary.to_csv(out / 'validation_summary.csv')
    changes = {}
    for stage in frame.stage.unique():
        entries = []
        for metric in METRICS:
            paired = frame[frame.stage.eq(stage)].pivot(index='seed', columns='group', values=metric)
            delta = paired.task_pretrained - paired.target_only
            lower = metric in ('mse', 'mae', 'rmse', 'crps')
            higher = metric in ('r2', 'pcc', 'scc')
            entries.append(dict(metric=metric, mean_change=float(delta.mean()),
                                std_change=float(delta.std(ddof=1)) if len(delta) > 1 else None,
                                n_seeds=len(delta),
                                seeds_improved=int((delta < 0 if lower else delta > 0).sum()) if lower or higher else None))
        changes[stage] = entries
    dump_json(dict(subset='val', test_used=False, comparison='task_pretrained_minus_target_only',
                   changes=changes), out / 'paired_changes.json')
    print(summary.to_string(), flush=True)


def run_scenario(name, out, args):
    target, source = ROOT / 'data' / name, ROOT / 'data/external' / name
    manifest = json.loads((target / 'manifest.json').read_text())
    source_manifest = json.loads((source / 'manifest.json').read_text())
    frame = pd.read_csv(target / 'train.csv', usecols=['target'])
    normalization = dict(mean=float(frame.target.mean()), scale=float(frame.target.std(ddof=0)))
    base = json.loads((ROOT / 'historical_config.json').read_text())
    out.mkdir(parents=True, exist_ok=False)
    status = dict(status='running', scenario=name, benchmark_name=manifest['benchmark_name'],
                  official_membership=False, seeds=args.seeds, test_evaluated=False,
                  normalization=normalization, validation_filter=manifest['validation_filter'],
                  validation_count=manifest['evaluation_counts']['val'], external_source=source_manifest,
                  pretrain_epochs=args.pretrain_epochs, target_epochs=args.epochs,
                  continuation_epochs=args.continue_epochs, continuation_lr=3e-5,
                  source_extra_compute_matched=False)
    dump_json(status, out / 'status.json')
    rows = []
    try:
        for seed in args.seeds:
            cfg = dict(base, seed=seed, device=args.device, encoder_kind='original',
                       normalization_reference=normalization)
            pretrain = out / ('source_pretrain_seed%d' % seed)
            print('START %s source_pretrain seed=%d' % (name, seed), flush=True)
            train(source, pretrain, dict(cfg, epochs=args.pretrain_epochs))
            for group in GROUPS:
                current = dict(cfg, epochs=args.epochs)
                if group == 'task_pretrained':
                    current['full_model_checkpoint'] = str(pretrain / 'best.pt')
                initial = out / ('%s_seed%d' % (group, seed))
                for stage in ('base', 'continued'):
                    if stage == 'base':
                        run = initial
                    else:
                        run = out / ('continue_%s_seed%d' % (group, seed))
                        current = dict(cfg, epochs=args.continue_epochs, lr=3e-5,
                                       full_model_checkpoint=str(initial / 'best.pt'))
                    print('START %s %s %s seed=%d' % (name, stage, group, seed), flush=True)
                    train(target, run, current)
                    met = evaluate(target, run / 'best.pt', run / 'val_eval', samples=256,
                                   device=args.device, paper_protocol=True)
                    if met['n'] != manifest['evaluation_counts']['val']:
                        raise ValueError('Validation evaluation count differs')
                    rows.append(dict(stage=stage, group=group, seed=seed,
                                     **{key: met[key] for key in METRICS}))
                    pd.DataFrame(rows).to_csv(out / 'validation_per_seed.csv', index=False)
        for stage in ('base', 'continued'):
            for group in GROUPS:
                prefix = '' if stage == 'base' else 'continue_'
                met = ensemble([out / ('%s%s_seed%d/val_eval' % (prefix, group, s)) for s in args.seeds],
                               out / ('%s_%s_ensemble' % (stage, group)))
                # Keep dataset identity explicit in the exported ensemble report.
                dump_json(dict(met, benchmark_name=manifest['benchmark_name'], official_membership=False,
                               evaluation_filter=manifest['evaluation_filter']),
                          out / ('%s_%s_ensemble' % (stage, group)) / 'val_metrics.json')
        summarize(rows, out)
    except Exception:
        status['status'] = 'failed'
        dump_json(status, out / 'status.json')
        raise
    status['status'] = 'completed'
    dump_json(status, out / 'status.json')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--scenario', choices=['ood', 'cliff', 'both'], default='both')
    p.add_argument('--out', required=True)
    p.add_argument('--device', default='cuda')
    p.add_argument('--seeds', type=int, nargs='+', default=[7, 42, 123, 2026])
    p.add_argument('--pretrain-epochs', type=int, default=100)
    p.add_argument('--epochs', type=int, default=200)
    p.add_argument('--continue-epochs', type=int, default=50)
    a = p.parse_args()
    if min(a.pretrain_epochs, a.epochs, a.continue_epochs) < 1 or len(set(a.seeds)) != len(a.seeds):
        raise ValueError('Positive epoch budgets and distinct seeds required')
    integrity = audit()
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=False)
    scenarios = ['ood', 'cliff'] if a.scenario == 'both' else [a.scenario]
    status = dict(status='running', scenarios=scenarios, test_evaluated=False,
                  official_membership=False, input_integrity=integrity)
    dump_json(status, out / 'status.json')
    try:
        for name in scenarios:
            run_scenario(name, out / name, a)
    except Exception:
        status['status'] = 'failed'
        dump_json(status, out / 'status.json')
        raise
    status['status'] = 'completed'
    dump_json(status, out / 'status.json')


if __name__ == '__main__':
    main()
