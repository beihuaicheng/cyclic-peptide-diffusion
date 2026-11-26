#!/usr/bin/env python
"""CLI: inspect, prepare, train, evaluate, predict. Run --help for exact arguments."""
import argparse
import json
from pathlib import Path
import pandas as pd


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    q = sub.add_parser('inspect')
    q.add_argument('--molecules', required=True); q.add_argument('--pairs', required=True)
    q = sub.add_parser('prepare')
    q.add_argument('--molecules', required=True); q.add_argument('--pairs', required=True)
    q.add_argument('--out', required=True); q.add_argument('--allow-unverified', action='store_true')
    q.add_argument('--columns-json'); q.add_argument('--split-mode', choices=['components', 'rule'], default='components')
    q.add_argument('--folds', type=int, default=5); q.add_argument('--test-fold', type=int, default=0)
    q.add_argument('--val-fold', type=int, default=1); q.add_argument('--split-seed', type=int, default=2026)
    q.add_argument('--test-rules', nargs='+'); q.add_argument('--val-rules', nargs='+')
    q = sub.add_parser('train')
    q.add_argument('--prepared', required=True); q.add_argument('--run', required=True)
    q.add_argument('--config', default='configs/v1.json'); q.add_argument('--allow-unverified', action='store_true')
    q.add_argument('--device'); q.add_argument('--epochs', type=int); q.add_argument('--seed', type=int)
    q.add_argument('--pretrained-encoder'); q.add_argument('--encoder-learning-rate', type=float)
    q.add_argument('--freeze-encoder-epochs', type=int)
    q = sub.add_parser('evaluate')
    q.add_argument('--checkpoint', required=True); q.add_argument('--prepared', required=True)
    q.add_argument('--out', required=True); q.add_argument('--subset', choices=['val', 'test'], default='val')
    q.add_argument('--unlock-test', action='store_true'); q.add_argument('--allow-unverified', action='store_true')
    q.add_argument('--samples', type=int, default=256); q.add_argument('--seed', type=int, default=1729)
    q.add_argument('--device', default='auto')
    q = sub.add_parser('predict')
    q.add_argument('--checkpoint', required=True); q.add_argument('--input', required=True)
    q.add_argument('--out', required=True); q.add_argument('--samples', type=int, default=256)
    q.add_argument('--seed', type=int, default=1729); q.add_argument('--device', default='auto')
    a = p.parse_args()
    if a.command == 'inspect':
        for path in [a.molecules, a.pairs]:
            table = pd.read_csv(path, nrows=3)
            print(path, '\ncolumns:', list(table.columns), '\n', table.to_string(index=False), '\n')
    elif a.command == 'prepare':
        from cdd.data import prepare
        columns = json.loads(Path(a.columns_json).read_text(encoding='utf-8')) if a.columns_json else None
        prepare(a.molecules, a.pairs, a.out, a.allow_unverified, columns=columns,
                mode=a.split_mode, folds=a.folds, test_fold=a.test_fold, val_fold=a.val_fold,
                seed=a.split_seed, test_rules=a.test_rules, val_rules=a.val_rules)
    elif a.command == 'train':
        from cdd.engine import train
        cfg = json.loads(Path(a.config).read_text(encoding='utf-8'))
        overrides = {'device': 'device', 'epochs': 'epochs', 'seed': 'seed',
                     'pretrained_encoder': 'pretrained_encoder_checkpoint',
                     'encoder_learning_rate': 'encoder_learning_rate',
                     'freeze_encoder_epochs': 'freeze_encoder_epochs'}
        for argument, name in overrides.items():
            if getattr(a, argument) is not None:
                cfg[name] = getattr(a, argument)
        print(json.dumps(train(a.prepared, a.run, cfg, a.allow_unverified), ensure_ascii=False, indent=2))
    elif a.command == 'evaluate':
        from cdd.engine import evaluate
        print(json.dumps(evaluate(a.checkpoint, a.prepared, a.out, a.subset, a.unlock_test,
                                  a.allow_unverified, a.samples, a.seed, a.device), ensure_ascii=False, indent=2))
    else:
        from cdd.engine import predict_new
        print('predicted pairs:', predict_new(a.checkpoint, a.input, a.out, a.samples, a.seed, a.device))


if __name__ == '__main__':
    main()
