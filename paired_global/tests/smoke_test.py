"""Synthetic-only tests. Not a PAMPA benchmark and not a chemistry validation.

Run: python tests/smoke_test.py --out checks/local_smoke
"""
import argparse
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import torch
from rdkit import Chem
from cdd.data import prepare, dump_json, split_pairs
from cdd.model import make_graph, batch_graphs, ConditionalVDiffusion, encode_frame
from cdd.engine import (train, evaluate, predict_new, empirical_crps, load_checkpoint,
                        resolve_device, seed_all, environment)


def synthetic_tables(folder):
    rows, pairs = [], []
    for j in range(1, 13):
        ids, vals = [], []
        for k, group in enumerate(['O', 'F', 'N']):
            smi = 'C' * j + '[C@H](' + group + ')C(=O)N'
            mol = Chem.MolFromSmiles(smi)
            assert mol is not None
            identifier = 'SYN_%02d_%d' % (j, k)
            # Arbitrary synthetic numbers, not measured or simulated permeability.
            value = 0.03 * j + 0.20 * k + 0.02 * np.sin(j * k)
            rows.append(dict(record_id=identifier, smiles_for_atom_indices=smi,
                             canonical_isomeric_smiles=Chem.MolToSmiles(mol, isomericSmiles=True),
                             pampa_log10_cm_s=value, source='SYNTHETIC_NOT_PAMPA'))
            ids.append(identifier); vals.append(value)
        for a, b in [(0, 1), (0, 2), (1, 2)]:
            pairs.append(dict(pair_id='SYN_PAIR_%03d' % len(pairs), record_id_a=ids[a], record_id_b=ids[b],
                              delta_log10_pampa=vals[b] - vals[a], rule_group_id='SYN_RULE_%d_%d' % (a, b),
                              source='SYNTHETIC_NOT_PAMPA', protocol_status='synthetic_test_only',
                              pair_ready_for_confirmed_training=0, noise_information_available=0))
    folder.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(folder / 'molecules.csv', index=False)
    pd.DataFrame(pairs).to_csv(folder / 'pairs.csv', index=False)
    return folder / 'molecules.csv', folder / 'pairs.csv'


def run_checks(out):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    checks = {}
    seed_all(7)
    # Check empirical CRPS against a direct pairwise implementation.
    r = np.random.default_rng(7)
    samples = r.normal(size=(8, 11)); y = r.normal(size=8)
    brute = np.abs(samples - y[:, None]).mean(1) - 0.5 * np.abs(samples[:, :, None] - samples[:, None, :]).mean((1, 2))
    checks['crps_matches_pairwise_formula'] = bool(np.allclose(brute, empirical_crps(samples, y), atol=1e-12))
    # Algebraic inverse of velocity parameterization.
    x0 = torch.randn(10); eps = torch.randn(10); angle = torch.rand(10) * 1.5
    a, s = angle.cos(), angle.sin(); xt = a * x0 + s * eps; v = a * eps - s * x0
    checks['velocity_inverse'] = bool(torch.allclose(a * xt - s * v, x0, atol=1e-6))
    # Chirality and invariance to equivalent atom orderings.
    ga, gb = make_graph('C[C@H](O)C(=O)N'), make_graph('C[C@@H](O)C(=O)N')
    checks['enantiomer_atom_features_differ'] = not torch.equal(ga['x'], gb['x'])
    model = ConditionalVDiffusion(hidden=32, depth=2, denoiser_hidden=48, time_dim=16, diffusion_steps=32)
    model.eval()
    original = 'C[C@H](O)C(=O)N'
    equiv = Chem.MolToSmiles(Chem.MolFromSmiles(original), canonical=False, doRandom=True, isomericSmiles=True)
    with torch.no_grad():
        h = model.encoder(batch_graphs([make_graph(original), make_graph(equiv)], torch.device('cpu')))
    checks['equivalent_smiles_encoding_max_error'] = float((h[0] - h[1]).abs().max())
    assert checks['equivalent_smiles_encoding_max_error'] < 5e-5
    d, sym = torch.randn(4, 32), torch.randn(4, 96)
    x, t = torch.randn(4), torch.tensor([1, 5, 15, 31])
    checks['antisymmetric_denoiser_max_error'] = float((model.predict_v(x, t, d, sym) + model.predict_v(-x, t, -d, sym)).detach().abs().max())
    z = torch.randn(4, 16)
    ab = model.sample(d, sym, n_samples=16, sampling_steps=12, initial_noise=z)
    ba = model.sample(-d, sym, n_samples=16, sampling_steps=12, initial_noise=-z)
    checks['paired_sampling_reflection_max_error'] = float((ab + ba).abs().max())
    assert checks['antisymmetric_denoiser_max_error'] < 1e-6
    assert checks['paired_sampling_reflection_max_error'] < 1e-6
    # Oracle v prediction should reproduce any fixed x0 exactly at t=0.
    oracle = ConditionalVDiffusion(hidden=32, depth=1, denoiser_hidden=16, time_dim=8, diffusion_steps=32)
    def oracle_v(x, t, d, sym):
        return (oracle.alpha[t] * x - d[:, 0]) / oracle.sigma[t]
    oracle.predict_v = oracle_v
    od = torch.randn(4, 32)
    got = oracle.sample(od, sym, 16, 12, initial_noise=z)
    checks['oracle_sampler_max_error'] = float((got - od[:, :1]).abs().max())
    assert checks['oracle_sampler_max_error'] < 1e-5
    # Rule-purged split on a minimal independent-edge fixture.
    rframe = pd.DataFrame({'key_a': ['a'+str(i) for i in range(9)],
                           'key_b': ['b'+str(i) for i in range(9)],
                           'rule_id': ['rt']*3 + ['rv']*3 + ['rr']*3})
    _, rr = split_pairs(rframe, mode='rule', test_rules=['rt'], val_rules=['rv'])
    checks['rule_split_zero_molecule_overlap'] = not any(rr['molecule_overlap'].values())
    checks['rule_split_zero_rule_overlap'] = not any(rr['rule_overlap'].values())
    with tempfile.TemporaryDirectory(prefix='cdd_synthetic_') as td:
        root = Path(td)
        mp, pp = synthetic_tables(root / 'input')
        try:
            prepare(mp, pp, root / 'should_reject', allow_unverified=False)
        except ValueError as e:
            checks['unverified_data_requires_opt_in'] = 'unverified pairs' in str(e)
        else:
            checks['unverified_data_requires_opt_in'] = False
        log = io.StringIO()
        with contextlib.redirect_stdout(log):
            manifest = prepare(mp, pp, root / 'prepared', allow_unverified=True, mode='components', folds=5,
                               test_fold=0, val_fold=1, seed=2026)
        checks['synthetic_component_counts'] = manifest['counts']
        checks['component_zero_molecule_overlap'] = not any(manifest['molecule_overlap'].values())
        cfg = dict(hidden=32, depth=2, denoiser_hidden=48, time_dim=16, diffusion_steps=32,
                   sampling_steps=12, epochs=2, eval_every=1, validation_samples=16,
                   batch_size=8, eval_batch_size=8, seed=7, device='cpu', threads=2)
        with contextlib.redirect_stdout(log):
            report = train(root / 'prepared', root / 'run', cfg, allow_unverified=True)
        checks['synthetic_two_epoch_training_completed'] = report['status'] == 'training_completed'
        checks['training_did_not_evaluate_test'] = report['test_evaluated'] is False
        try:
            evaluate(root / 'run' / 'best.pt', root / 'prepared', root / 'locked', subset='test', allow_unverified=True)
        except ValueError as e:
            checks['test_evaluation_locked'] = 'locked' in str(e)
        else:
            checks['test_evaluation_locked'] = False
        result = evaluate(root / 'run' / 'best.pt', root / 'prepared', root / 'eval', subset='val',
                          allow_unverified=True, samples=16, device='cpu')
        checks['validation_crps_finite'] = bool(np.isfinite(result['crps']))
        demo = pd.DataFrame({'pair_id':['DEMO_ONLY'], 'smiles_a':['C[C@H](O)C(=O)N'],
                             'smiles_b':['C[C@H](F)C(=O)N']})
        demo.to_csv(root / 'new.csv', index=False)
        checks['checkpoint_reload_and_new_pair_prediction'] = predict_new(root / 'run' / 'best.pt', root / 'new.csv',
                                                                         root / 'newpred', samples=16, device='cpu') == 1
        df = pd.read_csv(root / 'prepared' / 'train.csv')
        expected_scale = float(np.sqrt(np.mean(np.square(df['delta']))))
        checks['scale_fitted_on_training_only'] = np.isclose(expected_scale, manifest['normalization']['scale']).item()
        trained, _ = load_checkpoint(root / 'run' / 'best.pt', torch.device('cpu'))
        trained.train(); trained.zero_grad()
        ecache = {}; dd, ss = encode_frame(trained, df.iloc[:4], ecache, torch.device('cpu'))
        loss = trained.loss(torch.tensor(df['delta'].iloc[:4].to_numpy(dtype=np.float32) / expected_scale), dd, ss)
        loss.backward()
        gn = sum(float(p.grad.abs().sum()) for p in trained.encoder.parameters() if p.grad is not None)
        checks['encoder_receives_nonzero_gradient'] = gn > 0
        (out / 'synthetic_execution_log.txt').write_text(log.getvalue(), encoding='utf-8')
        # Save diagnostics, not synthetic checkpoint weights, to avoid mistaking them for a PAMPA model.
        pd.read_csv(root / 'run' / 'history.csv').to_csv(out / 'synthetic_training_history.csv', index=False)
    for k, value in checks.items():
        if isinstance(value, bool):
            assert value, 'Failed check: ' + k
    result = {'status': 'passed', 'data_kind': 'synthetic_only_not_PAMPA',
              'real_PAMPA_training_run': False, 'real_CSV_adapter_validated': False,
              'environment': environment(), 'checks': checks}
    dump_json(result, out / 'test_report.json')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', default='checks/local_smoke')
    args = parser.parse_args()
    print(json.dumps(run_checks(args.out), ensure_ascii=False, indent=2))
