"""Synthetic-only v1/v2 tests. Not a PAMPA benchmark or chemistry validation.

Run: python tests/smoke_test.py --out checks/local_smoke_v2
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
from rdkit import Chem, rdBase
from cdd.data import prepare, dump_json, split_pairs
from cdd.model import make_graph, batch_graphs, ConditionalVDiffusion, encode_frame
from cdd.engine import (train, evaluate, predict_new, empirical_crps, load_checkpoint,
                        seed_all, environment)
from cdd.pretraining import (canonical_smiles, load_pretrained_encoder,
                             purge_pretraining_data)


def mapping_for_smiles(smi, group_symbol):
    mol = Chem.MolFromSmiles(smi)
    chiral = [a for a in mol.GetAtoms() if int(a.GetChiralTag())]
    assert len(chiral) == 1
    alpha = chiral[0].GetIdx()
    candidates = [a.GetIdx() for a in chiral[0].GetNeighbors() if a.GetSymbol() == group_symbol]
    assert len(candidates) == 1
    side = candidates[0]
    cut = mol.GetBondBetweenAtoms(alpha, side).GetIdx()
    return alpha, [side], cut


def synthetic_tables(folder):
    rows, pairs, maps = [], [], {}
    groups = [('O', 0), ('F', 1), ('N', 2)]
    for j in range(1, 13):
        ids, vals = [], []
        for group, k in groups:
            smi = 'C' * j + '[C@H](' + group + ')C(=O)N'
            mol = Chem.MolFromSmiles(smi)
            assert mol is not None
            identifier = 'SYN_%02d_%d' % (j, k)
            value = 0.03 * j + 0.20 * k + 0.02 * np.sin(j * k)
            rows.append(dict(record_id=identifier, smiles_for_atom_indices=smi,
                             canonical_isomeric_smiles=Chem.MolToSmiles(mol, isomericSmiles=True),
                             pampa_log10_cm_s=value, source='SYNTHETIC_NOT_PAMPA'))
            ids.append(identifier); vals.append(value)
            maps[identifier] = mapping_for_smiles(smi, group)
        for a, b in [(0, 1), (0, 2), (1, 2)]:
            aa, sa, ca = maps[ids[a]]; ab, sb, cb = maps[ids[b]]
            edit = [dict(alpha_atom_a_0based=aa, alpha_atom_b_0based=ab,
                         sidechain_atoms_a_0based=sa, sidechain_atoms_b_0based=sb,
                         cut_bond_a_0based=ca, cut_bond_b_0based=cb)]
            pairs.append(dict(pair_id='SYN_PAIR_%03d' % len(pairs), record_id_a=ids[a], record_id_b=ids[b],
                              delta_log10_pampa=vals[b] - vals[a], rule_group_id='SYN_RULE_%d_%d' % (a, b),
                              source='SYNTHETIC_NOT_PAMPA', graph_edit_mappings_json=json.dumps(edit),
                              graph_mapping_count=1, protocol_status='synthetic_test_only',
                              pair_ready_for_confirmed_training=0, noise_information_available=0))
    folder.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(folder / 'molecules.csv', index=False)
    pd.DataFrame(pairs).to_csv(folder / 'pairs.csv', index=False)
    return folder / 'molecules.csv', folder / 'pairs.csv'


def reverse_one(row):
    mappings = json.loads(row['graph_edit_mappings_json'])
    rev = []
    for m in mappings:
        rev.append(dict(alpha_atom_a_0based=m['alpha_atom_b_0based'],
                        alpha_atom_b_0based=m['alpha_atom_a_0based'],
                        sidechain_atoms_a_0based=m['sidechain_atoms_b_0based'],
                        sidechain_atoms_b_0based=m['sidechain_atoms_a_0based'],
                        cut_bond_a_0based=m.get('cut_bond_b_0based'),
                        cut_bond_b_0based=m.get('cut_bond_a_0based')))
    out = row.copy()
    out['smiles_a'], out['smiles_b'] = row['smiles_b'], row['smiles_a']
    out['graph_edit_mappings_json'] = json.dumps(rev)
    return out


def run_checks(out):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    checks = {}
    seed_all(7)
    r = np.random.default_rng(7)
    samples = r.normal(size=(8, 11)); y = r.normal(size=8)
    brute = np.abs(samples - y[:, None]).mean(1) - 0.5 * np.abs(samples[:, :, None] - samples[:, None, :]).mean((1, 2))
    checks['crps_matches_pairwise_formula'] = bool(np.allclose(brute, empirical_crps(samples, y), atol=1e-12))
    x0 = torch.randn(10); eps = torch.randn(10); angle = torch.rand(10) * 1.5
    a, s = angle.cos(), angle.sin(); xt = a * x0 + s * eps; v = a * eps - s * x0
    checks['velocity_inverse'] = bool(torch.allclose(a * xt - s * v, x0, atol=1e-6))
    ga, gb = make_graph('C[C@H](O)C(=O)N'), make_graph('C[C@@H](O)C(=O)N')
    checks['enantiomer_atom_features_differ'] = not torch.equal(ga['x'], gb['x'])

    # Pure algebraic antisymmetry for v2 condition dimensions.
    model = ConditionalVDiffusion(hidden=32, depth=2, denoiser_hidden=48, time_dim=16,
                                  diffusion_steps=32, use_local_edits=True)
    model.eval()
    d, sym = torch.randn(4, 4 * 32), torch.randn(4, 12 * 32)
    x, t = torch.randn(4), torch.tensor([1, 5, 15, 31])
    checks['v2_antisymmetric_denoiser_max_error'] = float((model.predict_v(x, t, d, sym) + model.predict_v(-x, t, -d, sym)).detach().abs().max())
    z = torch.randn(4, 16)
    ab = model.sample(d, sym, n_samples=16, sampling_steps=12, initial_noise=z)
    ba = model.sample(-d, sym, n_samples=16, sampling_steps=12, initial_noise=-z)
    checks['v2_paired_sampling_reflection_max_error'] = float((ab + ba).abs().max())
    assert checks['v2_antisymmetric_denoiser_max_error'] < 1e-6
    assert checks['v2_paired_sampling_reflection_max_error'] < 1e-6

    with tempfile.TemporaryDirectory(prefix='cdd_v2_synthetic_') as td:
        root = Path(td)
        mp, pp = synthetic_tables(root / 'input')
        log = io.StringIO()
        with contextlib.redirect_stdout(log):
            manifest = prepare(mp, pp, root / 'prepared', allow_unverified=True, mode='components', folds=5,
                               test_fold=0, val_fold=1, seed=2026)
        checks['local_edit_mappings_preserved'] = manifest.get('local_edit_mappings_available') is True
        train_df = pd.read_csv(root / 'prepared' / 'train.csv')
        assert train_df['graph_edit_mappings_json'].astype(str).str.len().min() > 0

        # A supervised absolute-label pretraining set must exclude all downstream
        # validation/test endpoints before an encoder checkpoint can be accepted.
        pretraining_source = root / 'pretraining_source'
        pretraining_source.mkdir()
        val_df = pd.read_csv(root / 'prepared' / 'val.csv')
        test_df = pd.read_csv(root / 'prepared' / 'test.csv')
        exposed = [val_df.iloc[0]['smiles_a'], test_df.iloc[0]['smiles_b']]
        novel = ['CCO', 'CCN', 'CCC']
        for split, heldout_smi, novel_smi in zip(('train', 'val', 'test'),
                                                 exposed + [exposed[0]], novel):
            pd.DataFrame([
                {'smiles': heldout_smi, 'canonical_smiles': canonical_smiles(heldout_smi), 'target': 0.1},
                {'smiles': novel_smi, 'canonical_smiles': canonical_smiles(novel_smi), 'target': 0.2},
            ]).to_csv(pretraining_source / (split + '.csv'), index=False)
        source_manifest = {'scenario': 'synthetic', 'scope': 'synthetic pretraining audit test',
                           'rdkit': rdBase.rdkitVersion}
        dump_json(source_manifest, pretraining_source / 'manifest.json')
        purged_manifest = purge_pretraining_data(pretraining_source, root / 'prepared',
                                                 root / 'pretraining_purged')
        audit = purged_manifest['pretraining_leakage_audit']
        checks['pretraining_purge_removed_heldout_structures'] = (
            audit['removed_counts']['train'] == 1 and audit['removed_counts']['val'] == 1 and
            all(v == 0 for v in audit['overlap_after_purge'].values()))

        source_model = ConditionalVDiffusion(hidden=32, depth=2, denoiser_hidden=48,
                                             time_dim=16, diffusion_steps=32,
                                             use_local_edits=False)
        with torch.no_grad():
            source_model.encoder.input.bias.fill_(0.125)
        pretrained_checkpoint = root / 'pretrained_encoder.pt'
        torch.save({'model': source_model.state_dict(), 'model_config': source_model.config,
                    'manifest': purged_manifest, 'environment': environment(), 'epoch': 3},
                   pretrained_checkpoint)
        rejected_checkpoint = root / 'unpurged_encoder.pt'
        torch.save({'model': source_model.state_dict(), 'model_config': source_model.config,
                    'manifest': source_manifest, 'environment': environment(), 'epoch': 3},
                   rejected_checkpoint)
        target_model = ConditionalVDiffusion(hidden=32, depth=2, denoiser_hidden=48,
                                             time_dim=16, diffusion_steps=32,
                                             use_local_edits=True)
        rejected = False
        try:
            load_pretrained_encoder(target_model, rejected_checkpoint,
                                    root / 'prepared' / 'manifest.json')
        except ValueError as exc:
            rejected = 'lacks a downstream leakage audit' in str(exc)
        checks['unpurged_pretraining_checkpoint_rejected'] = rejected
        transfer = load_pretrained_encoder(target_model, pretrained_checkpoint,
                                           root / 'prepared' / 'manifest.json')
        checks['pretrained_encoder_loaded'] = bool(transfer['loaded_encoder_keys'])
        checks['local_pool_initialized_from_global_pool'] = all(
            torch.equal(a, b) for a, b in zip(target_model.encoder.pool.parameters(),
                                              target_model.encoder.region_pool.parameters()))

        # Local representation must reverse exactly when A/B and mapping sides are swapped.
        v2 = ConditionalVDiffusion(hidden=32, depth=2, denoiser_hidden=48, time_dim=16,
                                   diffusion_steps=32, use_local_edits=True)
        one = train_df.iloc[[0]].copy()
        rev = pd.DataFrame([reverse_one(one.iloc[0])])
        cache = {}
        d1, s1 = encode_frame(v2, one, cache, torch.device('cpu'), context_hops=2)
        d2, s2 = encode_frame(v2, rev, cache, torch.device('cpu'), context_hops=2)
        checks['local_condition_direction_reversal_max_error'] = float((d1 + d2).detach().abs().max())
        checks['local_condition_symmetric_reversal_max_error'] = float((s1 - s2).detach().abs().max())
        assert checks['local_condition_direction_reversal_max_error'] < 1e-6
        assert checks['local_condition_symmetric_reversal_max_error'] < 1e-6

        cfg = dict(hidden=32, depth=2, denoiser_hidden=48, time_dim=16, diffusion_steps=32,
                   sampling_steps=12, epochs=2, eval_every=1, validation_samples=16,
                   batch_size=8, eval_batch_size=8, seed=7, device='cpu', threads=2,
                   use_local_edits=True, local_context_hops=2)
        with contextlib.redirect_stdout(log):
            report = train(root / 'prepared', root / 'run', cfg, allow_unverified=True)
        checks['synthetic_v2_two_epoch_training_completed'] = report['status'] == 'training_completed'
        checks['training_report_marks_local_edits'] = report['local_edit_masks_used'] is True
        checks['training_did_not_evaluate_test'] = report['test_evaluated'] is False
        result = evaluate(root / 'run' / 'best.pt', root / 'prepared', root / 'eval', subset='val',
                          allow_unverified=True, samples=16, device='cpu')
        checks['validation_crps_finite'] = bool(np.isfinite(result['crps']))
        checks['evaluation_marks_local_edits'] = result['local_edit_masks_used'] is True
        trained, _ = load_checkpoint(root / 'run' / 'best.pt', torch.device('cpu'))
        trained.train(); trained.zero_grad()
        ecache = {}; dd, ss = encode_frame(trained, train_df.iloc[:4], ecache, torch.device('cpu'), context_hops=2)
        scale = manifest['normalization']['scale']
        loss = trained.loss(torch.tensor(train_df['delta'].iloc[:4].to_numpy(dtype=np.float32) / scale), dd, ss)
        loss.backward()
        gn = sum(float(p.grad.abs().sum()) for p in trained.encoder.parameters() if p.grad is not None)
        checks['v2_encoder_receives_nonzero_gradient'] = gn > 0

        pretrained_cfg = dict(cfg)
        pretrained_cfg.update(pretrained_encoder_checkpoint=str(pretrained_checkpoint),
                              encoder_learning_rate=3e-5, freeze_encoder_epochs=1)
        with contextlib.redirect_stdout(log):
            pretrained_report = train(root / 'prepared', root / 'pretrained_run',
                                      pretrained_cfg, allow_unverified=True)
        pretrain_history = pd.read_csv(root / 'pretrained_run' / 'history.csv')
        checks['pretrained_training_completed'] = pretrained_report['pretrained_encoder_used'] is True
        checks['encoder_frozen_then_unfrozen'] = (
            bool(pretrain_history.iloc[0]['encoder_backbone_frozen']) is True and
            bool(pretrain_history.iloc[1]['encoder_backbone_frozen']) is False)
        _, pretrained_saved = load_checkpoint(root / 'pretrained_run' / 'best.pt', torch.device('cpu'))
        checks['downstream_checkpoint_records_pretraining'] = bool(
            pretrained_saved['pretraining']['checkpoint_sha256'])
        (out / 'synthetic_execution_log.txt').write_text(log.getvalue(), encoding='utf-8')
        pd.read_csv(root / 'run' / 'history.csv').to_csv(out / 'synthetic_training_history.csv', index=False)

    for k, value in checks.items():
        if isinstance(value, bool):
            assert value, 'Failed check: ' + k
    result = {'status': 'passed', 'data_kind': 'synthetic_only_not_PAMPA',
              'real_PAMPA_training_run': False,
              'environment': environment(), 'checks': checks}
    dump_json(result, out / 'test_report.json')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', default='checks/local_smoke_v2')
    args = parser.parse_args()
    print(json.dumps(run_checks(args.out), ensure_ascii=False, indent=2))
