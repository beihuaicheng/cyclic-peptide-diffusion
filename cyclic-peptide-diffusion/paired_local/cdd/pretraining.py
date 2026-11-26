"""Leakage-safe encoder pretraining utilities.

The downstream target is an exact difference of endpoint PAMPA labels. A
single-molecule pretraining set must therefore exclude every validation/test
endpoint before supervised pretraining.
"""
from copy import deepcopy
from pathlib import Path

import pandas as pd
from rdkit import Chem, rdBase

from .data import dump_json, sha256


def canonical_smiles(value):
    mol = Chem.MolFromSmiles(str(value).strip())
    if mol is None or not mol.GetNumAtoms():
        raise ValueError('Invalid or empty SMILES during pretraining leakage audit')
    Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)


def _canonical_column(frame, candidates, label):
    column = next((name for name in candidates if name in frame.columns), None)
    if column is None:
        raise ValueError('%s lacks a structure column; tried %s' % (label, candidates))
    return frame[column].map(canonical_smiles), column


def _downstream_heldout(prepared):
    prepared = Path(prepared)
    heldout, details = set(), {}
    for split in ('val', 'test'):
        path = prepared / (split + '.csv')
        if not path.exists():
            raise FileNotFoundError('Missing downstream held-out split: %s' % path)
        frame = pd.read_csv(path)
        split_keys = set()
        columns = {}
        for side in ('a', 'b'):
            values, column = _canonical_column(
                frame,
                ['smiles_' + side, 'smiles_for_atom_indices_' + side,
                 'structure_key_' + side, 'key_' + side],
                '%s split endpoint %s' % (split, side.upper()),
            )
            split_keys.update(values)
            columns[side] = column
        heldout.update(split_keys)
        details[split] = {'rows': int(len(frame)), 'unique_structures': int(len(split_keys)),
                          'columns': columns, 'sha256': sha256(path)}
    return heldout, details


def purge_pretraining_data(pretraining, downstream, output):
    """Remove downstream validation/test structures from all pretraining splits."""
    pretraining, downstream, output = Path(pretraining), Path(downstream), Path(output)
    if output.exists():
        raise FileExistsError('Output exists; use a new audited directory: %s' % output)
    source_manifest_path = pretraining / 'manifest.json'
    downstream_manifest_path = downstream / 'manifest.json'
    if not source_manifest_path.exists() or not downstream_manifest_path.exists():
        raise FileNotFoundError('Both pretraining and downstream directories require manifest.json')

    import json
    source_manifest = json.loads(source_manifest_path.read_text(encoding='utf-8'))
    downstream_manifest = json.loads(downstream_manifest_path.read_text(encoding='utf-8'))
    source_rdkit = source_manifest.get('rdkit') or source_manifest.get('environment', {}).get('rdkit')
    downstream_rdkit = downstream_manifest.get('rdkit')
    for label, version in [('pretraining', source_rdkit), ('downstream', downstream_rdkit)]:
        if version and version != rdBase.rdkitVersion:
            raise RuntimeError('%s manifest RDKit %s differs from current %s' %
                               (label, version, rdBase.rdkitVersion))

    heldout, heldout_details = _downstream_heldout(downstream)
    frames, excluded, source_counts, removed_counts, output_counts, overlap_after = {}, [], {}, {}, {}, {}
    source_hashes = {}
    for split in ('train', 'val', 'test'):
        path = pretraining / (split + '.csv')
        if not path.exists():
            raise FileNotFoundError('Missing pretraining split: %s' % path)
        frame = pd.read_csv(path)
        canonical, structure_column = _canonical_column(
            frame, ['canonical_smiles', 'smiles', 'SMILES'], 'pretraining ' + split)
        frame = frame.copy()
        frame['canonical_smiles'] = canonical
        mask = frame['canonical_smiles'].isin(heldout)
        removed = frame.loc[mask].copy()
        removed['_purged_from_split'] = split
        excluded.append(removed)
        kept = frame.loc[~mask].reset_index(drop=True)
        frames[split] = kept
        source_counts[split] = int(len(frame))
        removed_counts[split] = int(mask.sum())
        output_counts[split] = int(len(kept))
        overlap_after[split] = int(kept['canonical_smiles'].isin(heldout).sum())
        source_hashes[split] = sha256(path)
        if not len(kept):
            raise ValueError('Purging removed the entire pretraining %s split' % split)
        if structure_column != 'canonical_smiles':
            frames[split]['canonical_smiles_source_column'] = structure_column
    if any(overlap_after.values()):
        raise AssertionError('Downstream held-out structures remain after purge')

    output.mkdir(parents=True)
    output_hashes = {}
    for split, frame in frames.items():
        path = output / (split + '.csv')
        frame.to_csv(path, index=False)
        output_hashes[split] = sha256(path)
    excluded_frame = pd.concat(excluded, ignore_index=True)
    excluded_path = output / 'excluded_downstream_heldout.csv'
    excluded_frame.to_csv(excluded_path, index=False)
    output_hashes['excluded_downstream_heldout'] = sha256(excluded_path)

    audit = {
        'policy': 'exclude_downstream_val_test_exact_canonical_isomeric_structure',
        'target_leakage_reason': 'downstream delta equals endpoint_B absolute label minus endpoint_A absolute label',
        'downstream_manifest_sha256': sha256(downstream_manifest_path),
        'downstream_split_sha256': heldout_details,
        'downstream_heldout_unique_structures': int(len(heldout)),
        'source_pretraining_manifest_sha256': sha256(source_manifest_path),
        'source_split_sha256': source_hashes,
        'source_counts': source_counts,
        'removed_counts': removed_counts,
        'output_counts': output_counts,
        'overlap_after_purge': overlap_after,
        'canonicalization': 'RDKit canonical isomeric SMILES',
        'rdkit': rdBase.rdkitVersion,
    }
    manifest = deepcopy(source_manifest)
    manifest['scope'] = str(source_manifest.get('scope', 'single-molecule pretraining')) + \
        '; purged against downstream validation/test endpoints'
    manifest['counts'] = output_counts
    manifest['files'] = {split: split + '.csv' for split in ('train', 'val', 'test')}
    manifest['source_sha256_before_purge'] = source_hashes
    manifest['output_sha256'] = output_hashes
    manifest['pretraining_leakage_audit'] = audit
    dump_json(manifest, output / 'manifest.json')
    return manifest


def load_pretrained_encoder(model, checkpoint, downstream_manifest_path,
                            require_leakage_audit=True):
    """Load only an architecture-compatible GraphEncoder from a checkpoint."""
    import torch

    checkpoint, downstream_manifest_path = Path(checkpoint), Path(downstream_manifest_path)
    ckpt = torch.load(checkpoint, map_location='cpu', weights_only=True)
    environment = ckpt.get('environment', {})
    if environment.get('rdkit') and environment['rdkit'] != rdBase.rdkitVersion:
        raise RuntimeError('Pretraining checkpoint RDKit differs from current graph featurization')
    source_config = ckpt.get('model_config', ckpt.get('model_cfg', {}))
    for key in ('hidden', 'depth'):
        if key in source_config and int(source_config[key]) != int(model.config[key]):
            raise ValueError('Pretrained encoder %s=%s but downstream model requires %s' %
                             (key, source_config[key], model.config[key]))

    source_manifest = ckpt.get('manifest', ckpt.get('data_manifest', {}))
    audit = source_manifest.get('pretraining_leakage_audit', {}) if isinstance(source_manifest, dict) else {}
    expected_manifest_sha = sha256(downstream_manifest_path)
    if require_leakage_audit:
        if not audit:
            raise ValueError('Pretraining checkpoint lacks a downstream leakage audit; purge and retrain it first')
        if audit.get('downstream_manifest_sha256') != expected_manifest_sha:
            raise ValueError('Pretraining leakage audit belongs to a different downstream manifest')
        if any(int(v) for v in audit.get('overlap_after_purge', {}).values()):
            raise ValueError('Pretraining leakage audit reports remaining held-out overlap')

    state = ckpt.get('model', ckpt.get('model_state'))
    if not isinstance(state, dict):
        raise ValueError('Pretraining checkpoint lacks a supported model state dictionary')
    source_encoder = {name[len('encoder.'):]: value for name, value in state.items()
                      if name.startswith('encoder.')}
    target_state = model.encoder.state_dict()
    transferable = {name for name in target_state if not name.startswith('region_pool.')}
    missing = sorted(transferable - set(source_encoder))
    unexpected = sorted(set(source_encoder) - transferable)
    if missing or unexpected:
        raise ValueError('Incompatible pretrained GraphEncoder keys; missing=%s unexpected=%s' %
                         (missing, unexpected))
    for name in transferable:
        if tuple(source_encoder[name].shape) != tuple(target_state[name].shape):
            raise ValueError('Shape mismatch for pretrained encoder key %s' % name)
    incompatible = model.encoder.load_state_dict(source_encoder, strict=False)
    expected_missing = sorted(name for name in target_state if name.startswith('region_pool.'))
    if sorted(incompatible.missing_keys) != expected_missing or incompatible.unexpected_keys:
        raise RuntimeError('Unexpected encoder load result: %s' % (incompatible,))
    region_initialized = model.encoder.region_pool is not None
    if region_initialized:
        model.encoder.region_pool.load_state_dict(model.encoder.pool.state_dict())

    return {
        'checkpoint': str(checkpoint.resolve()),
        'checkpoint_sha256': sha256(checkpoint),
        'source_epoch': ckpt.get('epoch'),
        'loaded_encoder_keys': sorted(transferable),
        'loaded_encoder_parameter_tensors': int(len(transferable)),
        'region_pool_initialized_from_global_pool': bool(region_initialized),
        'leakage_audit_required': bool(require_leakage_audit),
        'downstream_manifest_sha256': expected_manifest_sha,
        'pretraining_leakage_audit': audit,
    }


def encoder_backbone_parameters(model):
    return [parameter for name, parameter in model.encoder.named_parameters()
            if not name.startswith('region_pool.')]


def set_encoder_backbone_trainable(model, trainable):
    for parameter in encoder_backbone_parameters(model):
        parameter.requires_grad = bool(trainable)


def pretrained_optimizer_groups(model, encoder_learning_rate, learning_rate):
    backbone = encoder_backbone_parameters(model)
    backbone_ids = {id(parameter) for parameter in backbone}
    new_parameters = [parameter for parameter in model.parameters() if id(parameter) not in backbone_ids]
    if len(backbone_ids) + len(new_parameters) != len(list(model.parameters())):
        raise AssertionError('Optimizer parameter groups are incomplete or duplicated')
    return [
        {'params': backbone, 'lr': float(encoder_learning_rate), 'group_name': 'pretrained_encoder'},
        {'params': new_parameters, 'lr': float(learning_rate), 'group_name': 'new_downstream_layers'},
    ]
