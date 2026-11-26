"""Prepare task-specific supervised sources using structures, never target heldout labels."""
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from rdkit import Chem, rdBase
from rdkit.Chem.Scaffolds import MurckoScaffold

ROOT = Path(__file__).resolve().parent


@lru_cache(maxsize=30000)
def key(smiles, stereo=True):
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None or len(Chem.GetMolFrags(mol)) != 1:
        return None
    if not stereo:
        Chem.RemoveStereochemistry(mol)
    return Chem.MolToSmiles(mol, isomericSmiles=stereo)


@lru_cache(maxsize=30000)
def scaffold(smiles):
    mol = Chem.MolFromSmiles(str(smiles))
    core = MurckoScaffold.GetScaffoldForMol(mol)
    if not core.GetNumAtoms():
        core = mol
    Chem.RemoveStereochemistry(core)
    return Chem.MolToSmiles(core, isomericSmiles=False)


def prepare(scenario):
    target = ROOT / 'data' / scenario
    out = ROOT / 'data/external' / scenario
    if out.exists():
        raise FileExistsError(str(out))
    structures = {}
    for split, name in [('train', 'train.csv'), ('val', 'val.csv'), ('test', 'test_smiles.csv')]:
        structures[split] = pd.read_csv(target / name, usecols=['smiles']).smiles.tolist()
    excluded = {key(s, False) for values in structures.values() for s in values}
    if None in excluded:
        raise ValueError('Invalid target structure')
    raw = pd.read_csv(ROOT / 'data/external/raw.csv', low_memory=False)
    raw['target'] = pd.to_numeric(raw.PAMPA, errors='coerce')
    flags = raw[['Detection_Limit_1', 'Detection_Limit_2']].fillna('').apply(
        lambda c: c.astype(str).str.strip().ne('')).any(axis=1)
    good = raw[~flags & np.isfinite(raw.target) & raw.target.gt(-10)].copy()
    good['smiles'] = good.SMILES.map(key)
    good['structure_group'] = good.SMILES.map(lambda s: key(s, False))
    overlap = good.structure_group.isin(excluded)
    clean = good[~overlap & good.smiles.notna()].copy()
    unique = clean.groupby('smiles', sort=True).agg(
        target=('target', 'median'), target_min=('target', 'min'), target_max=('target', 'max'),
        measurement_rows=('target', 'size'), source=('Source', lambda x: '|'.join(sorted(set(x)))),
        database_ids=('ID', lambda x: '|'.join(map(str, x))), structure_group=('structure_group', 'first')).reset_index()
    conflict = unique.target_max - unique.target_min > 0.3
    retained = unique[~conflict].copy()
    scaffold_excluded = retained.iloc[:0].copy()
    if scenario == 'ood':
        heldout = {scaffold(s) for split in ('val', 'test') for s in structures[split]}
        near = retained.smiles.map(scaffold).isin(heldout)
        scaffold_excluded = retained[near].copy()
        retained = retained[~near].copy()
    groups = sorted(retained.structure_group.unique(),
                    key=lambda s: hashlib.sha256(('external-v1:' + s).encode()).hexdigest())
    if len(groups) < 2:
        raise ValueError('Insufficient independent source groups after exclusions')
    val_groups = set(groups[:max(1, int(round(len(groups) * .2)))])
    retained['split'] = np.where(retained.structure_group.isin(val_groups), 'val', 'train')
    retained.insert(0, 'row_id', np.arange(len(retained)))
    assert not set(retained.structure_group) & excluded
    assert not set(retained[retained.split.eq('train')].structure_group) & set(retained[retained.split.eq('val')].structure_group)
    out.mkdir(parents=True)
    for split in ('train', 'val'):
        retained[retained.split.eq(split)].to_csv(out / (split + '.csv'), index=False)
    unique[conflict].to_csv(out / 'excluded_conflicts.csv', index=False)
    scaffold_excluded.to_csv(out / 'excluded_near_heldout_scaffolds.csv', index=False)
    report = dict(scenario='external_pampa', target_scenario=scenario, rdkit=rdBase.rdkitVersion,
                  raw_rows=len(raw), unflagged_numeric_above_floor_rows=len(good),
                  overlapping_target_rows_excluded=int(overlap.sum()),
                  invalid_or_disconnected_rows_excluded=int(good.smiles.isna().sum()),
                  unique_nonoverlap_molecules=len(unique), conflicting_molecules_excluded=int(conflict.sum()),
                  near_heldout_scaffolds_excluded=len(scaffold_excluded), retained_molecules=len(retained),
                  counts=retained.split.value_counts().to_dict(), source_counts=retained.source.value_counts().to_dict(),
                  target_all_splits_stereofree_overlap=0, source_train_val_stereofree_overlap=0,
                  split_rule='20% stereofree groups by SHA256(external-v1:group)',
                  assay_conditions_harmonized=False,
                  source_sha256=hashlib.sha256((ROOT / 'data/external/raw.csv').read_bytes()).hexdigest(),
                  note='Heldout structures used only for exclusion; no target heldout labels used.')
    if scenario == 'ood':
        report['scaffold_exclusion'] = dict(rule='No exact Murcko scaffold shared with target val/test', heldout_scaffold_overlap=0)
    (out / 'manifest.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))
    return report


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--scenario', choices=['ood', 'cliff'], required=True)
    prepare(p.parse_args().scenario)
