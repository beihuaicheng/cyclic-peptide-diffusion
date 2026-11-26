"""Build external PAMPA splits; never read target validation/test labels."""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from rdkit import Chem, rdBase

ROOT = Path(__file__).resolve().parent


def key(smiles, stereo=True):
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None or len(Chem.GetMolFrags(mol)) != 1:
        raise ValueError('Invalid or disconnected molecule')
    if not stereo:
        Chem.RemoveStereochemistry(mol)
    return Chem.MolToSmiles(mol, isomericSmiles=stereo)


def prepare():
    out = ROOT / 'data/external/prepared'
    if out.exists():
        raise FileExistsError('Preserve previous prepared data: ' + str(out))
    excluded = set()
    for name in ('train.csv', 'val.csv', 'test_smiles.csv'):
        frame = pd.read_csv(ROOT / 'data/id' / name, usecols=['smiles'])
        excluded.update(key(s, False) for s in frame.smiles)
    raw = pd.read_csv(ROOT / 'data/external/candidates.csv')
    raw['target'] = pd.to_numeric(raw.PAMPA, errors='coerce')
    flagged = raw[['Detection_Limit_1', 'Detection_Limit_2']].fillna('').apply(
        lambda c: c.astype(str).str.strip().ne('')).any(axis=1)
    # -10 is used as an artificial floor in this database, even in an unflagged row.
    good = raw[~flagged & np.isfinite(raw.target) & raw.target.gt(-10)].copy()
    good['smiles'] = good.SMILES.map(key)
    good['structure_group'] = good.smiles.map(lambda s: key(s, False))
    overlap = good.structure_group.isin(excluded)
    clean = good[~overlap].copy()
    # One molecule per row. Retain provenance and replicate disagreement for review.
    unique = clean.groupby('smiles', sort=True).agg(
        target=('target', 'median'), target_min=('target', 'min'), target_max=('target', 'max'),
        measurement_rows=('target', 'size'), source=('Source', lambda x: '|'.join(sorted(set(x)))),
        database_ids=('ID', lambda x: '|'.join(map(str, x))),
        structure_group=('structure_group', 'first')).reset_index()
    # Conservative exclusion of molecules with conflicting replicate measurements.
    conflict = unique.target_max - unique.target_min > 0.3
    retained = unique[~conflict].copy()
    groups = sorted(retained.structure_group.unique(),
                    key=lambda s: hashlib.sha256(('external-v1:' + s).encode()).hexdigest())
    nval = max(1, int(round(len(groups) * 0.2)))
    val_groups = set(groups[:nval])
    retained['split'] = np.where(retained.structure_group.isin(val_groups), 'val', 'train')
    retained.insert(0, 'row_id', np.arange(len(retained)))
    out.mkdir(parents=True)
    for split in ('train', 'val'):
        retained[retained.split.eq(split)].to_csv(out / (split + '.csv'), index=False)
    unique[conflict].to_csv(out / 'excluded_conflicting_replicates.csv', index=False)
    report = dict(scenario='external_pampa', rdkit=rdBase.rdkitVersion,
                  raw_candidate_rows=len(raw), unflagged_finite_above_floor_rows=len(good),
                  excluded_overlap_rows=int(overlap.sum()), unique_molecules_before_conflict_filter=len(unique),
                  excluded_conflicting_molecules=int(conflict.sum()),
                  retained_unique_molecules=len(retained),
                  counts=retained.split.value_counts().to_dict(),
                  sources=retained.source.value_counts().to_dict(),
                  train_val_stereofree_overlap=0, target_all_splits_stereofree_overlap=0,
                  split_rule='20% of stereofree groups ordered by SHA256 external-v1 prefix',
                  labels='PAMPA log10(cm/s); no second log transform',
                  replicate_rule='isomeric canonical molecule median; exclude spread > 0.3',
                  assay_conditions_harmonized=False,
                  note='Pilot candidates only; missing quality flags do not certify assay comparability. No target heldout labels read.')
    assert not set(retained[retained.split.eq('train')].structure_group) & set(retained[retained.split.eq('val')].structure_group)
    (out / 'manifest.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))
    return report


if __name__ == '__main__':
    prepare()
