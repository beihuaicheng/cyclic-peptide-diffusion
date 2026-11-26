"""Read existing 03/09 tables; preserve provenance and construct leakage checks.

No assay conditions or experimental errors are inferred here. Source/rule/labels
are never graph features. The default grouping is molecular, NOT rule-OOD.
"""
from pathlib import Path
import hashlib
import json
import platform
import warnings
import numpy as np
import pandas as pd
from rdkit import Chem, rdBase


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def dump_json(obj, path):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def id_string(v):
    s = str(v).strip()
    # Accommodate pandas integer identifiers serialized as "1139.0".
    if s.endswith('.0') and s[:-2].isdigit():
        s = s[:-2]
    if not s or s.lower() in ('nan', 'none'):
        raise ValueError('Missing molecule identifier')
    return s

def _validate_edit_mappings(raw, smiles_a, smiles_b, expected_count=None):
    text = str(raw).strip()
    if not text:
        return '', 0
    try:
        mappings = json.loads(text)
    except Exception as exc:
        raise ValueError('Invalid graph_edit_mappings_json') from exc
    if not isinstance(mappings, list) or not mappings:
        raise ValueError('graph_edit_mappings_json must be a non-empty JSON list')
    ma, mb = Chem.MolFromSmiles(smiles_a), Chem.MolFromSmiles(smiles_b)
    if ma is None or mb is None:
        raise ValueError('Cannot validate edit mapping for invalid SMILES')
    required = ['alpha_atom_a_0based', 'alpha_atom_b_0based',
                'sidechain_atoms_a_0based', 'sidechain_atoms_b_0based']
    for mapping in mappings:
        if not isinstance(mapping, dict) or any(k not in mapping for k in required):
            raise ValueError('Edit mapping is missing required atom-index fields')
        for suffix, mol in [('a', ma), ('b', mb)]:
            alpha = int(mapping['alpha_atom_%s_0based' % suffix])
            side = [int(x) for x in mapping['sidechain_atoms_%s_0based' % suffix]]
            if not 0 <= alpha < mol.GetNumAtoms():
                raise ValueError('Edit C-alpha index out of range')
            if not side or any(x < 0 or x >= mol.GetNumAtoms() for x in side):
                raise ValueError('Edit side-chain atom index out of range/empty')
            if alpha in side:
                raise ValueError('C-alpha cannot also be an edited side-chain atom')
            bond_key = 'cut_bond_%s_0based' % suffix
            if bond_key in mapping and str(mapping[bond_key]).strip() != '':
                bond_idx = int(mapping[bond_key])
                if not 0 <= bond_idx < mol.GetNumBonds():
                    raise ValueError('Edit cut-bond index out of range')
    if expected_count not in (None, ''):
        try:
            count = int(float(expected_count))
        except Exception as exc:
            raise ValueError('Invalid graph_mapping_count') from exc
        if count != len(mappings):
            raise ValueError('graph_mapping_count disagrees with graph_edit_mappings_json')
    return json.dumps(mappings, ensure_ascii=False, separators=(',', ':')), len(mappings)


class UnionFind:
    def __init__(self):
        self.parent = {}
    def find(self, x):
        self.parent.setdefault(x, x)
        if self.parent[x] != x:
            self.parent[x] = self.find(self.parent[x])
        return self.parent[x]
    def union(self, a, b):
        x, y = self.find(a), self.find(b)
        if x != y:
            self.parent[max(x, y)] = min(x, y)


def components(df):
    uf = UnionFind()
    for a, b in zip(df['key_a'], df['key_b']):
        uf.union(a, b)
    return [uf.find(x) for x in df['key_a']]


def balanced_component_folds(df, folds, seed):
    comp = components(df)
    counts = pd.Series(comp).value_counts().to_dict()
    if len(counts) < folds:
        raise ValueError('Too few disconnected molecular components for the requested folds')
    rng = np.random.default_rng(seed)
    # Sort + seeded tie-breaks depend on structures/counts, never on target values.
    keys = sorted(counts)
    jitter = dict(zip(keys, rng.random(len(keys))))
    order = sorted(keys, key=lambda k: (-counts[k], jitter[k]))
    loads = np.zeros(folds, dtype=int)
    assignment = {}
    for key in order:
        choices = np.flatnonzero(loads == loads.min())
        f = int(rng.choice(choices))
        assignment[key] = f
        loads[f] += counts[key]
    return np.array([assignment[c] for c in comp]), comp


def structures(df):
    return set(df['key_a']) | set(df['key_b'])


def split_pairs(df, mode='components', folds=5, test_fold=0, val_fold=1,
                seed=2026, test_rules=None, val_rules=None):
    out = df.copy()
    out['split'] = 'excluded'
    if mode == 'components':
        if folds < 3 or not 0 <= test_fold < folds or not 0 <= val_fold < folds or test_fold == val_fold:
            raise ValueError('Need >=3 folds and distinct valid validation/test folds')
        fold, comp = balanced_component_folds(out, folds, seed)
        out['component'] = comp
        out['fold'] = fold
        out['split'] = np.where(fold == test_fold, 'test', np.where(fold == val_fold, 'val', 'train'))
    elif mode == 'rule':
        test_rules, val_rules = set(test_rules or []), set(val_rules or [])
        if not test_rules or not val_rules or test_rules & val_rules:
            raise ValueError('Rule mode requires disjoint --test-rules and --val-rules chosen before fitting')
        present = set(out['rule_id'])
        if not (test_rules | val_rules) <= present:
            raise ValueError('At least one requested rule is absent from this data snapshot')
        test_mask = out['rule_id'].isin(test_rules)
        test_keys = structures(out[test_mask])
        touches_test = out['key_a'].isin(test_keys) | out['key_b'].isin(test_keys)
        val_mask = out['rule_id'].isin(val_rules) & ~touches_test
        val_keys = structures(out[val_mask])
        touches_val = out['key_a'].isin(val_keys) | out['key_b'].isin(val_keys)
        train_mask = ~out['rule_id'].isin(test_rules | val_rules) & ~touches_test & ~touches_val
        out.loc[train_mask, 'split'] = 'train'
        out.loc[val_mask, 'split'] = 'val'
        out.loc[test_mask, 'split'] = 'test'
        out['component'] = components(out)
        out['fold'] = -1
    else:
        raise ValueError('Unknown split mode')
    report = audit_splits(out, strict_rules=(mode == 'rule'))
    return out, report


def audit_splits(df, strict_rules=False):
    splits = {s: df[df['split'] == s] for s in ('train', 'val', 'test')}
    if any(len(x) == 0 for x in splits.values()):
        raise ValueError('Empty train/val/test set after purging; revise the predeclared split, not the scores')
    mol_overlap, rule_overlap = {}, {}
    for a, b in [('train', 'val'), ('train', 'test'), ('val', 'test')]:
        mol_overlap[a + '_' + b] = len(structures(splits[a]) & structures(splits[b]))
        rule_overlap[a + '_' + b] = len(set(splits[a]['rule_id']) & set(splits[b]['rule_id']))
    if any(mol_overlap.values()):
        raise AssertionError('Molecule leakage detected')
    if strict_rules and any(rule_overlap.values()):
        raise AssertionError('Rule leakage detected')
    return {'counts': {s: int((df['split'] == s).sum()) for s in ['train', 'val', 'test', 'excluded']},
            'molecule_overlap': mol_overlap, 'rule_overlap': rule_overlap,
            'strict_rule_holdout': strict_rules}


def prepare(molecules_path, pairs_path, output, allow_unverified=False, columns=None, **split_kwargs):
    columns = columns or {}
    c = dict(mol_id='record_id', smiles='smiles_for_atom_indices',
             canonical='canonical_isomeric_smiles', mol_target='pampa_log10_cm_s',
             pair_a='record_id_a', pair_b='record_id_b', target='delta_log10_pampa',
             rule='rule_group_id', source='source', edit_mapping='graph_edit_mappings_json',
             mapping_count='graph_mapping_count')
    c.update(columns)
    m = pd.read_csv(molecules_path, dtype=str, keep_default_na=False)
    p = pd.read_csv(pairs_path, dtype=str, keep_default_na=False)
    for label, table, required in [('molecules', m, ['mol_id', 'smiles']),
                                   ('pairs', p, ['pair_a', 'pair_b', 'target', 'rule'])]:
        missing = [c[x] for x in required if c[x] not in table.columns]
        if missing:
            raise ValueError('%s missing %s. Run inspect and supply --columns-json; columns=%s' %
                             (label, missing, list(table.columns)))
    if len(p) == 0:
        raise ValueError('Empty pair table')
    if 'pair_ready_for_confirmed_training' in p:
        ready = pd.to_numeric(p['pair_ready_for_confirmed_training'], errors='coerce').eq(1)
    else:
        ready = pd.Series(False, index=p.index)
    n_unverified = int((~ready).sum())
    if n_unverified and not allow_unverified:
        raise ValueError('%s unverified pairs. For a clearly marked prototype only, add --allow-unverified' % n_unverified)
    # Requiring this explicit opt-in never changes protocol certification fields.
    m['_id'] = m[c['mol_id']].map(id_string)
    if m['_id'].duplicated().any():
        raise ValueError('Molecule record IDs must be unique; do not silently choose the first record')
    lookup = m.set_index('_id')
    rows, canon_cache = [], {}
    for i, row in p.iterrows():
        a, b = id_string(row[c['pair_a']]), id_string(row[c['pair_b']])
        if a not in lookup.index or b not in lookup.index:
            raise ValueError('Pair row %s has an endpoint missing from molecules table' % (i + 1))
        ma, mb = lookup.loc[a], lookup.loc[b]
        y = float(row[c['target']])
        if not np.isfinite(y):
            raise ValueError('Nonfinite target at pair row %s' % (i + 1))
        ra = str(ma[c['smiles']]).strip()
        rb = str(mb[c['smiles']]).strip()
        # Existing canonical strings are used for grouping, not regenerated silently.
        keys = []
        for record, smi in [(ma, ra), (mb, rb)]:
            if smi not in canon_cache:
                mol = Chem.MolFromSmiles(smi)
                if mol is None:
                    raise ValueError('Invalid SMILES: %s' % smi[:80])
                canon_cache[smi] = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
            existing = str(record.get(c['canonical'], '')).strip()
            keys.append(existing or canon_cache[smi])
        if keys[0] == keys[1]:
            raise ValueError('Same-structure pair found; resolve before training')
        # When available, verify target arithmetic without feeding absolute labels to model.
        if c['mol_target'] in m.columns:
            va, vb = float(ma[c['mol_target']]), float(mb[c['mol_target']])
            if not (np.isfinite(va) and np.isfinite(vb) and np.isclose(y, vb - va, atol=1e-7, rtol=0)):
                raise ValueError('Saved delta disagrees with B-A at pair row %s' % (i + 1))
        source = str(row.get(c['source'], ma.get('source', 'unknown')))
        if 'source' in m.columns and ma['source'] != mb['source']:
            raise ValueError('Cross-source pair: original same-source contract violated')
        pid = str(row.get('pair_id', '')).strip() or 'pair_%06d' % (i + 1)
        rule = str(row[c['rule']]).strip()
        if not rule:
            raise ValueError('Missing undirected rule_group_id')
        edit_json, edit_count = '', 0
        if c['edit_mapping'] in p.columns:
            expected_count = row.get(c['mapping_count'], None) if c['mapping_count'] in p.columns else None
            try:
                edit_json, edit_count = _validate_edit_mappings(row[c['edit_mapping']], ra, rb, expected_count)
            except ValueError as exc:
                raise ValueError('Invalid local edit mapping at pair row %s: %s' % (i + 1, exc))
        rows.append(dict(pair_id=pid, original_pair_row=i + 1, record_id_a=a, record_id_b=b,
                         smiles_a=ra, smiles_b=rb, key_a=keys[0], key_b=keys[1],
                         delta=y, rule_id=rule, source=source,
                         graph_edit_mappings_json=edit_json, graph_mapping_count=edit_count,
                         protocol_status=row.get('protocol_status', 'unknown'),
                         pair_ready_for_confirmed_training=int(ready.iloc[i]),
                         noise_information_available=row.get('noise_information_available', '0')))
    out = pd.DataFrame(rows)
    if out['pair_id'].duplicated().any():
        raise ValueError('Duplicate pair_id; provide stable unique row identifiers')
    # Merge equivalent canonical spellings across versions conservatively via current graph identity.
    # The full mapping is recorded; no stereochemistry-based record deletion is performed.
    alias = UnionFind()
    for smi, old in zip(out['smiles_a'], out['key_a']):
        alias.union('saved:' + old, 'current:' + canon_cache[smi])
    for smi, old in zip(out['smiles_b'], out['key_b']):
        alias.union('saved:' + old, 'current:' + canon_cache[smi])
    out['saved_key_a'], out['saved_key_b'] = out['key_a'], out['key_b']
    out['key_a'] = [alias.find('saved:' + x) for x in out['key_a']]
    out['key_b'] = [alias.find('saved:' + x) for x in out['key_b']]
    if (out['key_a'] == out['key_b']).any():
        raise ValueError('Current RDKit merges an edit pair; investigate stereochemistry version before proceeding')
    out, report = split_pairs(out, **split_kwargs)
    output = Path(output)
    if (output / 'manifest.json').exists():
        raise FileExistsError('Prepared directory already exists. Use a new directory, do not overwrite frozen splits')
    output.mkdir(parents=True, exist_ok=True)
    for name, subset in [('pairs_all.csv', out)] + [(s + '.csv', out[out['split'] == s]) for s in ['train', 'val', 'test', 'excluded']]:
        subset.to_csv(output / name, index=False)
    scale = float(np.sqrt(np.mean(np.square(out.loc[out['split'] == 'train', 'delta'].to_numpy(dtype=float)))))
    if scale < 1e-8:
        raise ValueError('Training labels have near-zero RMS; inspect the target definition')
    report.update({'scope': 'unverified_same_source_prototype' if n_unverified else 'user_marked_protocol_verified',
                   'unverified_pairs': n_unverified, 'target': 'delta = PAMPA_B - PAMPA_A in uploaded log10(cm/s)',
                   'normalization': {'kind': 'train_only_RMS_without_centering', 'scale': scale},
                   'split_config': split_kwargs, 'columns': c,
                   'input_sha256': {'molecules': sha256(molecules_path), 'pairs': sha256(pairs_path)},
                   'output_sha256': {s: sha256(output / (s + '.csv')) for s in ['train', 'val', 'test', 'pairs_all']},
                   'python': platform.python_version(), 'rdkit': rdBase.rdkitVersion,
                   'real_experimental_noise_estimated': False,
                   'local_edit_mappings_available': bool((out['graph_edit_mappings_json'].astype(str).str.len() > 0).all()),
                   'local_edit_mapping_pairs': int((out['graph_edit_mappings_json'].astype(str).str.len() > 0).sum()),
                   'local_edit_masks_used': False,
                   'notes': 'No target-driven split selection, no supervised encoder pretraining, no inferred assay conditions.'})
    dump_json(report, output / 'manifest.json')
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return report
