"""Shared bond-aware graph encoder and antisymmetric scalar v-diffusion.

v1 uses whole-molecule pair conditioning only.
v2 can additionally condition on the explicitly saved local edit mapping:
- changed side-chain atoms,
- the C-alpha anchor atom,
- a k-hop backbone/local context around C-alpha with edited side-chain atoms excluded.

Equivalent graph mappings are averaged rather than selecting one arbitrarily.
Graph inputs include available CIP/stereo features; labels, rule IDs, sources, and
assay provenance are never graph features.
"""
import json
import math
import numpy as np
import torch
from torch import nn
from rdkit import Chem


def one_hot(value, choices):
    return [float(value == x) for x in choices] + [float(value not in choices)]


def atom_features(a):
    cip = a.GetProp('_CIPCode') if a.HasProp('_CIPCode') else ('unspecified' if int(a.GetChiralTag()) else 'none')
    return (one_hot(a.GetAtomicNum(), [1, 5, 6, 7, 8, 9, 14, 15, 16, 17, 35, 53]) +
            one_hot(a.GetDegree(), [0, 1, 2, 3, 4, 5]) +
            one_hot(a.GetFormalCharge(), [-2, -1, 0, 1, 2]) +
            one_hot(str(a.GetHybridization()), ['SP', 'SP2', 'SP3', 'SP3D', 'SP3D2']) +
            one_hot(cip, ['R', 'S', 'r', 's', 'none', 'unspecified']) +
            [float(a.GetIsAromatic()), float(a.IsInRing()), a.GetTotalNumHs() / 4.0, a.GetMass() / 100.0])


def bond_features(b):
    return (one_hot(str(b.GetBondType()), ['SINGLE', 'DOUBLE', 'TRIPLE', 'AROMATIC']) +
            one_hot(str(b.GetStereo()), ['STEREONONE', 'STEREOANY', 'STEREOZ', 'STEREOE', 'STEREOCIS', 'STEREOTRANS']) +
            [float(b.GetIsConjugated()), float(b.IsInRing())])


_example = Chem.MolFromSmiles('CC')
ATOM_DIM = len(atom_features(_example.GetAtomWithIdx(0)))
BOND_DIM = len(bond_features(_example.GetBondWithIdx(0)))


def make_graph(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or not mol.GetNumAtoms():
        raise ValueError('Invalid or empty molecular SMILES')
    Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
    x = torch.tensor([atom_features(a) for a in mol.GetAtoms()], dtype=torch.float32)
    edges, attrs = [], []
    for b in mol.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        e = bond_features(b)
        edges.extend([[i, j], [j, i]])
        attrs.extend([e, e])
    return {'x': x,
            'edge_index': torch.tensor(edges, dtype=torch.long).t().contiguous() if edges else torch.zeros((2, 0), dtype=torch.long),
            'edge_attr': torch.tensor(attrs, dtype=torch.float32) if attrs else torch.zeros((0, BOND_DIM), dtype=torch.float32),
            'num_atoms': int(mol.GetNumAtoms())}


def batch_graphs(graphs, device):
    xs, es, attrs, ids, ptr = [], [], [], [], [0]
    offset = 0
    for i, g in enumerate(graphs):
        xs.append(g['x']); es.append(g['edge_index'] + offset); attrs.append(g['edge_attr'])
        ids.append(torch.full((len(g['x']),), i, dtype=torch.long))
        offset += len(g['x']); ptr.append(offset)
    return {'x': torch.cat(xs).to(device), 'edge_index': torch.cat(es, dim=1).to(device),
            'edge_attr': torch.cat(attrs).to(device), 'batch': torch.cat(ids).to(device),
            'num_graphs': len(graphs), 'ptr': ptr}


def k_hop_context(graph, alpha_atom, sidechain_atoms, hops=2):
    """Return local atom indices around C-alpha, excluding edited side-chain atoms.

    The C-alpha anchor itself is retained. Excluding the edited side chain makes the
    context branch describe the local peptide/background environment rather than
    duplicate the explicit edit branch.
    """
    n = int(graph['num_atoms'])
    alpha_atom = int(alpha_atom)
    if not 0 <= alpha_atom < n:
        raise ValueError('C-alpha index out of range')
    blocked = set(int(x) for x in sidechain_atoms)
    blocked.discard(alpha_atom)
    adjacency = [[] for _ in range(n)]
    edge_index = graph['edge_index'].cpu().numpy()
    for src, dst in edge_index.T:
        adjacency[int(src)].append(int(dst))
    seen, frontier = {alpha_atom}, {alpha_atom}
    for _ in range(int(hops)):
        nxt = set()
        for atom in frontier:
            for nbr in adjacency[atom]:
                if nbr not in blocked and nbr not in seen:
                    seen.add(nbr); nxt.add(nbr)
        frontier = nxt
        if not frontier:
            break
    return sorted(seen)


def parse_edit_mappings(raw):
    if isinstance(raw, list):
        mappings = raw
    else:
        text = str(raw).strip()
        if not text:
            raise ValueError('Missing graph_edit_mappings_json required by local-edit model')
        try:
            mappings = json.loads(text)
        except Exception as exc:
            raise ValueError('Invalid graph_edit_mappings_json') from exc
    if not isinstance(mappings, list) or not mappings:
        raise ValueError('graph_edit_mappings_json must be a non-empty JSON list')
    return mappings


class GraphEncoder(nn.Module):
    def __init__(self, hidden=96, depth=3, enable_region_pool=False):
        super().__init__()
        self.input = nn.Linear(ATOM_DIM, hidden)
        self.messages = nn.ModuleList([nn.Sequential(nn.Linear(hidden + BOND_DIM, hidden), nn.SiLU(),
                                                      nn.Linear(hidden, hidden)) for _ in range(depth)])
        self.updates = nn.ModuleList([nn.GRUCell(hidden, hidden) for _ in range(depth)])
        self.norms = nn.ModuleList([nn.LayerNorm(hidden) for _ in range(depth)])
        self.pool = nn.Sequential(nn.Linear(2 * hidden + 1, hidden), nn.SiLU(), nn.Linear(hidden, hidden))
        self.region_pool = (nn.Sequential(nn.Linear(2 * hidden + 1, hidden), nn.SiLU(), nn.Linear(hidden, hidden))
                            if enable_region_pool else None)

    @staticmethod
    def _pool_stats(values):
        if values.ndim != 2 or len(values) == 0:
            raise ValueError('Cannot pool an empty local region')
        n = values.new_tensor([[float(len(values))]])
        sums = values.sum(dim=0, keepdim=True)
        return torch.cat([sums / n, sums / n.sqrt(), torch.log1p(n)], dim=1)

    def pool_region(self, node_h, absolute_indices):
        if self.region_pool is None:
            raise RuntimeError('Local region pooling is disabled for this encoder')
        if not absolute_indices:
            raise ValueError('Local region is empty')
        idx = torch.as_tensor(absolute_indices, dtype=torch.long, device=node_h.device)
        return self.region_pool(self._pool_stats(node_h[idx])).squeeze(0)

    def forward(self, batch, return_nodes=False):
        h = self.input(batch['x'])
        src, dst = batch['edge_index']
        degree = h.new_zeros((len(h), 1))
        degree.index_add_(0, dst, h.new_ones((len(dst), 1)))
        for msg, update, norm in zip(self.messages, self.updates, self.norms):
            values = msg(torch.cat([h[src], batch['edge_attr']], dim=-1))
            agg = torch.zeros_like(h)
            agg.index_add_(0, dst, values)
            h = norm(update(agg / degree.clamp_min(1.0).sqrt(), h))
        sums = h.new_zeros((batch['num_graphs'], h.shape[-1]))
        sums.index_add_(0, batch['batch'], h)
        n = h.new_zeros((batch['num_graphs'], 1))
        n.index_add_(0, batch['batch'], h.new_ones((len(h), 1)))
        global_h = self.pool(torch.cat([sums / n.clamp_min(1), sums / n.clamp_min(1).sqrt(), torch.log1p(n)], dim=1))
        return (global_h, h) if return_nodes else global_h


class ConditionalVDiffusion(nn.Module):
    def __init__(self, hidden=96, depth=3, denoiser_hidden=128, time_dim=32,
                 diffusion_steps=200, use_local_edits=False):
        super().__init__()
        if diffusion_steps < 4 or time_dim % 2:
            raise ValueError('diffusion_steps >= 4 and even time_dim required')
        self.encoder = GraphEncoder(hidden, depth, enable_region_pool=bool(use_local_edits))
        self.use_local_edits = bool(use_local_edits)
        self.condition_blocks = 4 if self.use_local_edits else 1  # global, edit, anchor, context
        self.config = dict(hidden=hidden, depth=depth, denoiser_hidden=denoiser_hidden,
                           time_dim=time_dim, diffusion_steps=diffusion_steps,
                           use_local_edits=self.use_local_edits)
        # Each block contributes hidden directional features + 3*hidden symmetric features.
        condition_dim = self.condition_blocks * 4 * hidden
        self.net = nn.Sequential(nn.Linear(condition_dim + time_dim + 1, denoiser_hidden), nn.SiLU(),
                                 nn.Linear(denoiser_hidden, denoiser_hidden), nn.SiLU(),
                                 nn.Linear(denoiser_hidden, 1))
        angle = torch.linspace(0.0, math.pi / 2, diffusion_steps)
        alpha = torch.cos(angle); sigma = torch.sin(angle)
        alpha[0], alpha[-1], sigma[0], sigma[-1] = 1.0, 0.0, 0.0, 1.0
        self.register_buffer('alpha', alpha)
        self.register_buffer('sigma', sigma)
        self.register_buffer('freq', torch.exp(-math.log(10000.0) * torch.arange(time_dim // 2) / max(1, time_dim // 2 - 1)))

    @staticmethod
    def _pair_block(a, b):
        d = b - a
        sym = torch.cat([a + b, d.abs(), a * b], dim=-1)
        return d, sym

    def encode_pairs(self, graph_batch, a_indices, b_indices, local_a=None, local_b=None):
        if self.use_local_edits:
            if local_a is None or local_b is None:
                raise ValueError('Local-edit model requires edit/anchor/context representations')
            global_h, _ = self.encoder(graph_batch, return_nodes=True)
        else:
            global_h = self.encoder(graph_batch)
        blocks_a = [global_h[a_indices]]
        blocks_b = [global_h[b_indices]]
        if self.use_local_edits:
            for key in ('edit', 'anchor', 'context'):
                blocks_a.append(local_a[key]); blocks_b.append(local_b[key])
        directional, symmetric = [], []
        for a, b in zip(blocks_a, blocks_b):
            d, sym = self._pair_block(a, b)
            directional.append(d); symmetric.append(sym)
        return torch.cat(directional, dim=-1), torch.cat(symmetric, dim=-1)

    def predict_v(self, x, t, d, sym):
        angle = t.float().unsqueeze(-1) * self.freq.unsqueeze(0)
        te = torch.cat([torch.sin(angle), torch.cos(angle)], dim=-1)
        ab = torch.cat([x.unsqueeze(-1), te, d, sym], dim=-1)
        ba = torch.cat([-x.unsqueeze(-1), te, -d, sym], dim=-1)
        return 0.5 * (self.net(ab).squeeze(-1) - self.net(ba).squeeze(-1))

    def loss(self, x0, d, sym):
        t = torch.randint(1, len(self.alpha), (len(x0),), device=x0.device)
        eps = torch.randn_like(x0)
        a, s = self.alpha[t], self.sigma[t]
        xt = a * x0 + s * eps
        target_v = a * eps - s * x0
        pred = self.predict_v(xt, t, d, sym)
        return (pred - target_v).square().mean()

    @torch.no_grad()
    def sample(self, d, sym, n_samples=128, sampling_steps=50, generator=None, initial_noise=None):
        b = len(d)
        if sampling_steps < 2 or sampling_steps > len(self.alpha) or n_samples < 2:
            raise ValueError('2 <= sampling_steps <= diffusion_steps; n_samples >= 2')
        dd = d.repeat_interleave(n_samples, dim=0)
        ss = sym.repeat_interleave(n_samples, dim=0)
        x = (torch.randn(b, n_samples, device=d.device, generator=generator) if initial_noise is None
             else initial_noise.to(d.device)).reshape(-1)
        if x.numel() != b * n_samples:
            raise ValueError('initial_noise has wrong shape')
        times = np.unique(np.linspace(0, len(self.alpha) - 1, sampling_steps).round().astype(int))[::-1]
        for t_value, prev in zip(times[:-1], times[1:]):
            t = torch.full_like(x, int(t_value), dtype=torch.long)
            v = self.predict_v(x, t, dd, ss)
            x0 = self.alpha[t_value] * x - self.sigma[t_value] * v
            eps = self.sigma[t_value] * x + self.alpha[t_value] * v
            x = self.alpha[prev] * x0 + self.sigma[prev] * eps
        return x.reshape(b, n_samples)


def _absolute(ptr, graph_index, local_indices):
    start = int(ptr[int(graph_index)])
    return [start + int(i) for i in local_indices]


def _local_representations(model, node_h, graph_batch, graph_index, graph, mapping, side_key, alpha_key, context_hops):
    side = [int(x) for x in mapping[side_key]]
    alpha = int(mapping[alpha_key])
    context = k_hop_context(graph, alpha, side, hops=context_hops)
    edit = model.encoder.pool_region(node_h, _absolute(graph_batch['ptr'], graph_index, side))
    anchor = model.encoder.pool_region(node_h, _absolute(graph_batch['ptr'], graph_index, [alpha]))
    ctx = model.encoder.pool_region(node_h, _absolute(graph_batch['ptr'], graph_index, context))
    return edit, anchor, ctx


def encode_frame(model, frame, cache, device, context_hops=2):
    names = list(dict.fromkeys(list(frame['smiles_a']) + list(frame['smiles_b'])))
    for smi in names:
        if smi not in cache:
            cache[smi] = make_graph(smi)
    idx = {s: i for i, s in enumerate(names)}
    graphs = [cache[s] for s in names]
    graph_batch = batch_graphs(graphs, device)
    ia = torch.tensor([idx[s] for s in frame['smiles_a']], dtype=torch.long, device=device)
    ib = torch.tensor([idx[s] for s in frame['smiles_b']], dtype=torch.long, device=device)
    if not model.use_local_edits:
        return model.encode_pairs(graph_batch, ia, ib)
    if 'graph_edit_mappings_json' not in frame.columns:
        raise ValueError('Prepared frame lacks graph_edit_mappings_json required for v2 local-edit conditioning')
    global_h, node_h = model.encoder(graph_batch, return_nodes=True)
    local_a = {k: [] for k in ('edit', 'anchor', 'context')}
    local_b = {k: [] for k in ('edit', 'anchor', 'context')}
    for row_index, (_, row) in enumerate(frame.iterrows()):
        mappings = parse_edit_mappings(row['graph_edit_mappings_json'])
        ga_idx, gb_idx = int(ia[row_index]), int(ib[row_index])
        ga, gb = graphs[ga_idx], graphs[gb_idx]
        reps_a = {k: [] for k in local_a}; reps_b = {k: [] for k in local_b}
        for mapping in mappings:
            ea, aa, ca = _local_representations(model, node_h, graph_batch, ga_idx, ga, mapping,
                                                'sidechain_atoms_a_0based', 'alpha_atom_a_0based', context_hops)
            eb, ab, cb = _local_representations(model, node_h, graph_batch, gb_idx, gb, mapping,
                                                'sidechain_atoms_b_0based', 'alpha_atom_b_0based', context_hops)
            for key, value in [('edit', ea), ('anchor', aa), ('context', ca)]: reps_a[key].append(value)
            for key, value in [('edit', eb), ('anchor', ab), ('context', cb)]: reps_b[key].append(value)
        for key in local_a:
            local_a[key].append(torch.stack(reps_a[key], dim=0).mean(dim=0))
            local_b[key].append(torch.stack(reps_b[key], dim=0).mean(dim=0))
    local_a = {k: torch.stack(v, dim=0) for k, v in local_a.items()}
    local_b = {k: torch.stack(v, dim=0) for k, v in local_b.items()}
    # Reuse the already-computed global/node pass instead of calling encoder twice.
    blocks_a = [global_h[ia], local_a['edit'], local_a['anchor'], local_a['context']]
    blocks_b = [global_h[ib], local_b['edit'], local_b['anchor'], local_b['context']]
    directional, symmetric = [], []
    for a, b in zip(blocks_a, blocks_b):
        d, sym = model._pair_block(a, b)
        directional.append(d); symmetric.append(sym)
    return torch.cat(directional, dim=-1), torch.cat(symmetric, dim=-1)
