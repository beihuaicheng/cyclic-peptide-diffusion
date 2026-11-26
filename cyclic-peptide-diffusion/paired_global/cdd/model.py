"""Shared bond-aware graph encoder and antisymmetric scalar v-diffusion.

This is an original small prototype, not a reproduction of CARD or Chemprop.
Graph inputs include available CIP/stereo features, no target/provenance fields.
"""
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
            'edge_attr': torch.tensor(attrs, dtype=torch.float32) if attrs else torch.zeros((0, BOND_DIM), dtype=torch.float32)}


def batch_graphs(graphs, device):
    xs, es, attrs, ids = [], [], [], []
    offset = 0
    for i, g in enumerate(graphs):
        xs.append(g['x']); es.append(g['edge_index'] + offset); attrs.append(g['edge_attr'])
        ids.append(torch.full((len(g['x']),), i, dtype=torch.long))
        offset += len(g['x'])
    return {'x': torch.cat(xs).to(device), 'edge_index': torch.cat(es, dim=1).to(device),
            'edge_attr': torch.cat(attrs).to(device), 'batch': torch.cat(ids).to(device),
            'num_graphs': len(graphs)}


class GraphEncoder(nn.Module):
    def __init__(self, hidden=96, depth=3):
        super().__init__()
        self.input = nn.Linear(ATOM_DIM, hidden)
        self.messages = nn.ModuleList([nn.Sequential(nn.Linear(hidden + BOND_DIM, hidden), nn.SiLU(),
                                                      nn.Linear(hidden, hidden)) for _ in range(depth)])
        self.updates = nn.ModuleList([nn.GRUCell(hidden, hidden) for _ in range(depth)])
        self.norms = nn.ModuleList([nn.LayerNorm(hidden) for _ in range(depth)])
        self.pool = nn.Sequential(nn.Linear(2 * hidden + 1, hidden), nn.SiLU(), nn.Linear(hidden, hidden))

    def forward(self, batch):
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
        return self.pool(torch.cat([sums / n.clamp_min(1), sums / n.clamp_min(1).sqrt(), torch.log1p(n)], dim=1))


class ConditionalVDiffusion(nn.Module):
    def __init__(self, hidden=96, depth=3, denoiser_hidden=128, time_dim=32, diffusion_steps=200):
        super().__init__()
        if diffusion_steps < 4 or time_dim % 2:
            raise ValueError('diffusion_steps >= 4 and even time_dim required')
        self.encoder = GraphEncoder(hidden, depth)
        self.config = dict(hidden=hidden, depth=depth, denoiser_hidden=denoiser_hidden,
                           time_dim=time_dim, diffusion_steps=diffusion_steps)
        self.net = nn.Sequential(nn.Linear(4 * hidden + time_dim + 1, denoiser_hidden), nn.SiLU(),
                                 nn.Linear(denoiser_hidden, denoiser_hidden), nn.SiLU(),
                                 nn.Linear(denoiser_hidden, 1))
        # Bounded cosine v-parameterization: t in [0,1], alpha^2+sigma^2=1.
        # The terminal state is exactly pure noise; no near-zero-alpha division is used.
        angle = torch.linspace(0.0, math.pi / 2, diffusion_steps)
        alpha = torch.cos(angle); sigma = torch.sin(angle)
        alpha[0], alpha[-1], sigma[0], sigma[-1] = 1.0, 0.0, 0.0, 1.0
        self.register_buffer('alpha', alpha)
        self.register_buffer('sigma', sigma)
        self.register_buffer('freq', torch.exp(-math.log(10000.0) * torch.arange(time_dim // 2) / max(1, time_dim // 2 - 1)))

    def encode_pairs(self, graph_batch, a_indices, b_indices):
        h = self.encoder(graph_batch)
        a, b = h[a_indices], h[b_indices]
        d = b - a
        sym = torch.cat([a + b, d.abs(), a * b], dim=-1)
        return d, sym

    def predict_v(self, x, t, d, sym):
        angle = t.float().unsqueeze(-1) * self.freq.unsqueeze(0)
        te = torch.cat([torch.sin(angle), torch.cos(angle)], dim=-1)
        ab = torch.cat([x.unsqueeze(-1), te, d, sym], dim=-1)
        ba = torch.cat([-x.unsqueeze(-1), te, -d, sym], dim=-1)
        # Shared deterministic network gives v(-x,B,A) = -v(x,A,B).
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
        # Eta=0 DDIM update, random initial noise. No property-value clipping.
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


def encode_frame(model, frame, cache, device):
    names = list(dict.fromkeys(list(frame['smiles_a']) + list(frame['smiles_b'])))
    for smi in names:
        if smi not in cache:
            cache[smi] = make_graph(smi)
    idx = {s: i for i, s in enumerate(names)}
    graph_batch = batch_graphs([cache[s] for s in names], device)
    ia = torch.tensor([idx[s] for s in frame['smiles_a']], dtype=torch.long, device=device)
    ib = torch.tensor([idx[s] for s in frame['smiles_b']], dtype=torch.long, device=device)
    return model.encode_pairs(graph_batch, ia, ib)
