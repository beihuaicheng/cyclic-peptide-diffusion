"""Single-molecule graph-conditioned scalar v-diffusion for the MultiCycPermea benchmark.

This is an independent adapter for the external benchmark. It does not copy the
MultiCycPermea model. The graph featurization intentionally mirrors the user's
pair-diffusion project so the external benchmark tests the same representation
family on absolute permeability prediction.
"""
import math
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
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None or not mol.GetNumAtoms():
        raise ValueError('Invalid or empty SMILES: %r' % smiles)
    Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
    x = torch.tensor([atom_features(a) for a in mol.GetAtoms()], dtype=torch.float32)
    edges, attrs = [], []
    for b in mol.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        e = bond_features(b)
        edges.extend([[i, j], [j, i]])
        attrs.extend([e, e])
    return {
        'x': x,
        'edge_index': torch.tensor(edges, dtype=torch.long).t().contiguous() if edges else torch.zeros((2, 0), dtype=torch.long),
        'edge_attr': torch.tensor(attrs, dtype=torch.float32) if attrs else torch.zeros((0, BOND_DIM), dtype=torch.float32),
    }


def batch_graphs(graphs, device):
    xs, es, attrs, ids = [], [], [], []
    offset = 0
    for i, g in enumerate(graphs):
        xs.append(g['x'])
        es.append(g['edge_index'] + offset)
        attrs.append(g['edge_attr'])
        ids.append(torch.full((len(g['x']),), i, dtype=torch.long))
        offset += len(g['x'])
    return {
        'x': torch.cat(xs).to(device),
        'edge_index': torch.cat(es, dim=1).to(device),
        'edge_attr': torch.cat(attrs).to(device),
        'batch': torch.cat(ids).to(device),
        'num_graphs': len(graphs),
    }


class GraphEncoder(nn.Module):
    def __init__(self, hidden=96, depth=3):
        super().__init__()
        self.input = nn.Linear(ATOM_DIM, hidden)
        self.messages = nn.ModuleList([
            nn.Sequential(nn.Linear(hidden + BOND_DIM, hidden), nn.SiLU(), nn.Linear(hidden, hidden))
            for _ in range(depth)
        ])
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
        pooled = torch.cat([sums / n.clamp_min(1), sums / n.clamp_min(1).sqrt(), torch.log1p(n)], dim=1)
        return self.pool(pooled)


class SingleMoleculeVDiffusion(nn.Module):
    def __init__(self, hidden=96, depth=3, denoiser_hidden=128, time_dim=32, diffusion_steps=200,
                 aux_mse_weight=0.0, encoder_kind='original'):
        super().__init__()
        if diffusion_steps < 4 or time_dim % 2:
            raise ValueError('diffusion_steps >= 4 and even time_dim required')
        if aux_mse_weight < 0:
            raise ValueError('aux_mse_weight must be nonnegative')
        if encoder_kind in ('original', 'fusion'):
            self.encoder = GraphEncoder(hidden, depth)
        elif encoder_kind == 'gin':
            from .pretrained import GINAdapter
            self.encoder = GINAdapter(hidden)
        else:
            raise ValueError('Unknown encoder_kind: ' + encoder_kind)
        self.encoder_kind = encoder_kind
        self.aux_mse_weight = float(aux_mse_weight)
        self.net = nn.Sequential(
            nn.Linear(hidden + time_dim + 1, denoiser_hidden), nn.SiLU(),
            nn.Linear(denoiser_hidden, denoiser_hidden), nn.SiLU(),
            nn.Linear(denoiser_hidden, 1),
        )
        self.mean_head = nn.Linear(hidden, 1) if self.aux_mse_weight > 0 else None
        self.config = dict(hidden=hidden, depth=depth, denoiser_hidden=denoiser_hidden,
                           time_dim=time_dim, diffusion_steps=diffusion_steps,
                           aux_mse_weight=self.aux_mse_weight, encoder_kind=encoder_kind)
        angle = torch.linspace(0.0, math.pi / 2, diffusion_steps)
        alpha, sigma = torch.cos(angle), torch.sin(angle)
        alpha[0], alpha[-1], sigma[0], sigma[-1] = 1.0, 0.0, 0.0, 1.0
        self.register_buffer('alpha', alpha)
        self.register_buffer('sigma', sigma)
        freq = torch.exp(-math.log(10000.0) * torch.arange(time_dim // 2) / max(1, time_dim // 2 - 1))
        self.register_buffer('freq', freq)
        if encoder_kind == 'fusion':
            from .fusion import FusionEncoder
            with torch.random.fork_rng(devices=[]):
                self.encoder = FusionEncoder(self.encoder, hidden)

    def time_embedding(self, t):
        # t is integer diffusion index, normalized to [0, 1]
        u = t.float() / float(len(self.alpha) - 1)
        angles = u[:, None] * self.freq[None, :] * (2.0 * math.pi)
        return torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)

    def denoise_v(self, xt, t, condition):
        return self.net(torch.cat([xt[:, None], self.time_embedding(t), condition], dim=-1)).squeeze(-1)

    def loss(self, graph_batch, x0):
        condition = self.encoder(graph_batch)
        b = len(x0)
        t = torch.randint(1, len(self.alpha), (b,), device=x0.device)
        eps = torch.randn_like(x0)
        a, s = self.alpha[t], self.sigma[t]
        xt = a * x0 + s * eps
        v = a * eps - s * x0
        pred = self.denoise_v(xt, t, condition)
        loss = torch.mean((pred - v) ** 2)
        if self.mean_head is not None:
            loss = loss + self.aux_mse_weight * torch.mean((self.mean_head(condition).squeeze(-1) - x0) ** 2)
        return loss

    @torch.no_grad()
    def sample(self, graph_batch, n_draws=256, sampling_steps=50, generator=None):
        condition = self.encoder(graph_batch)
        b = condition.shape[0]
        # Repeat each molecule condition across independent initial noises.
        cond = condition[:, None, :].expand(b, n_draws, condition.shape[-1]).reshape(b * n_draws, -1)
        x = torch.randn((b * n_draws,), device=condition.device, generator=generator)
        indices = torch.linspace(len(self.alpha) - 1, 0, sampling_steps, device=condition.device).round().long()
        indices = torch.unique_consecutive(indices)
        if int(indices[-1]) != 0:
            indices = torch.cat([indices, indices.new_zeros(1)])
        for i in range(len(indices) - 1):
            t_idx, prev_idx = int(indices[i]), int(indices[i + 1])
            t = torch.full((len(x),), t_idx, dtype=torch.long, device=x.device)
            v = self.denoise_v(x, t, cond)
            a, s = self.alpha[t_idx], self.sigma[t_idx]
            x0 = a * x - s * v
            eps = s * x + a * v
            x = self.alpha[prev_idx] * x0 + self.sigma[prev_idx] * eps
        return x.reshape(b, n_draws)
