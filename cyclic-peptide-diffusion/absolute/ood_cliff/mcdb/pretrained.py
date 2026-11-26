"""Original graph batching for whole-model supervised transfer (no GIN dependency)."""
from functools import lru_cache
from .model import make_graph, batch_graphs


@lru_cache(maxsize=8192)
def cached_graph(smiles):
    return make_graph(smiles)


def model_batch(model, smiles, device):
    if model.encoder_kind != 'original':
        raise ValueError('This experiment requires the original complete diffusion model')
    return batch_graphs([cached_graph(str(s)) for s in smiles], device)


def initialize_encoder(model, checkpoint):
    raise ValueError('Encoder-only initialization is not used in this experiment')
