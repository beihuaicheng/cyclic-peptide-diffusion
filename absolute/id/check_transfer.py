"""Small real training check of full transfer and normalization safeguards."""
import argparse
import json
from pathlib import Path
import pandas as pd
import torch
from mcdb.engine import train, load_checkpoint, resolve_device, dump_json, seed_all
from mcdb.pretrained import model_batch
from run_task_pretrain import ROOT, audit


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', required=True)
    p.add_argument('--device', default='cpu')
    a = p.parse_args()
    audit()
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=False)
    for domain, path in [('source', ROOT / 'data/external/prepared'), ('target', ROOT / 'data/id')]:
        directory = out / domain
        directory.mkdir()
        dump_json(dict(scenario=domain), directory / 'manifest.json')
        for split, count in [('train', 8), ('val', 4)]:
            pd.read_csv(path / (split + '.csv')).head(count).to_csv(directory / (split + '.csv'), index=False)
    cfg = dict(json.loads((ROOT / 'historical_config.json').read_text()), hidden=16, depth=1,
               denoiser_hidden=32, time_dim=8, diffusion_steps=12, sampling_steps=4,
               validation_draws=8, batch_size=4, eval_batch_size=4, epochs=1,
               validate_every=1, encoder_kind='original', device=a.device,
               normalization_reference=dict(mean=-5.7, scale=0.8))
    train(out / 'source', out / 'source_run', cfg)
    checkpoint = out / 'source_run/best.pt'
    # Zero learning rate isolates transfer: every parameter and prediction must agree.
    transfer = dict(cfg, lr=0.0, full_model_checkpoint=str(checkpoint))
    train(out / 'target', out / 'transfer_run', transfer)
    device = resolve_device(a.device)
    original, before = load_checkpoint(checkpoint, device)
    copied, after = load_checkpoint(out / 'transfer_run/best.pt', device)
    assert before['model_config'] == after['model_config']
    for name in before['model']:
        assert torch.equal(before['model'][name], after['model'][name]), name
    assert all(p.requires_grad for p in copied.parameters())
    # Each trainable subsystem must receive nonzero gradients from the supervised loss.
    seed_all(42)
    copied.train()
    frame = pd.read_csv(out / 'target/train.csv').head(4)
    graph = model_batch(copied, frame.smiles.tolist(), device)
    y = torch.tensor((frame.target.to_numpy() + 5.7) / 0.8, dtype=torch.float32, device=device)
    copied.loss(graph, y).backward()
    for prefix in ('encoder.', 'net.', 'mean_head.'):
        assert any(p.grad is not None and p.grad.abs().sum().item() > 0
                   for n, p in copied.named_parameters() if n.startswith(prefix)), prefix
    original.eval(); copied.eval()
    def sample(model):
        gen = torch.Generator(device=device.type).manual_seed(51)
        return model.sample(model_batch(model, frame.smiles.tolist(), device), 8, 4, gen)
    assert torch.equal(sample(original), sample(copied))
    for name, overrides in [('bad_scale', dict(normalization_reference=dict(mean=0., scale=1.))),
                            ('bad_architecture', dict(hidden=20))]:
        try:
            train(out / 'target', out / name, dict(transfer, **overrides))
        except ValueError as exc:
            assert ('normalization mismatch' if name == 'bad_scale' else 'identical architecture') in str(exc)
        else:
            raise AssertionError('Invalid transfer was accepted: ' + name)
    report = dict(status='passed', device=a.device, strict_all_state_tensors_equal=True,
                  sampled_predictions_equal=True, encoder_denoiser_mean_head_gradients=True,
                  normalization_mismatch_rejected=True, architecture_mismatch_rejected=True,
                  test_evaluated=False)
    dump_json(report, out / 'verification_report.json')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
