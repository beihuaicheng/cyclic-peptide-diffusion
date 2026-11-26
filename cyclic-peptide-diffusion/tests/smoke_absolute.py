"""Synthetic absolute-model training, complete-state transfer and sampler reload."""
from pathlib import Path
import json,sys,tempfile
import numpy as np
import pandas as pd
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'absolute/id'))
from mcdb.engine import train,load_checkpoint,predict

with tempfile.TemporaryDirectory(prefix='absolute_synthetic_') as td:
    d=Path(td);prepared=d/'data';prepared.mkdir()
    (prepared/'manifest.json').write_text(json.dumps(dict(scenario='id',data_kind='synthetic_not_PAMPA')))
    for split,n in [('train',12),('val',4)]:
        pd.DataFrame([dict(row_id=f'{split}_{i}',smiles='C'*(i+1)+'O',target=.1*i)
                      for i in range(n)]).to_csv(prepared/(split+'.csv'),index=False)
    cfg=json.loads((ROOT/'absolute/id/historical_config.json').read_text())
    cfg.update(hidden=16,depth=1,denoiser_hidden=24,time_dim=8,diffusion_steps=12,
        sampling_steps=4,epochs=1,batch_size=4,eval_batch_size=4,validation_draws=8,
        validate_every=1,device='cpu',encoder_kind='original')
    train(prepared,d/'run',cfg)
    ckpt=d/'run/best.pt';m,saved=load_checkpoint(ckpt,torch.device('cpu'))
    transfer=dict(cfg,lr=0.,full_model_checkpoint=str(ckpt))
    train(prepared,d/'transfer',transfer)
    m2,s2=load_checkpoint(d/'transfer/best.pt',torch.device('cpu'))
    assert all(torch.equal(saved['model'][k],s2['model'][k]) for k in saved['model'])
    frame=pd.read_csv(prepared/'val.csv')
    _,samples,metrics=predict(m2,frame,s2['target_mean'],s2['target_scale'],torch.device('cpu'),
                              n_draws=8,sampling_steps=4,batch_size=4,seed=1729)
    assert samples.shape==(4,8) and np.isfinite(samples).all()
    assert np.isfinite(metrics['mae'])
    report=dict(status='passed',data_kind='synthetic_not_PAMPA',
                one_epoch_training=True,complete_state_transfer=True,checkpoint_reload=True,
                finite_predictive_samples=True)
    out=ROOT/'checks';out.mkdir(exist_ok=True)
    (out/'absolute_smoke.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))
