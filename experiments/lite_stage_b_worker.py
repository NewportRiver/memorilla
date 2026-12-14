"""Stage B shared-memory primitives; parent-owned authorization is separate."""
from __future__ import annotations
import hashlib, json, os
from pathlib import Path
import torch

D_SHAPE=(576,8); TRAINABLE_PARAMETERS=576*8

def sha256_path(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for block in iter(lambda:f.read(1<<20),b''): h.update(block)
 return h.hexdigest()

def zero_D(dtype=torch.float32):
 return torch.zeros(D_SHAPE,dtype=dtype)

def latent_slot(eos_base,W,Q,x,D):
 for value,name,shape in ((eos_base,'eos_base',(576,)),(W,'W',(576,384)),(Q,'Q',(384,8)),(x,'x',(384,)),(D,'D',D_SHAPE)):
  if tuple(value.shape)!=shape: raise ValueError(f'{name} shape {tuple(value.shape)} != {shape}')
 z=eos_base+W@x+D@(Q.T@x)
 if not torch.isfinite(z).all(): raise ValueError('nonfinite latent slot')
 return z

def parameter_gradient(gradient_z,Q,x):
 if tuple(gradient_z.shape)!=(576,): raise ValueError('gradient_z shape')
 u=Q.T@x
 grad=torch.outer(gradient_z,u)
 if not torch.isfinite(grad).all(): raise ValueError('nonfinite parameter gradient')
 return grad

def checkpoint_payload(D,optimizer,step,manifest_sha,basis_sha,encoder,decoder,projection,predecessor,receipt,schedule_position):
 if tuple(D.shape)!=D_SHAPE or not torch.isfinite(D).all(): raise ValueError('invalid D')
 return {'schema':'LITE-008-STAGE-B-SHARED-CHECKPOINT-v1','D':D.detach().cpu().float(),'optimizer':optimizer,'optimizer_step':int(step),'schedule_position':schedule_position,'predecessor_checkpoint_sha256':predecessor,'dataset_manifest_sha256':manifest_sha,'basis_sha256':basis_sha,'encoder_identity':encoder,'decoder_identity':decoder,'projection_identity':projection,'scientific_receipt_identity':receipt}

def atomic_torch(path,payload):
 path=Path(path); path.parent.mkdir(parents=True,exist_ok=True); tmp=path.with_suffix(path.suffix+'.incomplete'); torch.save(payload,tmp); os.replace(tmp,path)

def verify_checkpoint(path,expected_manifest,expected_basis,expected_step=None):
 try: state=torch.load(path,map_location='cpu',weights_only=True)
 except Exception as exc: raise ValueError('corrupted checkpoint') from exc
 required={'schema','D','optimizer','optimizer_step','dataset_manifest_sha256','basis_sha256','predecessor_checkpoint_sha256'}
 if not required.issubset(state): raise ValueError('checkpoint schema incomplete')
 if state['schema']!='LITE-008-STAGE-B-SHARED-CHECKPOINT-v1': raise ValueError('checkpoint schema mismatch')
 if state['dataset_manifest_sha256']!=expected_manifest or state['basis_sha256']!=expected_basis: raise ValueError('checkpoint provenance mismatch')
 if tuple(state['D'].shape)!=D_SHAPE or not torch.isfinite(state['D']).all(): raise ValueError('checkpoint D invalid')
 if expected_step is not None and int(state['optimizer_step'])!=expected_step: raise ValueError('checkpoint step mismatch')
 return state

def authorize_training_record(record,partition):
 if partition!='training': raise PermissionError('only training partition may update D')
 if record.get('partition')!='training': raise PermissionError('record partition mismatch')
 return True
