"""Bounded, decoder-free recovery of historical individual MiniLM calibration."""
import hashlib,json,os,tempfile
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0,str(ROOT))
from lite.encoder.onnx_encoder import MiniLMEncoder
from lite.encoder.manifest import MODEL_REPO,MODEL_REVISION,MODEL_ARTIFACT,MODEL_SHA256,OUTPUT_DIM
from experiments.lite008z_gradient_gate import PROJ,sha

A='The boat named Arven is painted bright blue.'
B='The boat named Arven is painted bright green.'
EXPECTED={'A':'1d977706c4db069697070d1137f45d06e0071700c544ec99230f5b6b527f0dc3','B':'7341fbdd4a76a351e5e5186ceed605a62305641f850e129c46f721a2cacb4a27'}
BATCHED=Path.home()/'.cache/memorilla-lite/standalone-mission/contrastive-v1/g4-corrected/calibration.json'
MODEL=Path.home()/'.cache/memorilla-lite/minilm-1110a243/onnx/model_qint8_arm64.onnx'

def h(x): return hashlib.sha256(np.asarray(x).tobytes()).hexdigest()
def stats(a,b):
 d=a-b
 return {'max_abs':float(np.abs(d).max()),'relative_l2':float(np.linalg.norm(d)/max(np.linalg.norm(a),1e-30)),'cosine':float(np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b))),'different_elements':int(np.count_nonzero(d))}
def atomic_json(path,obj):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
 fd,tmp=tempfile.mkstemp(prefix=path.name+'.incomplete.',dir=path.parent);os.close(fd)
 Path(tmp).write_text(json.dumps(obj,indent=2)+'\n');os.replace(tmp,path)
def main():
 assert MODEL_SHA256=='4278337fd0ff3c68bfb6291042cad8ab363e1d9fbc43dcb499fe91c871902474'
 assert sha(MODEL)==MODEL_SHA256 and sha(PROJ)=='1d9d006799b8f80cfc52a15b489b7caa4d68525b2677fe5aadcd37af6ed6ed85'
 enc=MiniLMEncoder(max_length=128,threads=1,providers=['CPUExecutionProvider'])
 ident=enc.identity(); xa=enc.encode(A).astype('float32'); xb=enc.encode(B).astype('float32'); repeat=np.stack([enc.encode(A),enc.encode(B)]); indiv=np.stack([xa,xb]); enc.close()
 bat=json.loads(BATCHED.read_text()); batched=np.asarray(bat['vectors'],dtype='float32')
 p=torch.load(PROJ,map_location='cpu',weights_only=True); W=p['W'].float(); eos=p['eos'].float();
 za=eos+W@torch.from_numpy(xa); zb=eos+W@torch.from_numpy(xb)
 lat={'A':za.numpy(),'B':zb.numpy()}
 outdir=Path(os.environ.get('MEMORILLA_WORK_OUTPUT',str(Path.home()/'.cache/memorilla-lite/standalone-mission/pending/g4-calibration-individual')));outdir.mkdir(parents=True,exist_ok=True)
 recovered={'schema':'LITE-008-G4-INDIVIDUAL-CALIBRATION-v1','texts':[A,B],'encoder_identity':ident,'model_path':str(MODEL),'model_sha256':sha(MODEL),'projection_path':str(PROJ),'projection_sha256':sha(PROJ),'W_sha256':h(W.numpy()),'EOS_sha256':h(eos.numpy()),'features':{'individual':[xa.tolist(),xb.tolist()],'individual_hashes':[h(xa),h(xb)],'batched_hashes':bat.get('vector_sha256', [h(x) for x in batched]),'individual_vs_batched':[stats(x,y) for x,y in zip(indiv,batched)],'repeat_vs_individual':[stats(x,y) for x,y in zip(repeat,indiv)]},'latents':{k:{'sha256':h(v),'norm_fp64':float(np.linalg.norm(v.astype('float64')))} for k,v in lat.items()},'required_hashes':EXPECTED,'historical_recovered':all(h(lat[k])==EXPECTED[k] for k in EXPECTED),'optimizer_updates':0}
 atomic_json(outdir/'recovered-individual.json',recovered);print(json.dumps(recovered));assert recovered['historical_recovered']
if __name__=='__main__':main()
