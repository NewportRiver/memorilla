import json,hashlib,sys,os,tempfile
from pathlib import Path
import numpy as np,torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from lite.encoder.onnx_encoder import MiniLMEncoder
SRC=Path.home()/'.cache/memorilla-lite/standalone-mission/contrastive-v1/g4-corrected'
MAN=Path.home()/'.cache/memorilla-lite/LITE-008W-R2/features.json'
def main():
 d=json.loads(MAN.read_text()); rows=[r for r in d['features'] if r['partition']=='teacher_training']; enc=MiniLMEncoder(max_length=128,threads=1,providers=['CPUExecutionProvider']); vals=[]
 for r in rows: vals.append(enc.encode(r['evidence']).astype('float32'))
 ident=enc.identity();enc.close();X=torch.tensor(np.stack(vals),dtype=torch.float64);u,s,_=torch.linalg.svd(X,full_matrices=False);tol=max(X.shape)*torch.finfo(torch.float64).eps*float(s[0]);rank=int((s>tol).sum());q=torch.linalg.qr(X.T,mode='reduced').Q[:,:min(rank,8)];q32=q.float();out={'schema':'LITE-008-G4-CANONICAL-TRAINING-BASIS-v2','source_manifest':str(MAN),'source_manifest_sha256':d['manifest_sha256'],'records':[r['id'] for r in rows],'evidence_hashes':[hashlib.sha256(r['evidence'].encode()).hexdigest() for r in rows],'feature_hashes':[hashlib.sha256(v.tobytes()).hexdigest() for v in vals],'encoder_identity':ident,'feature_mode':'individual','shape':list(q32.shape),'singular_values':s.tolist(),'rank_tolerance':tol,'numerical_rank':rank,'selected_rank':min(rank,8),'orthogonality_error_fp64':float((q.T@q-torch.eye(q.shape[1],dtype=torch.float64)).abs().max()),'basis_sha256':hashlib.sha256(q32.numpy().tobytes()).hexdigest(),'basis':q32.tolist()};dst=SRC/'training-basis-individual.json';fd,tmp=tempfile.mkstemp(prefix=dst.name+'.incomplete.',dir=dst.parent);os.close(fd);Path(tmp).write_text(json.dumps(out,indent=2)+'\n');os.replace(tmp,dst);print(json.dumps({k:out[k] for k in ['records','shape','numerical_rank','selected_rank','orthogonality_error_fp64','basis_sha256','feature_mode']}))
if __name__=='__main__':main()
