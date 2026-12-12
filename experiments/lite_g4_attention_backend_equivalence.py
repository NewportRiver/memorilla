import json,sys
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from experiments.lite_contrastive_worker import load_model
from experiments.lite_g4_contrastive_projected import full_objective
from experiments.lite008z_gradient_gate import PROJ
OUT=Path.home()/'.cache/memorilla-lite/standalone-mission/contrastive-v1/g4-corrected'
def main():
 torch.set_num_threads(1);m,pre,native,(a,b)=load_model();cal=json.loads((OUT/'recovered-individual.json').read_text());p=torch.load(PROJ,map_location='cpu',weights_only=True); rows={}
 for name,x in [('projected_A',cal['features']['individual'][0]),('projected_B',cal['features']['individual'][1])]:
  c='A' if name.endswith('A') else 'B';z=p['eos'].float()+p['W'].float()@torch.tensor(x)
  m.config._attn_implementation='eager';m.model.config._attn_implementation='eager'; ea=[float(full_objective(m,pre,z,a,b,c)),float(full_objective(m,pre,z,b,a,c))]
  m.config._attn_implementation='sdpa';m.model.config._attn_implementation='sdpa'; sa=[float(full_objective(m,pre,z,a,b,c)),float(full_objective(m,pre,z,b,a,c))]
  diffs=[abs(x-y) for x,y in zip(ea,sa)];rows[name]={'eager_scores':ea,'original_sdpa_scores':sa,'absolute_errors':diffs,'passed':max(diffs)<=2e-5}
 out={'schema':'LITE-008-G4-ATTENTION-BACKEND-EQUIVALENCE-v1','rows':rows,'passed':all(r['passed'] for r in rows.values()),'optimizer_updates':0};(OUT/'attention-backend-equivalence.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out));assert out['passed']
if __name__=='__main__':main()
