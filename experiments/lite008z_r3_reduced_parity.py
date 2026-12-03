import sys,json,time,torch
from pathlib import Path
ROOT=Path('/data/data/com.termux/files/home/memorilla-lite-workspace');sys.path.insert(0,str(ROOT))
from experiments.lite008n.layerwise_reference import setup,masks,layer_call,fp_components,conventional,layerwise
def main():
 torch.set_num_threads(1); torch.set_num_interop_threads(1); tok,m,ids,target=setup(); hidden=m.get_input_embeddings()(ids).detach().float(); c=conventional(m,hidden,2,target); l=layerwise(m,hidden,2,target)
 out={'schema':'LITE-008Z-R3-independent-autograd-parity-v1','status':'completed','layers':2,'loss_abs_error':abs(c['loss']-l['loss']),'logit_max_abs_error':float((c['logits']-l['logits']).abs().max()),'gradient_max_abs_error':float((c['grad']-l['grad']).abs().max()),'gradient_cosine':float(torch.nn.functional.cosine_similarity(c['grad'].flatten(),l['grad'].flatten(),dim=0)),'gradient_norm_ratio':float(l['grad'].norm()/c['grad'].norm()),'optimizer_updates':0}
 (ROOT/'docs/memorilla-lite/audits/LITE-008Z-R3-INDEPENDENT-AUTOGRAD-PARITY.json').write_text(json.dumps(out,indent=2)+'\n'); print(json.dumps(out))
if __name__=='__main__':main()
