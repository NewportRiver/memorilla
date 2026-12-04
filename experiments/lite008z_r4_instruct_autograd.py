"""Independent Instruct functional-gradient and output-head qualification.
Frozen prospective tolerances: FP32 loss/scores 2e-5, logits 2e-4;
gradient relative L2 <=1e-3, cosine >=.9999, norm ratio error <=1e-3.
No optimizer. Each candidate has its own teacher-forced sequence.
"""
import copy,json,sys
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from experiments.lite008x_r2_supervisor import atomic_json
OUT=Path.home()/'.cache/memorilla-lite/standalone-mission'
TOL={'loss':2e-5,'logits':2e-4,'relative_l2':.001,'cosine':.9999,'norm_ratio_error':.001}

def assemble(memory,prefix,candidate):
    assert memory.numel()==576 and prefix.ndim==candidate.ndim==3
    assert prefix.shape[0]==candidate.shape[0]==1
    assert prefix.shape[2]==candidate.shape[2]==576
    h=torch.cat([memory.reshape(1,1,576),prefix,candidate],dim=1)
    assert h.shape[1]<=64 and h.dtype==torch.float32 and h.device.type=='cpu'
    return h

def restricted_grad(*args,**kwargs):
    with torch.autograd.set_multithreading_enabled(False):
        assert not torch.autograd.is_multithreading_enabled()
        return torch.autograd.grad(*args,**kwargs)

def synthetic_concat_regression():
    prior=torch.autograd.is_multithreading_enabled()
    x=torch.tensor([2.0],requires_grad=True)
    with torch.autograd.set_multithreading_enabled(False):
        assert not torch.autograd.is_multithreading_enabled()
        x.square().sum().backward()
    assert torch.equal(x.grad,torch.tensor([4.0]))
    assert torch.autograd.is_multithreading_enabled()==prior
    for shape in [(576,),(1,1,576)]:
        z=torch.ones(shape,requires_grad=True)
        h=assemble(z,torch.zeros(1,3,576),torch.zeros(1,2,576))
        g=restricted_grad(h.square().sum(),z)[0]
        assert h.shape==(1,6,576) and torch.equal(g,2*z) and z.is_leaf
    try: assemble(torch.zeros(576),torch.zeros(3,576),torch.zeros(1,2,576))
    except AssertionError: pass
    else: raise AssertionError('malformed prefix accepted')

def head(m,x,target,full=False):
    norm,ow=fp_components(m)
    positions=list(range(x.shape[1]-len(target)-1,x.shape[1]-1))
    logits=torch.nn.functional.linear(norm(x) if full else norm(x)[:,positions],ow)
    if full: logits=logits[:,positions]
    score=torch.log_softmax(logits,-1)[0,torch.arange(len(target)),target].sum()
    return score,logits

def conventional_score(m,z,pre,target,depth,full=False):
    x=assemble(z,pre,m.get_input_embeddings()(target[None]).detach().float())
    pi,p,mask,pe=masks(m,x)
    for i in range(depth):
        layer=copy.deepcopy(m.model.layers[i]).float()
        x=layer_call(layer,x,mask,pi,p,pe)
    return head(m,x,target,full)

def sequential_score(m,z,pre,target,depth):
    x=assemble(z.detach(),pre,m.get_input_embeddings()(target[None]).detach().float())
    pi,p,mask,pe=masks(m,x); states=[x]
    for i in range(depth):
        layer=copy.deepcopy(m.model.layers[i]).float()
        with torch.no_grad(): x=layer_call(layer,x,mask,pi,p,pe).detach()
        states.append(x); del layer
    h=x.detach().requires_grad_(True); s,l=head(m,h,target)
    g=restricted_grad(s,h)[0].detach(); score=float(s.detach()); logits=l.detach()
    del s,l,h
    for i in reversed(range(depth)):
        layer=copy.deepcopy(m.model.layers[i]).float()
        h=states[i].detach().requires_grad_(True)
        y=layer_call(layer,h,mask,pi,p,pe)
        g=restricted_grad(y,h,g)[0].detach()
        del layer,h,y
    return score,logits,g[0,0]

def objective(a,b,c):
    right,wrong=(a,b) if c=='A' else (b,a)
    return -right+.5*torch.nn.functional.softplus(wrong-right)

def compare(g,h):
    g=g.double().flatten();h=h.double().flatten()
    r={'max_abs':float((g-h).abs().max()),'relative_l2':float((g-h).norm()/g.norm()),'cosine':float(torch.nn.functional.cosine_similarity(g,h,dim=0)),'norm_ratio':float(h.norm()/g.norm())}
    r['passed']=r['relative_l2']<=TOL['relative_l2'] and r['cosine']>=TOL['cosine'] and abs(r['norm_ratio']-1)<=TOL['norm_ratio_error']
    return r

def main():
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    synthetic_concat_regression()
    if '--synthetic' in sys.argv: print('synthetic shape/connectivity regression PASS');return
    global masks,layer_call,fp_components
    from experiments.lite008n.layerwise_reference import masks,layer_call,fp_components
    from experiments.lite008z_gradient_gate import MODEL,PROJ,EXPECTED_MODEL,EXPECTED_PROJ,sha
    from transformers import AutoTokenizer,AutoModelForCausalLM
    assert json.loads((MODEL/'download-complete.json').read_text())['revision']==EXPECTED_MODEL
    assert sha(PROJ)==EXPECTED_PROJ
    t=AutoTokenizer.from_pretrained(str(MODEL),local_files_only=True)
    m=AutoModelForCausalLM.from_pretrained(str(MODEL),local_files_only=True,torch_dtype=torch.bfloat16,low_cpu_mem_usage=True)
    m.requires_grad_(False);m.eval();m.config.use_cache=False
    ids=t.apply_chat_template([{'role':'user','content':'What color is the boat named Arven?'}],add_generation_prompt=True,return_tensors='pt')
    targets=[torch.tensor(t(text,add_special_tokens=False)['input_ids']) for text in [' bright blue',' bright green']]
    assert [v.tolist() for v in targets]==[[5681,4461],[5681,2654]]
    prompt=t.decode(ids[0],skip_special_tokens=False)
    for text,target in zip([' bright blue',' bright green'],targets):
        assert t(prompt+text,add_special_tokens=False)['input_ids']==ids[0].tolist()+target.tolist()
    pre=m.get_input_embeddings()(ids).detach().float()
    z=m.get_input_embeddings()(torch.tensor([t.eos_token_id])).detach().float().reshape(576)
    out={'tolerances':TOL,'depth':2,'candidate_ids':[v.tolist() for v in targets],'contextual_tokenization':True,'rows':{},'optimizer_updates':0}
    seq=[sequential_score(m,z,pre,v,2) for v in targets]
    for c in ['A','B']:
        records=[]; gradients=[]
        for full in [False,True]:
            leaf=z.clone().requires_grad_(True)
            a,la=conventional_score(m,leaf,pre,targets[0],2,full)
            b,lb=conventional_score(m,leaf,pre,targets[1],2,full)
            loss=objective(a,b,c);g=restricted_grad(loss,leaf)[0].detach()
            records.append((float(loss.detach()),[float(a.detach()),float(b.detach())],[la.detach(),lb.detach()]));gradients.append(g)
            del leaf,a,b,loss,la,lb
        sa,sb=seq[0][0],seq[1][0]
        sig=torch.sigmoid(torch.tensor(sb-sa if c=='A' else sa-sb))
        ga,gb=seq[0][2],seq[1][2]
        gs=-ga-.5*sig*(ga-gb) if c=='A' else -gb-.5*sig*(gb-ga)
        sl=float(objective(torch.tensor(sa),torch.tensor(sb),c))
        parity=compare(gradients[0],gs);headparity=compare(gradients[1],gradients[0])
        le=abs(records[0][0]-sl);he=abs(records[0][0]-records[1][0])
        logerr=max(float((records[0][2][i]-seq[i][1]).abs().max()) for i in range(2))
        headerr=max(float((records[0][2][i]-records[1][2][i]).abs().max()) for i in range(2))
        scoreerr=max(abs(records[0][1][i]-seq[i][0]) for i in range(2))
        hscoreerr=max(abs(records[0][1][i]-records[1][1][i]) for i in range(2))
        passed=parity['passed'] and headparity['passed'] and max(le,he,scoreerr,hscoreerr)<=TOL['loss'] and max(logerr,headerr)<=TOL['logits']
        out['rows'][c]={'passed':passed,'loss':records[0][0],'scores':records[0][1],'loss_error':le,'head_loss_error':he,'score_error':scoreerr,'head_score_error':hscoreerr,'logit_error':logerr,'head_logit_error':headerr,'gradient_parity':parity,'head_gradient_parity':headparity,'memory_gradient':gradients[0].tolist(),'memory_shape':[1,1,576],'prefix_shape':list(pre.shape),'candidate_shape':[1,2,576],'dtype':'float32','device':'cpu','leaf_connected':True}
    out['passed']=all(v['passed'] for v in out['rows'].values())
    atomic_json(OUT/'instruct-parity.json',out)
    assert sha(PROJ)==EXPECTED_PROJ
    print(json.dumps({k:v for k,v in out.items() if k!='rows'}));assert out['passed']
if __name__=='__main__':main()
