import hashlib,json,sys
from pathlib import Path
import torch

def sha_tensor(x): return hashlib.sha256(x.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
def prompt_contract(tokenizer, entity):
    text=f"What value does {entity} have? Answer with one word."
    ids=tokenizer.apply_chat_template([{'role':'user','content':text}],add_generation_prompt=True,return_tensors='pt')
    return text,ids

def reserved(ids, embedding, memory, dtype=None):
    dtype=dtype or embedding.dtype
    # Dedicated prefix slot: all original chat tokens shift right one position.
    out=torch.cat([memory.reshape(1,1,-1).to(dtype), embedding(ids).to(dtype)],dim=1)
    mask=torch.ones(out.shape[:2],dtype=torch.long)
    pos=torch.arange(out.shape[1],dtype=torch.long).unsqueeze(0)
    return out,mask,pos

def score_embedded(model, tokenizer, embedding, ids, memory, candidate_ids, dtype):
    # Retain prefix memory while appending the complete candidate continuation.
    prefix,mask,pos=reserved(ids,embedding,memory,dtype)
    c=torch.tensor(candidate_ids,dtype=torch.long).unsqueeze(0)
    cemb=embedding(c).to(dtype)
    inputs=torch.cat([prefix,cemb],dim=1)
    fullmask=torch.ones(inputs.shape[:2],dtype=torch.long)
    fullpos=torch.arange(inputs.shape[1],dtype=torch.long).unsqueeze(0)
    with torch.no_grad(): logits=model(inputs_embeds=inputs,attention_mask=fullmask,position_ids=fullpos,use_cache=False).logits[0]
    start=prefix.shape[1]-1
    pred=logits[start:start+len(candidate_ids)].float()
    lp=torch.log_softmax(pred,dim=-1)[:,torch.tensor(candidate_ids)]
    token_lp=torch.diagonal(lp,0)
    return {'token_ids':candidate_ids,'token_count':len(candidate_ids),'token_log_probabilities':[float(x) for x in token_lp], 'log_probability':float(token_lp.sum()),'length_normalized_log_probability':float(token_lp.mean()),'prefix_length':int(prefix.shape[1]),'candidate_positions':list(range(start,start+len(candidate_ids)))}

def score_embedded_candidates(model, embedding, ids, memory, candidates, dtype):
    prefix,_,_=reserved(ids,embedding,memory,dtype); maxlen=max(len(x) for x in candidates.values()); names=list(candidates); batch=[]; masks=[]; poss=[]
    for name in names:
        c=torch.tensor(candidates[name],dtype=torch.long).unsqueeze(0); x=torch.cat([prefix,embedding(c).to(dtype)],dim=1); pad=maxlen-len(candidates[name]);
        if pad: x=torch.cat([x,torch.zeros((1,pad,x.shape[-1]),dtype=dtype)],dim=1)
        batch.append(x); masks.append([1]*(prefix.shape[1]+len(candidates[name]))+[0]*pad); poss.append(list(range(x.shape[1])))
    inputs=torch.cat(batch,dim=0); mask=torch.tensor(masks,dtype=torch.long); pos=torch.tensor(poss,dtype=torch.long)
    with torch.no_grad(): logits=model(inputs_embeds=inputs,attention_mask=mask,position_ids=pos,use_cache=False).logits.float()
    results={}
    for i,name in enumerate(names):
        n=len(candidates[name]); start=prefix.shape[1]-1; pred=logits[i,start:start+n]; ids0=torch.tensor(candidates[name]); lp=torch.log_softmax(pred,dim=-1)[:,ids0]; token_lp=torch.diagonal(lp,0)
        results[name]={'token_ids':candidates[name],'token_count':n,'token_log_probabilities':[float(x) for x in token_lp],'log_probability':float(token_lp.sum()),'length_normalized_log_probability':float(token_lp.mean()),'prefix_length':int(prefix.shape[1]),'candidate_positions':list(range(start,start+n))}
    return results

def score_plain(model, embedding, ids, candidate_ids, dtype):
    base=embedding(ids).to(dtype)
    c=torch.tensor(candidate_ids,dtype=torch.long).unsqueeze(0)
    inputs=torch.cat([base,embedding(c).to(dtype)],dim=1)
    mask=torch.ones(inputs.shape[:2],dtype=torch.long); pos=torch.arange(inputs.shape[1],dtype=torch.long).unsqueeze(0)
    with torch.no_grad(): logits=model(inputs_embeds=inputs,attention_mask=mask,position_ids=pos,use_cache=False).logits[0]
    start=base.shape[1]-1; pred=logits[start:start+len(candidate_ids)].float(); lp=torch.log_softmax(pred,dim=-1)[:,torch.tensor(candidate_ids)]; token_lp=torch.diagonal(lp,0)
    return {'token_ids':candidate_ids,'token_count':len(candidate_ids),'token_log_probabilities':[float(x) for x in token_lp],'log_probability':float(token_lp.sum()),'length_normalized_log_probability':float(token_lp.mean()),'prefix_length':int(base.shape[1]),'candidate_positions':list(range(start,start+len(candidate_ids)))}

def first_logits(model,inputs,mask,pos):
    with torch.no_grad(): return model(inputs_embeds=inputs,attention_mask=mask,position_ids=pos,use_cache=False).logits[0,-1].float()

def parity(model,tokenizer,embedding,ids,native,dtype,repeats=2,tol_abs=0.01,tol_rel=0.001):
    native_slot,mask,pos=reserved(ids,embedding,native,dtype)
    native_ids=torch.cat([torch.tensor([[tokenizer.eos_token_id]]),ids],dim=1)
    native_emb=embedding(native_ids).to(dtype)
    rows=[]
    for i in range(repeats):
        a=first_logits(model,native_emb,mask,pos)
        b=first_logits(model,native_slot,mask,pos)
        diff=(a-b).abs(); rel=diff/(a.abs()+1e-6)
        rows.append({'repeat':i,'max_abs_diff':float(diff.max()),'max_relative_diff':float(rel.max()),'logit_sha_a':sha_tensor(a),'logit_sha_b':sha_tensor(b)})
    passed=all(x['max_abs_diff']<=tol_abs and x['max_relative_diff']<=tol_rel for x in rows)
    return {'passed':passed,'tolerances':{'max_abs':tol_abs,'max_relative':tol_rel},'rows':rows,'native_token_id':tokenizer.eos_token_id,'sequence_length':int(native_emb.shape[1]),'mask':mask.tolist(),'position_ids':pos.tolist()}

def complete_pair(rows,condition):
    ok=[]
    for row in rows:
        for d in row['directions']:
            s=d['conditions'][condition]; expected=d['direction']=='A'; ok.append((s['margin_a_minus_b']>0)==expected)
    return sum(ok),len(ok)
