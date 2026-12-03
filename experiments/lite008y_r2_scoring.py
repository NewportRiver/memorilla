import re
from dataclasses import dataclass

@dataclass(frozen=True)
class Fact:
    entity: str
    relation: str
    value: str

_ABSTAIN = re.compile(r"\b(?:i\s+do\s+not\s+know|unknown|cannot|can't|unsure)\b", re.I)
_NEG = re.compile(r"\b(?:not|doesn't|does\s+not|isn't|is\s+not|never)\b", re.I)

def _norm(s):
    return re.sub(r"[^a-z0-9 ]+", " ", s.lower()).split()

def score_answer(text: str, fact: Fact):
    raw=text.strip()
    words=_norm(raw)
    value=fact.value.lower()
    strict_format_correct=(words==[value])
    abstention=bool(_ABSTAIN.search(raw))
    contradictory_answer=bool(_NEG.search(raw))
    complete_sentence=bool(words and words[-1] in {value, value.rstrip('.')})
    entity=fact.entity.lower(); relation=fact.relation.lower()
    relationship=bool(re.search(rf"\b{re.escape(entity)}\b.*\b{re.escape(relation)}\b.*\b{re.escape(value)}\b", raw.lower()))
    wrong_entity=(len(words)>=2 and bool(re.search(r"\b[A-Za-z][A-Za-z0-9_-]*\b", raw)) and entity not in raw.lower() and relationship is False)
    incomplete_answer=(not strict_format_correct and not complete_sentence and not abstention and len(words)<3)
    factual_value_correct=bool(strict_format_correct or (relationship and complete_sentence and not contradictory_answer and not abstention))
    factual_relationship_correct=bool(relationship and not contradictory_answer and not abstention and complete_sentence)
    semantic_answer_correct=bool((factual_value_correct or factual_relationship_correct) and not wrong_entity and not contradictory_answer and not abstention and not incomplete_answer)
    return {'strict_format_correct':strict_format_correct,'factual_value_correct':factual_value_correct,'factual_relationship_correct':factual_relationship_correct,'contradictory_answer':contradictory_answer,'incomplete_answer':incomplete_answer,'abstention':abstention,'semantic_answer_correct':semantic_answer_correct}

def score_continuation(model, tokenizer, input_ids, candidate_ids):
    """Full causal continuation log-probability, not first-token scoring."""
    import torch
    ids=torch.cat([input_ids, torch.tensor([candidate_ids],device=input_ids.device)],dim=1)
    with torch.no_grad(): logits=model(input_ids=ids[:,:-1],use_cache=False).logits[0,-len(candidate_ids):].float()
    lp=torch.log_softmax(logits,dim=-1)
    target=torch.tensor(candidate_ids,device=ids.device)
    token_lp=lp[torch.arange(len(candidate_ids),device=ids.device),target]
    return {'token_ids':candidate_ids,'token_count':len(candidate_ids),'log_probability':float(token_lp.sum()),'length_normalized_log_probability':float(token_lp.mean())}
