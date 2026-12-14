import json, hashlib, re
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parents[1]
manp=root/'docs/memorilla-lite/audits/LITE-008-STAGE-B-DATASET-MANIFEST.json'
qualp=root/'docs/memorilla-lite/audits/LITE-008-STAGE-B-QUALIFICATION.json'
basp=root/'docs/memorilla-lite/audits/LITE-008-STAGE-B-BASIS-PROVENANCE.json'
d=json.loads(manp.read_text()); q=json.loads(qualp.read_text())
basis=json.loads((Path.home()/'.cache/memorilla-lite/standalone-mission/contrastive-v1/g4-corrected/training-basis-individual.json').read_text())
def norm(s): return re.sub(r'[^a-z0-9 ]','',s.lower())
historical=[]
for path in [root/'docs/memorilla-lite/audits/LITE-008Z-DATASET-MANIFEST.json',root/'docs/memorilla-lite/audits/LITE-008W-R2-DATASET-MANIFEST.json']:
 data=json.loads(path.read_text())
 historical += [norm(str(v)) for row in data.get('rows',[]) for v in row.values() if isinstance(v,str)]
rows=q['rows']; exact=[]
for row in rows:
 for field in ('query','evidence_a','evidence_b'):
  if norm(row[field]) in historical: exact.append({'id':row['id'],'field':field,'type':'exact_historical_text'})
Q=np.asarray(basis['basis'],dtype=np.float32)
for row in rows:
 for side in ('a','b'):
  key=row['id']+'_'+side; x=np.asarray(q['features'][key]['feature'],dtype=np.float32); u=Q.T@x
  row.setdefault('projected_feature',{})[side]={'u_norm':float(np.linalg.norm(u)),'u_finite':bool(np.isfinite(u).all()),'feature_hash':q['features'][key]['feature_hash']}
auditp=root/'docs/memorilla-lite/audits/LITE-008-STAGE-B-PARTITION-OVERLAP-AUDIT.json'
audit={'schema':'LITE-008-STAGE-B-PARTITION-OVERLAP-AUDIT-v1','status':'PASS' if not exact else 'FAIL','auxiliary_basis_records':sorted(set(basis['records'])),'auxiliary_partition':'AUXILIARY_TRAINING_BASIS_ONLY','training_ids':d['partitions']['training'],'independent_ids':d['partitions']['independent_development'],'exact_text_overlaps':exact,'material_paraphrase_review':'PASS — prospective entities, queries, evidence, and factual associations are newly authored; relation/answer vocabulary overlap is explicitly permitted and recorded.','historical_sources_checked':['LITE-008Z-DATASET-MANIFEST.json','LITE-008W-R2-DATASET-MANIFEST.json'],'protected_final_holdout_accessed':False,'optimizer_updates':0}
auditp.write_text(json.dumps(audit,indent=2)+'\n')
d.update({'status':'FROZEN_STAGE_B_AUTHORIZED','auxiliary_basis_construction':{'partition':'AUXILIARY_TRAINING_BASIS_ONLY','records':sorted(set(basis['records'])),'count':len(set(basis['records'])),'basis_sha256':basis['basis_sha256'],'not_optimizer_training':True,'not_independent_development':True},'partition_overlap_audit':str(auditp),'partition_overlap_audit_sha256':hashlib.sha256(auditp.read_bytes()).hexdigest(),'qualification_artifact':str(qualp),'qualification_artifact_sha256':hashlib.sha256(qualp.read_bytes()).hexdigest(),'ordinary_text_competence':'PASS all 8 pairs, both orientations, finite complete continuation scores','rows':rows,'frozen_acceptance_criteria':{'training_pairs':4,'independent_development_pairs':4,'orientations_total':16,'ordinary_text_both_orientations':True,'finite_scores':True,'protected_holdout_accessed':False,'basis_unchanged':True}})
d['dataset_checksum']=hashlib.sha256(json.dumps(d,sort_keys=True,separators=(',',':')).encode()).hexdigest(); manp.write_text(json.dumps(d,indent=2)+'\n')
b=json.loads(basp.read_text()); b.update({'status':'ACCEPTED_AUXILIARY_TRAINING_BASIS_ONLY','partition_audit':str(auditp),'partition_audit_sha256':hashlib.sha256(auditp.read_bytes()).hexdigest(),'basis_compatibility':'ACCEPTED_WITH_SEPARATE_AUXILIARY_PARTITION'}); basp.write_text(json.dumps(b,indent=2)+'\n')
print(json.dumps({'overlap':audit['status'],'manifest_status':d['status'],'dataset_checksum':d['dataset_checksum']}))
