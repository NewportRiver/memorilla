"""Encode exact G4 calibration evidence in its own supervised work unit."""
import json,sys,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from lite.encoder.onnx_encoder import MiniLMEncoder
out=Path.home()/'.cache/memorilla-lite/standalone-mission/contrastive-v1/g4-corrected/calibration.json';out.parent.mkdir(parents=True,exist_ok=True)
e=MiniLMEncoder(threads=1);x=e.encode_batch(['The boat named Arven is painted bright blue.','The boat named Arven is painted bright green.']);ident=e.identity();e.close()
d={'texts':['The boat named Arven is painted bright blue.','The boat named Arven is painted bright green.'],'vectors':[v.tolist() for v in x],'vector_sha256':[hashlib.sha256(v.tobytes()).hexdigest() for v in x],'identity':ident,'shape':list(x.shape)}
out.write_text(json.dumps(d,indent=2)+'\n');print(json.dumps({'path':str(out),'shape':d['shape'],'hashes':d['vector_sha256']}))
