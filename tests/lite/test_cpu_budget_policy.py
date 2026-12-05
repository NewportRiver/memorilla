"""Bounded model-free policy regression; injected limits are explicitly synthetic."""
import sys,tempfile,time,json,unittest,hashlib
from pathlib import Path
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from experiments.lite008x_r2_supervisor import run,Limits,atomic_json
from experiments.lite_standalone_supervise import diagnostic_sample
from experiments.lite_cpu_budget import CPUWindow
from experiments.lite_accept_learning import promote
from experiments.lite_checkpoint_integrity import verified_bytes
class Policy(unittest.TestCase):
 def child(self,code='import time;time.sleep(.15)',sampler=diagnostic_sample,**kw):
  with tempfile.TemporaryDirectory() as d:
   r=run([sys.executable,'-c',code],Path(d)/'run',limits=kw.pop('limits',Limits(max_threads=2)),sampler=sampler,pin_cpu=kw.pop('pin_cpu',False),cpu_budget=True,**kw)
   self.assertTrue(r['child_reaped']);self.assertEqual(r['live_group_survivors'],[]);return r
 def test_affinity_widening_allowed(self):
  import os
  mask=sorted(os.sched_getaffinity(0))
  r=self.child('import os,time;time.sleep(.05);os.sched_setaffinity(0,'+repr(mask)+');time.sleep(.1)',pin_cpu=True)
  self.assertEqual(r['state'],'COMPLETED');self.assertTrue(any(len(t['affinity'])==len(mask) for s in r['samples'] for t in s['task_telemetry'].values()))
 def test_cpu_window(self):
  w=CPUWindow()
  for i in range(10):self.assertIsNone(w.observe(i,i*1.06))
  self.assertGreater(w.observe(10,10.6),1.05)
  w=CPUWindow();w.observe(0,0);self.assertLessEqual(w.observe(10,10),1.05)
 def test_sustained_cpu_rejected(self):
  with patch.object(CPUWindow,'observe',return_value=1.06):r=self.child()
  self.assertEqual(r['reason'],'sustained_cpu')
 def test_third_thread(self):
  r=self.child('import threading,time;[threading.Thread(target=lambda:time.sleep(2)).start() for _ in range(2)];time.sleep(2)')
  self.assertEqual(r['reason'],'threads')
 def test_extra_process(self):
  r=self.child('import subprocess,sys,time;subprocess.Popen([sys.executable,"-c","import time;time.sleep(2)"]);time.sleep(2)')
  self.assertEqual(r['reason'],'process_count')
 def test_rss(self):
  def s(pid):r=diagnostic_sample(pid);r['rss_bytes']=1073741825;return r
  self.assertEqual(self.child(sampler=s)['reason'],'rss')
 def test_memory(self):
  def s(pid):r=diagnostic_sample(pid);r['available_bytes']=1;return r
  self.assertEqual(self.child(sampler=s)['reason'],'memory_reserve')
 def test_deadline(self):
  self.assertEqual(self.child(limits=Limits(max_threads=2,soft_seconds=.02,hard_seconds=.05))['reason'],'hard_timeout')
 def test_invalid_cannot_publish(self):
  with tempfile.TemporaryDirectory() as d:
   with self.assertRaises(RuntimeError):promote({'state':'FAILED'},d,d,'B',3,'test')
   self.assertEqual(list(Path(d).iterdir()),[])
   pending=Path(d)/'pending';pending.mkdir();out=Path(d)/'out';out.mkdir()
   ck=pending/'stage-a-B.pt';ck.write_bytes(b'fixture checkpoint')
   digest=hashlib.sha256(ck.read_bytes()).hexdigest()
   atomic_json(pending/'stage-a-B-trajectory.json',{'rows':[{'token':'test'}],'checkpoint_sha256':digest})
   valid={'state':'COMPLETED','returncode':0,'child_reaped':True,'live_group_survivors':[]}
   meta=promote(valid,pending,out,'B',0,'test')
   self.assertEqual(verified_bytes(Path(meta['checkpoint_path']),digest),b'fixture checkpoint')
   accepted=(out/'stage-a-B-trajectory.json').read_bytes()
   ck.write_bytes(b'corrupted')
   with self.assertRaises(ValueError):promote(valid,pending,out,'B',0,'test')
   self.assertEqual((out/'stage-a-B-trajectory.json').read_bytes(),accepted)
 def test_interrupted_accounting(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/'ledger';atomic_json(p,{'reserved_seconds':300,'attempts':1})
   def interrupt():raise RuntimeError('interrupted')
   with self.assertRaises(RuntimeError):atomic_json(p,{'reserved_seconds':0,'attempts':0},before_replace=interrupt)
   self.assertEqual(json.loads(p.read_text()),{'reserved_seconds':300,'attempts':1})
 def test_checkpoint_integrity(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/'checkpoint';p.write_bytes(b'prior');h=hashlib.sha256(b'prior').hexdigest();self.assertEqual(verified_bytes(p,h),b'prior');p.write_bytes(b'bad')
   with self.assertRaises(ValueError):verified_bytes(p,h)
if __name__=='__main__':unittest.main()
