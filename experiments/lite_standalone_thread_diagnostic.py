"""Locate native thread creation without relaxing supervisor limits."""
import os,sys
from pathlib import Path
def snap(label):
    print(label,[(p.name,(p/'comm').read_text().strip()) for p in Path('/proc/self/task').iterdir()],flush=True)
snap('before import')
import torch
snap('after import')
torch.set_num_threads(1);snap('after intraop')
torch.set_num_interop_threads(1);snap('after interop')
torch.autograd.set_multithreading_enabled(False);snap('after multithreading disabled')
x=torch.ones(576,requires_grad=True);snap('after tensor')
y=x.square().sum();snap('after forward')
g=torch.autograd.grad(y,x);snap('after backward')
print('gradient finite',bool(torch.isfinite(g[0]).all()),flush=True)
sys.stdout.flush();sys.stderr.flush();os._exit(0)
