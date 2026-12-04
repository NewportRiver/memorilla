"""Owner-authorized model-free native thread qualification, no optimizer."""
import json,os,sys,time,threading
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from experiments.lite008x_r2_supervisor import atomic_json
OUT=Path.home()/'.cache/memorilla-lite/standalone-mission/thread-qualification-symbols.json'
start=time.monotonic(); snapshots=[]; hooks=[]
def snapshot(phase):
    rows={}
    for p in Path('/proc/self/task').iterdir():
        try:
            st=(p/'stat').read_text().rsplit(')',1)[1].split()
            r={'state':st[0],'user_ticks':int(st[11]),'system_ticks':int(st[12]),'start_ticks':int(st[19]),'affinity':sorted(os.sched_getaffinity(int(p.name)))}
            for name in ['comm','wchan','syscall','schedstat','stack']:
                try:r[name]=(p/name).read_text().strip()
                except OSError as e:r[name]={'unavailable':str(e)}
            # Read-only in-process stack-word symbolization at the kernel-reported
            # sleeping SP. Candidate return addresses, NOT a certified unwind.
            if p.name != str(os.getpid()) and isinstance(r.get('syscall'),str):
                import ctypes
                class DlInfo(ctypes.Structure):
                    _fields_=[('file',ctypes.c_char_p),('base',ctypes.c_void_p),('symbol',ctypes.c_char_p),('address',ctypes.c_void_p)]
                try:
                    sp=int(r['syscall'].split()[-2],16)
                    words=(ctypes.c_void_p*128).from_address(sp)
                    lib=ctypes.CDLL('libdl.so');lib.dladdr.argtypes=[ctypes.c_void_p,ctypes.POINTER(DlInfo)]
                    symbols=[]
                    for index,address in enumerate(words):
                        info=DlInfo()
                        if address and lib.dladdr(address,ctypes.byref(info)) and info.symbol:
                            symbols.append({'word':index,'file':info.file.decode(),'symbol':info.symbol.decode()})
                    r['stack_word_symbols']=symbols
                except (ValueError,OSError,IndexError) as exc:r['stack_word_error']=str(exc)
            rows[p.name]=r
        except FileNotFoundError:pass
    snapshots.append({'seconds':time.monotonic()-start,'phase':phase,'tasks':rows})
    print(phase,rows,flush=True)
snapshot('before_import')
import torch
torch.set_num_threads(1);torch.set_num_interop_threads(1)
torch.autograd.set_multithreading_enabled(False)
snapshot('before_backward')
x=torch.linspace(-1,1,262144,requires_grad=True)
x.register_hook(lambda g: hooks.append({'tid':threading.get_native_id(),'seconds':time.monotonic()-start}) or g)
y=x.sin().square().sum();g=torch.autograd.grad(y,x)[0]
snapshot('after_first_backward')
for i in range(3):time.sleep(.25);snapshot('idle_before_'+str(i))
# Repeated elementwise reverse mode exercises real CPU work without model loading.
end=time.monotonic()+5; count=0
while time.monotonic()<end:
    y=x.sin().square().sum();g=torch.autograd.grad(y,x)[0];count+=1
    if count%100==0:snapshot('backward_active_'+str(count))
snapshot('after_backward_work')
for i in range(4):time.sleep(.25);snapshot('idle_after_'+str(i))
result={'snapshots':snapshots,'backward_hook_tids':sorted(set(h['tid'] for h in hooks)),'hook_count':len(hooks),'iterations':count,'main_tid':threading.get_native_id(),'finite_gradient':bool(torch.isfinite(g).all()),'intraop':torch.get_num_threads(),'interop':torch.get_num_interop_threads(),'clock_ticks':os.sysconf('SC_CLK_TCK'),'environment':{k:os.environ.get(k) for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']},'torch_version':torch.__version__,'torch_path':torch.__file__,'optimizer_updates':0,'model_loaded':False}
atomic_json(OUT,result)
print('complete',flush=True)
