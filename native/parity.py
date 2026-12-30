"""Android native ABI tests; Python is only the oracle."""
import ctypes as c
import resource
import time
from pathlib import Path
import torch
from experiments.lite_stage_b_worker import parameter_gradient, latent_slot

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
lib = c.CDLL(str(Path(__file__).with_name('latent.so').resolve()))


def call(fn, *xs):
    fn.argtypes = [c.c_void_p, c.c_size_t] * len(xs)
    fn.restype = c.c_bool
    assert all(x.is_contiguous() and x.dtype == torch.float32 for x in xs)
    return fn(*(v for x in xs for v in (x.data_ptr(), x.numel())))


for seed in range(4):
    torch.manual_seed(seed)
    q, x, g = torch.randn(384, 8)/20, torch.randn(384), torch.randn(576)
    u, out = torch.empty(8), torch.empty(576, 8)
    assert not call(lib.project, q[:-1], x, u)
    assert not call(lib.residual_gradient, g, u, out[:-1])
    start = time.perf_counter_ns()
    assert call(lib.project, q, x, u)
    assert call(lib.residual_gradient, g, u, out)
    dt = time.perf_counter_ns()-start
    ref = parameter_gradient(g, q, x)
    torch.testing.assert_close(u, q.T@x, atol=5e-6, rtol=1e-5)
    torch.testing.assert_close(out, ref, atol=5e-6, rtol=1e-5)
    print(seed, 'max abs', (out-ref).abs().max().item(), 'ABI incl wrapper ns', dt)
    e, w, d = torch.randn(576), torch.randn(576, 384)/20, torch.randn(576, 8)/3
    z = torch.empty_like(e)
    assert not call(lib.latent_slot, e, w[:-1], q, x, d, z)
    start = time.perf_counter_ns()
    assert call(lib.latent_slot, e, w, q, x, d, z)
    dt = time.perf_counter_ns()-start
    expected = latent_slot(e, w, q, x, d)
    torch.testing.assert_close(z, expected, atol=5e-6, rtol=1e-5)
    print('slot', (z-expected).abs().max().item(), dt)
    w[-1, 0] = float('inf')
    assert not call(lib.latent_slot, e, w, q, x, d, z)
    x[0] = float('nan')
    assert not call(lib.project, q, x, u)
    g[0] = float('inf')
    assert not call(lib.residual_gradient, g, u, out)
print('oracle process peak KiB', resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
