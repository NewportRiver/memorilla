"""Stdlib-only bounded process supervisor. See run(), Limits, and --help.
Only cooperative, non-daemonizing commands are supported; not a security sandbox.
"""
from dataclasses import dataclass, asdict
import argparse
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import tempfile
import time

STATES = ('PRECHECK', 'RUNNING', 'EXIT_DETECTED', 'FINALIZING', 'REAPED',
          'COMPLETED', 'FAILED', 'TERMINATED_RESOURCE_LIMIT')

@dataclass(frozen=True)
class Limits:
    rss_bytes: int = 1073741824
    available_bytes: int = 536870912
    hard_seconds: float = 300
    soft_seconds: float = 240
    interval: float = .01
    telemetry_grace: float = 1.0
    max_processes: int = 1
    max_threads: int = 1


def atomic_json(path, value, before_replace=None):
    """fsync data, atomic replace, fsync directory; old generation survives interruption."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name + '.', suffix='.tmp', dir=path.parent)
    try:
        with os.fdopen(fd, 'w') as stream:
            json.dump(value, stream, indent=2, allow_nan=False)
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
        if before_replace:
            before_replace()
        os.replace(tmp, path)
        directory = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        try:
            os.unlink(tmp)
        except FileNotFoundError:
            pass


def available():
    fields = dict(line.split(':', 1) for line in Path('/proc/meminfo').read_text().splitlines())
    return int(fields['MemAvailable'].split()[0]) * 1024


def members(pgid):
    result = []
    for entry in Path('/proc').iterdir():
        if not entry.name.isdigit():
            continue
        try:
            if entry.stat().st_uid != os.getuid():
                continue
            # comm may contain spaces or parentheses.
            stat = (entry / 'stat').read_text().rsplit(')', 1)[1].split()
            if int(stat[2]) == pgid and stat[0] != 'Z':
                result.append(int(entry.name))
        except (FileNotFoundError, ProcessLookupError):
            continue
    return result


def sample(pid):
    status = dict(line.split(':', 1) for line in Path(f'/proc/{pid}/status').read_text().splitlines())
    # A dying non-zombie can already lack VmRSS. Caller confirms wait status.
    rss = int(status['VmRSS'].split()[0]) * 1024
    hwm = int(status['VmHWM'].split()[0]) * 1024
    pss = None
    try:
        rollup = Path(f'/proc/{pid}/smaps_rollup').read_text()
        pss = int(next(x for x in rollup.splitlines() if x.startswith('Pss:')).split()[1]) * 1024
    except (OSError, StopIteration):
        pass  # PSS explicitly optional, RSS/HWM/memory/process/thread telemetry mandatory.
    return dict(rss_bytes=rss, vmhwm_bytes=hwm, pss_bytes=pss,
                available_bytes=available(), threads=int(status['Threads']),
                members=members(pid))


def exited(pid):
    # WNOWAIT retains ownership/PID until cleanup and wait4 accounting.
    return os.waitid(os.P_PID, pid, os.WEXITED | os.WNOHANG | os.WNOWAIT) is not None


def run(command, output_dir, *, limits=Limits(), cwd=None, sampler=sample, pin_cpu=True, cpu_budget=False):
    """Run one child, return durable result. Unique output_dir required.

    sampler injection is for qualification only. No scientific budget authorization
    is implied: parent must maintain cumulative <=1800s scientific ledger separately.
    Call from a single-threaded owner; do not install SIGCHLD auto-reaping handlers.
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    record: dict = dict(schema='lite008x-r2-supervisor-v1', command=list(command),
                  limits=asdict(limits), transitions=[], samples=[], child_reaped=False,
                  returncode=None, reason=None, soft_deadline_exceeded=False,
                  wait4=None, peak_sampled_rss_bytes=None, peak_vmhwm_bytes=None,
                  peak_sampled_pss_bytes=None, minimum_available_bytes=None)
    def state(name):
        record['state'] = name
        record['transitions'].append(dict(state=name, seconds=time.monotonic()-start))
        try:
            atomic_json(out / 'state.json', record)
        except OSError as exc:
            # Publication failure must not bypass process-group cleanup.
            record['reason'] = 'state_publication_failure: ' + repr(exc)
            record['publication_error'] = repr(exc)
    from experiments.lite_cpu_budget import CPUWindow
    cpu_window=CPUWindow() if cpu_budget else None
    record['cpu_policy']='rolling_10s_max_1.05' if cpu_budget else 'legacy'
    previous_affinity={};record['affinity_changes']=[]
    if cpu_window is not None:cpu_window.observe(0.0,0.0)
    state('PRECHECK')
    proc = None
    terminal = 'FAILED'
    try:
        if record['reason']:
            raise RuntimeError(record['reason'])
        for key, value in asdict(limits).items():
            if not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ValueError('invalid limit: ' + key)
        if limits.soft_seconds > limits.hard_seconds or not command:
            raise ValueError('invalid preflight command/deadlines')
        if not hasattr(os, 'wait4') or not hasattr(os, 'WNOWAIT'):
            raise RuntimeError('wait4/waitid WNOWAIT required')
        memory = available()
        record['minimum_available_bytes'] = memory
        if memory < limits.available_bytes:
            raise RuntimeError('preflight memory reserve')
        cpu = min(os.sched_getaffinity(0))
        env = dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
                   OPENBLAS_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1',
                   VECLIB_MAXIMUM_THREADS='1', TOKENIZERS_PARALLELISM='false',
                   CUDA_VISIBLE_DEVICES='-1', PYTHONDONTWRITEBYTECODE='1')
        record['cpu_affinity'] = [cpu] if pin_cpu else sorted(os.sched_getaffinity(0))
        with (out / 'stdout-stderr.txt').open('wb') as log:
            proc = subprocess.Popen(command, cwd=cwd, env=env, stdout=log,
                                    stderr=subprocess.STDOUT, start_new_session=True,
                                    preexec_fn=(lambda: os.sched_setaffinity(0, {cpu})) if pin_cpu else None)
            record['pid'] = proc.pid
            state('RUNNING')
            while True:
                if record['reason']:
                    break
                if exited(proc.pid):
                    state('EXIT_DETECTED')
                    break
                elapsed = time.monotonic()-start
                record['soft_deadline_exceeded'] = elapsed >= limits.soft_seconds
                if elapsed >= limits.hard_seconds:
                    terminal = 'TERMINATED_RESOURCE_LIMIT'
                    record['reason'] = 'hard_timeout'
                    break
                try:
                    telemetry = sampler(proc.pid)
                except (OSError, KeyError, ValueError, StopIteration) as exc:
                    # A process may disappear between the exit probe and /proc read.
                    # Do not call Popen.poll here: on Android it may reap the child
                    # before the supervisor's wait4 accounting path.  Use bounded
                    # waitid-based exit confirmation, then let wait4 own the reap.
                    deadline = min(start+limits.hard_seconds, time.monotonic()+limits.telemetry_grace)
                    while not exited(proc.pid) and time.monotonic() < deadline:
                        time.sleep(min(.002, limits.interval))
                    if exited(proc.pid):
                        record['exit_telemetry_gap'] = repr(exc)
                        state('EXIT_DETECTED')
                        break
                    record['reason'] = 'active_telemetry_loss: ' + repr(exc)
                    break
                for tid,task in telemetry.get('task_telemetry',{}).items():
                    mask=task['affinity']
                    if tid in previous_affinity and previous_affinity[tid]!=mask:
                        record['affinity_changes'].append({'seconds':elapsed,'tid':tid,'previous':previous_affinity[tid],'observed':mask})
                    previous_affinity[tid]=mask
                rolling=None
                if cpu_window is not None:
                    rolling=cpu_window.observe(time.monotonic()-start,telemetry['process_cpu_seconds'])
                    telemetry['rolling_cpu_core_equivalents']=rolling
                record['samples'].append(dict(seconds=elapsed, **telemetry))
                for target, source in [('peak_sampled_rss_bytes', 'rss_bytes'),
                                       ('peak_vmhwm_bytes', 'vmhwm_bytes'),
                                       ('peak_sampled_pss_bytes', 'pss_bytes')]:
                    value = telemetry[source]
                    if value is not None:
                        record[target] = max(record[target] or 0, value)
                record['minimum_available_bytes'] = min(record['minimum_available_bytes'], telemetry['available_bytes'])
                violation = ('rss' if telemetry['rss_bytes'] > limits.rss_bytes else
                             'memory_reserve' if telemetry['available_bytes'] < limits.available_bytes else
                             'threads' if telemetry['threads'] > limits.max_threads else
                             'process_count' if len(telemetry['members']) > limits.max_processes else
                             'sustained_cpu' if cpu_window is not None and rolling is not None and rolling>cpu_window.maximum else None)
                if violation:
                    terminal = 'TERMINATED_RESOURCE_LIMIT'
                    record['reason'] = violation
                    break
                time.sleep(limits.interval)
    except BaseException as exc:
        record['reason'] = repr(exc)
    finally:
        record['execution_wall_seconds']=time.monotonic()-start
        state('FINALIZING')
        if proc is not None:
            # Always kill the group, even when its leader exited normally.
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            pid, status, usage = os.wait4(proc.pid, 0)
            proc.returncode = os.waitstatus_to_exitcode(status)
            record['returncode'] = proc.returncode
            record['child_reaped'] = pid == proc.pid
            record['wait4'] = dict(maxrss_bytes=usage.ru_maxrss*1024,
                                   user_seconds=usage.ru_utime, system_seconds=usage.ru_stime)
            record['final_cpu_seconds']=usage.ru_utime+usage.ru_stime
            record['final_cpu_core_equivalents']=record['final_cpu_seconds']/record['execution_wall_seconds']
            if record['reason'] is None and usage.ru_maxrss*1024>limits.rss_bytes:
                record['reason']='final_rss';terminal='TERMINATED_RESOURCE_LIMIT'
            if record['reason'] is None and cpu_budget and record['execution_wall_seconds']>=10 and record['final_cpu_core_equivalents']>1.05:
                record['reason']='final_sustained_cpu';terminal='TERMINATED_RESOURCE_LIMIT'
            deadline = time.monotonic()+1
            survivors = members(proc.pid)
            while survivors and time.monotonic() < deadline:
                time.sleep(.01)
                survivors = members(proc.pid)
            record['live_group_survivors'] = survivors
            if survivors:
                record['reason'] = 'group_cleanup_incomplete'
                terminal = 'FAILED'
            if record['reason'] is None:
                terminal = 'COMPLETED' if proc.returncode == 0 else 'FAILED'
                if proc.returncode != 0:
                    record['reason'] = 'nonzero_exit'
            state('REAPED')
        record['wall_seconds'] = time.monotonic()-start
        state(terminal)
        atomic_json(out / 'result.json', record)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--hard-seconds', type=float, default=300)
    parser.add_argument('--soft-seconds', type=float, default=240)
    parser.add_argument('command', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ['--'] else args.command
    result = run(command, args.output_dir, limits=Limits(hard_seconds=args.hard_seconds, soft_seconds=args.soft_seconds))
    print(json.dumps({k: result[k] for k in ('state', 'reason', 'returncode', 'wall_seconds')}))
    return 0 if result['state'] == 'COMPLETED' else 1

if __name__ == '__main__':
    raise SystemExit(main())
