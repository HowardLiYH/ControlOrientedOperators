"""Append-only CPU accounting, portfolio serialization, and per-command CPU cap."""
import argparse
import datetime
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
LEDGER = ROOT / 'results/D2/resource_ledger.jsonl'

def charged():
    return sum(json.loads(s)['cpu_seconds'] for s in LEDGER.read_text().splitlines())

def gate(used, projected, reserve=300):
    return used + 2 * projected + reserve <= 1800

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--label', required=True)
    p.add_argument('--projected', type=float, required=True)
    p.add_argument('--final', action='store_true')
    p.add_argument('command', nargs=argparse.REMAINDER)
    a = p.parse_args()
    cmd = a.command[1:] if a.command[:1] == ['--'] else a.command
    with open('/private/tmp/control-research-scientific.lock', 'a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        used = charged()
        reserve = 0 if a.final else 300
        if not gate(used, a.projected, reserve):
            raise SystemExit(f'BLOCKED CPU gate: {used}+2*{a.projected}+{reserve}>1800')
        remaining = max(1, math.floor(1800-used-reserve))
        def limits():
            resource.setrlimit(resource.RLIMIT_CPU, (remaining, remaining))
        env = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1',
                   MKL_NUM_THREADS='1', VECLIB_MAXIMUM_THREADS='1', NUMEXPR_NUM_THREADS='1',
                   MPLCONFIGDIR=str(ROOT/'.cache/matplotlib'), PYTHONPATH=str(ROOT/'src'))
        start = time.monotonic()
        before = resource.getrusage(resource.RUSAGE_CHILDREN)
        proc = subprocess.run(cmd, cwd=ROOT, env=env, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True, preexec_fn=limits)
        after = resource.getrusage(resource.RUSAGE_CHILDREN)
        cpu = after.ru_utime + after.ru_stime - before.ru_utime - before.ru_stime
        log = ROOT/'results/D2/logs'/f'{a.label}.txt'
        if log.exists():
            log = log.with_name(f'{a.label}-{time.time_ns()}.txt')
        log.write_text(proc.stdout)
        record = dict(event=a.label, timestamp=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                      command=cmd, cpu_seconds=cpu, wall_seconds=time.monotonic()-start,
                      charged_total=used+cpu, peak_rss_bytes=after.ru_maxrss if sys.platform=='darwin' else after.ru_maxrss*1024,
                      exit_code=proc.returncode, projected_cpu=a.projected,
                      reserve=reserve, numerical_threads=1, log=str(log.relative_to(ROOT)),
                      log_sha256=hashlib.sha256(log.read_bytes()).hexdigest())
        with LEDGER.open('a') as f:
            f.write(json.dumps(record)+'\n')
        print(proc.stdout, end='')
        print(json.dumps(record, indent=2))
        if record['peak_rss_bytes'] > 2*1024**3:
            raise SystemExit('BLOCKED: process RSS exceeded 2 GiB')
        raise SystemExit(proc.returncode)

if __name__ == '__main__':
    main()
