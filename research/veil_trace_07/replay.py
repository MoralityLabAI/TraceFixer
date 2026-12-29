#!/usr/bin/env python3
"""Replay the frozen VT02/VT06 CLI receipts and record local evidence."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
JOBS = [
    ('vt02_parity', 'research/veil_trace_02/parity.js', 'research/veil_trace_02/receipt.json'),
    ('vt06_search', 'research/veil_trace_06/search.js', 'research/veil_trace_06/search_receipt.json'),
    ('vt06_policy', 'research/veil_trace_06/policy.js', 'research/veil_trace_06/policy_receipt.json'),
    ('vt06_structural', 'research/veil_trace_06/structural.js', 'research/veil_trace_06/structural_receipt.json'),
]

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def _reject_nonfinite_constant(token):
    raise ValueError(f'Non-standard JSON constant rejected: {token!r}')

def strict_json_loads(text):
    return json.loads(text, parse_constant=_reject_nonfinite_constant)

def compare(a, b, path='$', differences=None):
    if differences is None:
        differences = []
    if isinstance(a, dict) and isinstance(b, dict):
        if a.keys() != b.keys():
            differences.append({'path':path, 'kind':'keys', 'expected':sorted(a), 'actual':sorted(b)})
        for key in a.keys() & b.keys():
            compare(a[key], b[key], path+'.'+key, differences)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            differences.append({'path':path, 'kind':'length', 'expected':len(a), 'actual':len(b)})
        for i, (x, y) in enumerate(zip(a,b)):
            compare(x,y,f'{path}[{i}]',differences)
    elif type(a) is not type(b) or a != b or (isinstance(a, float) and not math.isfinite(a)) or (isinstance(b, float) and not math.isfinite(b)):
        numeric = isinstance(a,(int,float)) and not isinstance(a,bool) and isinstance(b,(int,float)) and not isinstance(b,bool)
        finite = numeric and math.isfinite(a) and math.isfinite(b)
        discrete = finite and float(a).is_integer() and float(b).is_integer()
        delta = abs(a-b) if finite else None
        differences.append({'path':path,'kind':'float' if finite and not discrete else 'discrete', 'expected':a,'actual':b,'abs_delta':delta})
    return differences

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--node',default='node')
    parser.add_argument('--output',type=Path,default=HERE/'qualification')
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    cpuinfo = Path('/proc/cpuinfo')
    if cpuinfo.is_file():
        cpu = next((line.split(':',1)[1].strip() for line in cpuinfo.read_text(encoding='utf-8', errors='replace').splitlines() if line.startswith('model name')), 'unknown')
    else:
        cpu = platform.processor() or 'unknown'
    env = {'platform':platform.system(), 'machine':platform.machine(), 'kernel':platform.release(),
           'cpu_model':cpu,'logical_cpus':os.cpu_count(),'node':subprocess.check_output([args.node,'--version'],text=True).strip(),
           'python':platform.python_version(),'source_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
           'clock':'time.perf_counter','scope':'shared CPU container; no CPU affinity; fresh process per deterministic replay'}
    rows = []
    for name, script, expected in JOBS:
        stdout = out/(name+'.json')
        stderr = out/(name+'.stderr.txt')
        started = time.perf_counter()
        with stdout.open('w', encoding='utf-8') as o, stderr.open('w', encoding='utf-8') as e:
            try:
                run = subprocess.run([args.node,script],cwd=ROOT,stdout=o,stderr=e,timeout=180)
                exit_code = run.returncode
            except subprocess.TimeoutExpired:
                exit_code = 124
        row = {'name':name,'command':['node',script],'exit_code':exit_code,
               'elapsed_seconds':time.perf_counter()-started,'script_sha256':sha(ROOT/script),
               'expected_sha256':sha(ROOT/expected),'actual_sha256':sha(stdout)}
        if exit_code == 0:
            try:
                diff = compare(strict_json_loads((ROOT/expected).read_text(encoding='utf-8')),strict_json_loads(stdout.read_text(encoding='utf-8')))
                row.update(exact_json=not diff,discrete_mismatches=sum(d['kind']!='float' for d in diff),
                           float_mismatches=sum(d['kind']=='float' for d in diff),
                           max_float_abs_delta=max((d['abs_delta'] for d in diff if d['kind']=='float'),default=0),
                           differences=diff)
                row['status'] = 'PASS_EXACT' if not diff else 'MISMATCH'
            except (ValueError,TypeError) as e:
                row.update(status='INVALID_JSON',error=str(e))
        else:
            row['status']='COMMAND_FAILED'
        rows.append(row)
        print(json.dumps({k:v for k,v in row.items() if k!='differences'}),flush=True)
    report = {'study':'VEIL-TRACE-07','environment':env,'receipts':rows,
              'all_exact':all(r.get('exact_json',False) for r in rows),
              'tolerance_policy':'Exact JSON equality required; mismatches are enumerated, no tolerance silently applied.'}
    (out/'replay_receipt.json').write_text(json.dumps(report,indent=2)+'\n', encoding='utf-8')
    return 0 if report['all_exact'] else 1

if __name__ == '__main__':
    raise SystemExit(main())
