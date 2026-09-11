#!/usr/bin/env python3
"""Print CPU Host and predicate checks for all five Case2 probe variants."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'operators/greater/tests'))
from physical_probe_support import compile_cpp
from case2_probe_support import RECIPE, host_body

records = []
for name in RECIPE['main_variants'][1:]:
    flags = {**RECIPE['common_flags'], **RECIPE['variants'][name]['flags']}
    with tempfile.TemporaryDirectory() as d:
        binary = compile_cpp(d,host_body(name),
            mode=int(flags['ASCEND_S9_GREATER_PHYSICAL_PROBE']),
            max_value=int(flags['ASCEND_S9_GREATER_PHYSICAL_PROBE_MAX_VALUE']),
            threshold=int(flags['ASCEND_S9_GREATER_PHYSICAL_PROBE_MIN_ELEMENTS']))
        lines = subprocess.check_output([str(binary)],text=True).splitlines()
    for line in lines:
        label,*values = line.split(',')
        records.append({'probe':name,'case':label,**dict(zip(
            ('key','tileElements','runElements','changingRowStep','segmentCount',
             'periodRows','batchRows','totalElements','blockDim','hit'),map(int,values)))})
print(json.dumps({'kind':'cpu_actual_host_and_predicate_not_device_capture',
    'target':{'aiv':40,'ub_bytes':192*1024},'plans':records},indent=2))
