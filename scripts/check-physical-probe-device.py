#!/usr/bin/env python3
"""Focused correctness and signal measurement through the original S9 bridge.

One fresh application, two representative cases by default. Run matching
OFF/ON applications in both orders; this tool does not decide OJ hit/miss.
"""
import argparse
import csv
import ctypes
from decimal import Decimal
import hashlib
import json
import os
from pathlib import Path
import shlex
import statistics
import subprocess
import sys


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def bindings(module, vendor, op):
    library=ctypes.CDLL(module.__file__,mode=os.RTLD_LAZY|os.RTLD_NOLOAD)
    get=getattr(library,'_Z16GetOpApiFuncAddrPKc')
    get.argtypes=[ctypes.c_char_p];get.restype=ctypes.c_void_p
    class Info(ctypes.Structure):
        _fields_=[('fname',ctypes.c_char_p),('base',ctypes.c_void_p),('sname',ctypes.c_char_p),('addr',ctypes.c_void_p)]
    dl=ctypes.CDLL('libdl.so.2');dl.dladdr.argtypes=[ctypes.c_void_p,ctypes.POINTER(Info)];dl.dladdr.restype=ctypes.c_int
    result={};stem={'greater':'aclnnGreater','transpose':'aclnnTranspose'}[op]
    for name in (stem+'GetWorkspaceSize',stem):
        info=Info();address=get(name.encode())
        if not address or not dl.dladdr(address,ctypes.byref(info)):raise RuntimeError('Cannot resolve loaded API '+name)
        actual=Path(os.fsdecode(info.fname)).resolve()
        if actual!=(vendor/'op_api/lib/libcust_opapi.so').resolve():raise RuntimeError('Wrong loaded API '+str(actual))
        result[name]={'path':str(actual),'sha256':sha(actual)}
    return result


def worker(args, recipe, labels):
    import importlib
    import torch
    import torch_npu  # noqa: F401
    torch.set_num_threads(4);torch.npu.config.allow_internal_format=False
    identity=json.loads(args.wrapper_identity.read_text())
    for name,digest in identity['sources'].items():
        if sha(args.extension_dir/name)!=digest:raise RuntimeError('Wrapper source mismatch: '+name)
    extensions=list(args.extension_dir.glob('custom_ops_lib*.so'))
    if len(extensions)!=1 or sha(extensions[0])!=identity['extension_sha256']:
        raise RuntimeError('Wrapper extension identity mismatch')
    sys.path.insert(0,str(args.extension_dir))
    bridge=importlib.import_module('custom_ops_lib')
    if Path(bridge.__file__).resolve()!=extensions[0].resolve():raise RuntimeError('Unexpected bridge module')
    records=[]
    for label in labels:
        case=recipe['cases'][label];dtype=getattr(torch,case['dtype'])
        generator=torch.Generator().manual_seed(20260909)
        if args.operator=='greater':
            def make(shape):
                if dtype==torch.int32:
                    x=torch.randint(-(2**31),2**31,shape,dtype=dtype,generator=generator)
                    values=[-(2**31),2**31-1,0,-1,1,16777216,16777217,-16777217]
                else:
                    x=torch.randn(shape,dtype=dtype,generator=generator)
                    values=[float('nan'),float('inf'),-float('inf'),0.,-0.,1.,-1.]
                flat=x.reshape(-1);n=min(flat.numel(),len(values))
                flat[:n]=torch.tensor(values[:n],dtype=dtype)
                return x
            a,b=make(case['self_shape']),make(case['other_shape'])
            pattern=case.get('input_pattern','random')
            if pattern!='random' and dtype!=torch.int32:
                raise RuntimeError('Structured extreme patterns require INT32')
            if pattern=='all-gt':
                a.fill_(2147483647);b.fill_(-2147483648)
            elif pattern=='all-equal':
                a.fill_(-2147483648);b.fill_(-2147483648)
            elif pattern!='random':
                raise RuntimeError('Unknown input pattern: '+pattern)
            expected=torch.gt(a,b);an,bn=a.npu(),b.npu()
            actual=bridge.custom_op(an,bn)
            cpu=actual.cpu()
            if cpu.dtype!=torch.bool or cpu.shape!=expected.shape or not torch.equal(cpu,expected):
                raise RuntimeError('Greater accuracy failed: '+label)
            addresses={'self':an.data_ptr(),'other':bn.data_ptr(),'output':actual.data_ptr()}
        else:
            rawtype={torch.float16:torch.int16,torch.float32:torch.int32}.get(dtype,dtype)
            limits=torch.iinfo(rawtype)
            x=torch.randint(limits.min,limits.max,case['shape'],dtype=rawtype,generator=generator).view(dtype)
            expected=x.permute(case['dims']).contiguous();xn=x.npu()
            actual=bridge.custom_op(xn,case['dims'],tuple(expected.shape));cpu=actual.cpu()
            if cpu.dtype!=expected.dtype or cpu.shape!=expected.shape or not torch.equal(cpu.contiguous().view(torch.uint8),expected.view(torch.uint8)):
                raise RuntimeError('Transpose bitwise accuracy failed: '+label)
            addresses={'input':xn.data_ptr(),'output':actual.data_ptr()}
        torch.npu.synchronize()
        records.append({'case':label,'spec':case,'accuracy':'exact','addresses':addresses})
        print(label+': accuracy PASS',flush=True)
    record={'cases':records,'api_bindings':bindings(bridge,args.vendor,args.operator),
            'wrapper_identity_sha256':sha(args.wrapper_identity),'wrapper':identity,
            'device':torch.npu.get_device_name(0),'variant':args.variant}
    (args.output_dir/'worker.json').write_text(json.dumps(record,indent=2)+'\n')


def summarize(output, labels, op):
    files=list((output/'profile').rglob('op_summary*.csv'))
    if len(files)!=1:raise RuntimeError('Expected exactly one op_summary CSV')
    with files[0].open() as stream:rows=list(csv.DictReader(stream))
    rows.sort(key=lambda r:Decimal(r['Task Start Time(us)']))
    if len(rows)!=60*len(labels):raise RuntimeError('Expected original 30 Mul/op pairs per case')
    result=[]
    for i,label in enumerate(labels):
        durations=[];blocks=[]
        for j,row in enumerate(rows[60*i:60*(i+1)]):
            wanted='mul' if j%2==0 else op
            kind=(row.get('OP Type') or row.get('Op Type') or '').lower().replace('_','')
            name=row.get('Op Name','').lower().replace('_','')
            if not (kind==wanted or name.startswith(wanted) or name.startswith('aclnn'+wanted)):
                raise RuntimeError(f'Unexpected task order: {label} {j} {row}')
            if j%2:
                durations.append(float(row['Task Duration(us)']))
                blocks.append(row.get('Block Dim',''))
        sample=durations[10:];median=statistics.median(sample)
        result.append({'case':label,'median_us':median,'mad_us':statistics.median(abs(x-median) for x in sample),
                       'all_30_us':durations,'block_dims':sorted(set(blocks))})
    (output/'performance.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--operator',required=True,choices=['greater','transpose'])
    p.add_argument('--recipe',type=Path,help='explicit checked-in recipe; default physical-probes.json')
    p.add_argument('--variant',required=True)
    p.add_argument('--cases',help='override controls with comma-separated labels for matching OFF/ON')
    p.add_argument('--extension-dir',type=Path,required=True)
    p.add_argument('--wrapper-identity',type=Path,required=True)
    p.add_argument('--vendor',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--profile',action='store_true')
    p.add_argument('--worker',action='store_true',help=argparse.SUPPRESS)
    args=p.parse_args()
    root=Path(__file__).resolve().parents[1]
    recipe=json.loads((args.recipe or root/f'operators/{args.operator}/tests/physical-probes.json').read_text())
    if recipe['operator']!=args.operator:p.error('Recipe/operator mismatch')
    if args.variant not in recipe['variants']:p.error('Unknown variant')
    labels=args.cases.split(',') if args.cases else recipe['variants'][args.variant]['controls']
    if not labels or len(labels)!=len(set(labels)) or any(x not in recipe['cases'] for x in labels):p.error('Unknown/duplicated case')
    for attr in ('extension_dir','wrapper_identity','vendor','output_dir'):
        setattr(args,attr,getattr(args,attr).resolve())
    if args.worker:worker(args,recipe,labels);return
    import fcntl
    args.output_dir.mkdir(parents=True,exist_ok=False)
    with (args.output_dir.parent/'physical-probes-npu.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        env=os.environ.copy()
        if env.get('LD_PRELOAD'):raise RuntimeError('Remove LD_PRELOAD before profiling')
        env['ASCEND_CUSTOM_OPP_PATH']=str(args.vendor)
        env['LD_LIBRARY_PATH']=':'.join([str(args.vendor/'op_api/lib'),*(x for x in env.get('LD_LIBRARY_PATH','').split(':') if x and '/vendors/' not in x)])
        before={str(p.relative_to(args.vendor)):sha(p) for p in sorted(args.vendor.rglob('*')) if p.is_file()}
        if 'op_api/lib/libcust_opapi.so' not in before:raise RuntimeError('Incomplete vendor installation')
        (args.output_dir/'installed-before.json').write_text(json.dumps(before,indent=2)+'\n')
        command=[sys.executable,str(Path(__file__).resolve()),*sys.argv[1:],'--worker']
        if args.profile:
            command=['msprof','--application='+shlex.join(command),'--output='+str(args.output_dir/'profile')]
        with (args.output_dir/'application.log').open('w') as log:
            subprocess.run(command,env=env,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=300)
        after={str(p.relative_to(args.vendor)):sha(p) for p in sorted(args.vendor.rglob('*')) if p.is_file()}
        if after!=before:raise RuntimeError('Installed artifacts changed during test')
        if args.profile:
            summarize(args.output_dir,labels,args.operator)
            for result in json.loads((args.output_dir/'performance.json').read_text()):
                expected=recipe['cases'][result['case']].get('expected_block_dim',{}).get(args.variant)
                if expected is not None and result['block_dims']!=[str(expected)]:
                    raise RuntimeError('Unexpected actual Block Dim: '+str(result))
        print('Application validated; compare matching OFF/ON records before interpreting signal.')


if __name__=='__main__':main()
