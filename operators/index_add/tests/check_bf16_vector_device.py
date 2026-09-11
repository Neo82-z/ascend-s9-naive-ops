#!/usr/bin/env python3
"""BF16 checks with mandatory per-update rounding and finite bit equality.

Run in a fresh process with the selected private OPP and its plain bridge.
Subnormal and extreme-finite cases are included; resulting NaNs compare by class.
"""
import argparse
import ctypes
import importlib
import json
import sys
from pathlib import Path

CASES=[
 ('resident-wide',(1,2048,128),4096,'random'),
 ('resident-tail',(2,7,257),1025,'random'),
 ('chunk-boundary',(2,7,255),257,'random'),
 ('chunk-exact',(2,7,256),257,'random'),
 ('wide-inner',(1,2,8193),65,'random'),
 ('streamed',(1,2048,128),32768,'random'),
 ('duplicate-heavy',(1,128,257),4096,'one'),
 ('round-every-update',(1,4,257),192,'round'),
 ('negative-round',(1,4,257),192,'negative-round'),
 ('empty-index',(2,7,257),0,'random'),
 ('subnormal',(1,4,257),128,'subnormal'),
 ('extreme-finite',(1,4,257),128,'extreme'),
]

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--extension-dir',type=Path)
    p.add_argument('--opapi',type=Path)
    p.add_argument('--list',action='store_true')
    p.add_argument('--case')
    args=p.parse_args()
    selected=[c for c in CASES if not args.case or c[0]==args.case]
    if not selected:p.error('unknown case')
    if args.list:print(json.dumps(selected,indent=2));return
    if not args.extension_dir or not args.opapi:p.error('extension-dir and opapi are required')
    import torch
    import torch_npu
    torch.set_num_threads(4)
    torch.npu.config.allow_internal_format=False
    ctypes.CDLL(str(args.opapi.resolve()),mode=ctypes.RTLD_GLOBAL)
    sys.path.insert(0,str(args.extension_dir.resolve()))
    bridge=importlib.import_module('custom_ops_lib')
    for label,shape,q,mode in selected:
        g=torch.Generator().manual_seed(20260909)
        x=(torch.randn(shape,generator=g)/4).to(torch.bfloat16)
        src=(torch.randn((shape[0],q,shape[2]),generator=g)/16).to(torch.bfloat16)
        idx=torch.arange(q,dtype=torch.int32)%shape[1]
        if mode=='one':idx.zero_()
        if mode in ('round','negative-round'):
            x.zero_();idx.zero_()
            for i in range(q):src[:,i,:]=[256.,1.,-256.][i%3]*(1 if mode=='round' else -1)
        if mode in ('subnormal','extreme'):
            raw=[1,2,127,128,-32767,-32766] if mode=='subnormal' else [0x7f7f,-129,0x7f00,-256,0,0x3f80]
            bits=torch.tensor(raw,dtype=torch.int16).view(torch.bfloat16)
            src=bits.repeat((src.numel()+len(raw)-1)//len(raw))[:src.numel()].reshape(src.shape).clone()
            x.zero_()
        expected=torch.index_add(x,1,idx,src)
        actual=bridge.custom_op(x.npu(),idx.npu(),src.npu(),1).cpu()
        torch.npu.synchronize()
        assert actual.shape==expected.shape and actual.dtype==expected.dtype,label
        nans=torch.isnan(expected)
        assert torch.equal(torch.isnan(actual),nans),label+' NaN class'
        ab=actual.contiguous().view(torch.int16)
        eb=expected.contiguous().view(torch.int16)
        if not torch.equal(ab[~nans],eb[~nans]):
            mismatch=((ab!=eb)&~nans).sum().item()
            raise AssertionError(f'{label}: {mismatch} non-NaN bit mismatches')
        if mode in ('round','negative-round'):assert torch.count_nonzero(expected)==0,label
        print(json.dumps(dict(case=label,accuracy='bit-exact-except-NaN-payload',shape=shape,q=q,device=torch.npu.get_device_name(0))),flush=True)
    print(f'BF16 per-update checks passed: {len(selected)}',flush=True)

if __name__=='__main__':main()
