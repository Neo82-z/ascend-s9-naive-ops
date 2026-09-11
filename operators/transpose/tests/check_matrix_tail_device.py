#!/usr/bin/env python3
"""Full byte comparison for key2 tail stores and cross-matrix ownership."""
import argparse
import ctypes
import importlib
import json
import sys
from pathlib import Path

SHAPES=[(17,65),(33,129),(257,513),(1025,65),(2,3,5),(7,17,65),
        (3,33,129),(2,257,513),(2,1025,65),(2,4097,65),(3,4096,64)]
LARGE=[(4097,8192),(257,131072),(2,257,65535),(2,4097,8193)]

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--extension-dir',type=Path)
    p.add_argument('--opapi',type=Path)
    p.add_argument('--large',action='store_true')
    p.add_argument('--list',action='store_true')
    args=p.parse_args()
    shapes=SHAPES+(LARGE if args.large else [])
    if args.list:print(json.dumps(shapes));return
    if not args.extension_dir or not args.opapi:p.error('extension-dir and opapi are required')
    import torch
    import torch_npu
    torch.set_num_threads(4)
    torch.npu.config.allow_internal_format=False
    ctypes.CDLL(str(args.opapi.resolve()),mode=ctypes.RTLD_GLOBAL)
    sys.path.insert(0,str(args.extension_dir.resolve()))
    bridge=importlib.import_module('custom_ops_lib')
    count=0
    for dtype,rawtype in [(torch.int8,torch.int8),(torch.float16,torch.int16),
                          (torch.int32,torch.int32),(torch.float32,torch.int32)]:
        for shape in shapes:
            g=torch.Generator().manual_seed(20260909)
            info=torch.iinfo(rawtype)
            x=torch.randint(info.min,info.max,shape,dtype=rawtype,generator=g).view(dtype)
            dims=(1,0) if len(shape)==2 else (0,2,1)
            expected=x.permute(dims).contiguous()
            actual=bridge.custom_op(x.npu(),dims,tuple(expected.shape)).cpu()
            assert actual.dtype==expected.dtype and actual.shape==expected.shape,(shape,dtype)
            assert torch.equal(actual.contiguous().view(torch.uint8),expected.view(torch.uint8)),(shape,dtype)
            count+=1
            print(json.dumps(dict(shape=shape,dims=dims,dtype=str(dtype),accuracy='bit-exact',device=torch.npu.get_device_name(0))),flush=True)
    print(f'Matrix tail checks passed: {count}',flush=True)

if __name__=='__main__':main()
