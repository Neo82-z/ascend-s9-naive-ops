"""Shared CPU checks for the exact preprocessed OFF and two candidate modes."""
from pathlib import Path
import re
import subprocess
import tempfile
from physical_probe_support import ROOT

BASE='cc47fcd'


def tokens(source, mode=0):
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp)/'kernel_operator.h').write_text('// preprocessing only\n')
        result=subprocess.check_output(['c++','-E','-P','-x','c++','-I',tmp,
            '-I',str(ROOT/'operators/greater/op_kernel'),'-I',str(ROOT/'operators/greater/op_host'),
            '-DCONFIG_INT32_MAX_EQ=1','-DCONFIG_INT32_UB_BROADCAST=1',
            '-DCONFIG_INT32_PIPELINE_CHANGING_L2_BYPASS=1',
            f'-DCONFIG_KEY10_CURRENT_ZERO={mode}','-'],input=source,text=True)
    # Preserve string/character literals; ignore only comments (already gone)
    # and whitespace. This is source identity, not a CANN object hash claim.
    return re.findall(r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|\w+|[^\s]',result)
