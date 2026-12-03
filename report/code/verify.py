"""Run all dataset-free checks with one Python interpreter; fail on the first error."""
import os
import platform
from pathlib import Path
import subprocess
import sys

import numpy as np

HERE=Path(__file__).resolve().parent

def main():
    if sys.flags.optimize:
        sys.exit('Do not run checks with -O or PYTHONOPTIMIZE.')
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1',PYTHONOPTIMIZE='0')
    print(f'Python {platform.python_version()}, NumPy {np.__version__}',flush=True)
    for script in ('run_checks.py','selftest_mutants.py','boundary_checks.py','regression_checks.py','contraction.py',
                   'finite_transport.py','cut_oracle.py','quotient_check.py','crosscheck.py'):
        print(f'\n>>> {sys.executable} -B {script}',flush=True)
        subprocess.run([sys.executable,'-B',script],cwd=HERE,env=env,check=True)


if __name__=='__main__':main()
