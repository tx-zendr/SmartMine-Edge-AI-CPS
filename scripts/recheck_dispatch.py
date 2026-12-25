"""Run in a child process so Windows releases simulator log handles before cleanup."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile

if __name__ == "__main__":
    out = Path(sys.argv[1] if len(sys.argv)>1 else "docs/validation/stable").resolve()
    script = Path(__file__).with_name("run_30_seed_statistical_validation.py").resolve()
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run([sys.executable,str(script)],cwd=tmp,check=True,
                       env=dict(os.environ,SMARTMINE_RO_OUT=str(out)))
