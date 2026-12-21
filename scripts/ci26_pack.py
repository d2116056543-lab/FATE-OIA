"""Create a source-only deployment archive. No task checkpoints or user data."""
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import hashlib
import subprocess
import sys

dest = Path(sys.argv[1])
paths = subprocess.check_output(['git', 'ls-files', '-co', '--exclude-standard', '--',
    'configs', 'tests', 'fate_oia', 'utils.py', 'vision_transformer.py', 'scripts/ci26_pack.py'], text=True)
with ZipFile(dest, 'w', ZIP_DEFLATED, compresslevel=7) as z:
    for p in sorted(set(paths.splitlines())):
        if Path(p).suffix in ('.py', '.yaml', '.json'):
            z.write(p)
print(dest, dest.stat().st_size, hashlib.sha256(dest.read_bytes()).hexdigest())
