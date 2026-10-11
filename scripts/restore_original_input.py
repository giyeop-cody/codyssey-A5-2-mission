"""Replay the unchanged task generator and restore its LF-encoded CSV by SHA."""
from pathlib import Path
import hashlib
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
EXPECTED = '4ddf83dd154ee23bb2374a2bbc1aa56d537ef7ad5114c2f162078756542fe1a2'

def restore():
    target = ROOT / 'data/finance_data.csv'
    if target.exists():
        data = target.read_bytes()
        canonical = data.replace(b'\r\n', b'\n')
        if hashlib.sha256(canonical).hexdigest() != EXPECTED:
            raise ValueError('Existing finance input differs from original; preserve and inspect it.')
        if data != canonical:
            target.write_bytes(canonical)
        return target
    with tempfile.TemporaryDirectory() as temp:
        subprocess.run([sys.executable, str(ROOT / 'data_gen.py')], cwd=temp, check=True,
                       capture_output=True)
        # pandas uses OS line endings. The archived reference is UTF-8 with LF.
        data = (Path(temp) / 'finance_data.csv').read_bytes().replace(b'\r\n', b'\n')
    if hashlib.sha256(data).hexdigest() != EXPECTED:
        raise ValueError('Generated CSV differs from archived original input')
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)
    return target

if __name__ == '__main__':
    print(restore())
