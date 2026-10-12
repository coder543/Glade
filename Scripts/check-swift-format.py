"""Check repository Swift sources, excluding ignored build/dependency trees."""
from pathlib import Path
import subprocess

root = Path(__file__).resolve().parents[1]
files = subprocess.check_output(['rg', '--files', '-g', '*.swift'], cwd=root, text=True).splitlines()
if not files:
    raise SystemExit('No Swift sources found')
failed = False
for name in sorted(files):
    result = subprocess.run(['swift', 'format', 'format', name], cwd=root, capture_output=True)
    if result.returncode:
        print(result.stderr.decode(), end='')
        failed = True
    elif result.stdout != (root / name).read_bytes():
        print(f'{name}: formatting differs; run swift format format --in-place {name}')
        failed = True
raise SystemExit(1 if failed else 0)
