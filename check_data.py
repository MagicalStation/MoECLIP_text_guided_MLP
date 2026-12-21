import os
from pathlib import Path
root=Path(os.getenv('MOE_DATA','data'))
files=Path('data-files.txt').read_text().splitlines()
missing=[f for f in files if not (root/f).is_file()]
if missing: raise SystemExit(f'Missing {len(missing)} files under {root}: {missing[:3]}')
print('Data OK',len(files))
