"""Package a runnable local release while excluding all private runtime data."""
import argparse
import hashlib
import json
import os
import subprocess
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]
SKIP_DIRS = {'.git', '.venv', 'node_modules', '.next', '__pycache__', '.pytest_cache', 'test-results', 'playwright-report'}


def release_files():
    for current, dirs, names in os.walk(ROOT):
        relative = Path(current).relative_to(ROOT)
        dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS and not (relative == Path('.impeccable') and d == 'review'))
        if relative == Path('data'):
            dirs[:] = []
            names = [n for n in names if n in {'.gitkeep', 'README.md'}]
        for name in sorted(names):
            path = Path(current) / name
            if path.is_symlink() or name.startswith('.env') or name in {'RELEASE_MANIFEST.json'} or name.endswith(('.pyc', '.sqlite3', '.sqlite3-wal', '.sqlite3-shm', '.log', '.err')):
                continue
            if path.suffix == '.json' and Path(str(path) + '.gz').is_file():
                continue
            yield path, path.relative_to(ROOT).as_posix()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=ROOT.parent/'TaskMint-10.0.zip')
    args = parser.parse_args()
    target = args.output.resolve()
    if ROOT == target or ROOT in target.parents:
        raise ValueError('Write release archives outside the source project')
    target.parent.mkdir(parents=True, exist_ok=True)
    files = list(release_files())
    try:
        revision = subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True,stderr=subprocess.DEVNULL).strip()
        worktree_status = subprocess.check_output(['git','status','--porcelain','--untracked-files=all'],cwd=ROOT,text=True,stderr=subprocess.DEVNULL)
    except (OSError,subprocess.CalledProcessError):
        revision = None
        worktree_status = ''
    manifest = {'version': '10.0-local', 'source_commit':revision, 'private_runtime_data_included': False,
                'working_tree_changes_included': bool(worktree_status),
                'files': {name: hashlib.sha256(path.read_bytes()).hexdigest() for path, name in files}}
    (ROOT/'RELEASE_MANIFEST.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    with zipfile.ZipFile(target, 'w', zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for path, name in files:
            archive.write(path, name)
        archive.write(ROOT/'RELEASE_MANIFEST.json', 'RELEASE_MANIFEST.json')
    with zipfile.ZipFile(target) as archive:
        assert archive.testzip() is None
        assert 'frontend/out/index.html' in archive.namelist()
        assert not any(n.startswith('data/') and n not in {'data/.gitkeep','data/README.md'} for n in archive.namelist())
    print(json.dumps({'path': str(target), 'bytes': target.stat().st_size,
                      'sha256': hashlib.sha256(target.read_bytes()).hexdigest(), 'files': len(files)+1}))


if __name__ == '__main__':
    main()
