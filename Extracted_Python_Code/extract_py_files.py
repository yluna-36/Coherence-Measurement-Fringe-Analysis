"""Rebuild the optional local mirror without overwriting edited copies."""
import os
import shutil
from pathlib import Path

EXCLUDE = {'.git', '__pycache__', '.venv', 'venv', 'env', 'node_modules',
           '.idea', '.vscode', '.tox', '.mypy_cache', '.pytest_cache'}


def extract_py_files():
    destination = Path(__file__).resolve().parent
    source = destination.parent
    copied = unchanged = 0
    conflicts = []
    for directory, dirs, files in os.walk(source):
        folder = Path(directory)
        dirs[:] = sorted(d for d in dirs if d not in EXCLUDE
                         and folder / d != destination and not (folder / d).is_symlink())
        for name in sorted(files):
            original = folder / name
            if not name.endswith('.py') or original.is_symlink():
                continue
            relative = original.relative_to(source)
            target = destination / relative
            if (target.is_symlink() or any((destination / parent).is_symlink()
                                           for parent in relative.parents)):
                conflicts.append(relative)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists():
                if target.is_file() and target.read_bytes() == original.read_bytes():
                    unchanged += 1
                else:
                    conflicts.append(relative)
                continue
            with original.open('rb') as src, target.open('xb') as dst:
                shutil.copyfileobj(src, dst)
            shutil.copystat(original, target)
            copied += 1
    print(f'已补齐 {copied} 个文件，已有 {unchanged} 个相同副本，冲突 {len(conflicts)} 个。')
    for path in conflicts:
        print(f'保留本地文件，请手动检查 {path}')
    return len(conflicts)


if __name__ == '__main__':
    raise SystemExit(1 if extract_py_files() else 0)
