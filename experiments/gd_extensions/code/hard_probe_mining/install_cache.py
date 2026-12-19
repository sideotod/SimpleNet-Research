"""Run on the server:  python install_cache.py SRC_DIR DST_DIR

Copies the code in SRC_DIR to the NEW directory DST_DIR, puts cache_train.py next to it and appends an opt-in hook to
DST_DIR/simplenet.py. SRC_DIR is never modified. The hook does nothing unless NIGHT_CACHE=1 (default off), so
`NIGHT_CACHE=1 python DST_DIR/main.py ...` runs cached and the same command without the variable runs the plain copy.
Not copied: .git, __pycache__, results, output and checkpoint/archive/log files (shortcut: name-based; widen if a needed file is skipped).
"""
import ast
import os
import shutil
import sys

HOOK = '''

# --- NIGHT_CACHE hook (appended by install_cache.py): off unless NIGHT_CACHE=1 ---
import os as _nc_os
if _nc_os.environ.get("NIGHT_CACHE") == "1":
    import sys as _nc_sys
    import cache_train as _nc
    _nc.install(_nc_sys.modules[__name__], synth)
'''
SKIP = shutil.ignore_patterns(".git", "__pycache__", "results", "output", "*.pth", "*.ckpt", "*.zip", "*.pdf", "*.npy", "*.log")

if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    src, dst = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])
    here = os.path.dirname(os.path.abspath(__file__))
    if not os.path.isfile(os.path.join(src, "simplenet.py")):
        sys.exit(f"no simplenet.py in {src}")
    if os.path.exists(dst) or dst.startswith(src + os.sep):
        sys.exit(f"{dst} must be a new directory outside {src}")
    shutil.copytree(src, dst, ignore=SKIP)
    shutil.copy(os.path.join(here, "cache_train.py"), dst)
    path = os.path.join(dst, "simplenet.py")
    text = open(path).read() + HOOK
    ast.parse(text)  # never leave a broken copy behind
    open(path, "w").write(text)
    print(f"patched copy ready: {dst} (set NIGHT_CACHE=1 to enable; {src} untouched)")
