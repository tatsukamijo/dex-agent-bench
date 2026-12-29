"""Runs an unmodified task file after redirecting Arena library assets from NVIDIA's retired staging bucket to
production (the same shim most tasks ship as arena_assets_fix.py). RC_ORIG_TASK = the task file; RC_FIX_DIR = a
folder holding arena_assets_fix.py."""
import os, sys
sys.path.insert(0, os.environ["RC_FIX_DIR"])
import arena_assets_fix  # noqa: F401,E402
_orig = os.environ["RC_ORIG_TASK"]
sys.path.insert(0, os.path.dirname(_orig))
__file__ = _orig
exec(compile(open(_orig).read(), _orig, "exec"), globals())
