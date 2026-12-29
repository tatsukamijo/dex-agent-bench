"""Diagnostic for yam_server.replay on tasks whose scorer keeps a module-level _STATE dict: every 5 ticks write the
plain values of _STATE (DEXBENCH_DIAG_OUT, one JSON line each)."""
import gc, json, os, sys, types

def _is(m):
    try:
        if not isinstance(m, types.ModuleType): return False
        d = object.__getattribute__(m, "__dict__")
        return isinstance(d.get("_STATE"), dict) and "OBJECTS" in d
    except Exception:
        return False
_mods = [m for m in list(sys.modules.values()) if _is(m)] or [o for o in gc.get_objects() if _is(o)]
print(f"[diag] scorer modules found: {[getattr(m, '__name__', '?') for m in _mods]}", flush=True)
_out = open(os.environ["DEXBENCH_DIAG_OUT"], "w"); _n = [0]
def _plain(v):
    if isinstance(v, (bool, int, str)) or v is None: return v
    try: return round(float(v), 5)
    except Exception: return type(v).__name__
def tick(server):
    _n[0] += 1
    if _n[0] % 5: return
    rec = {"t": round(float(server.t), 2)}
    for m in _mods: rec.update({k: _plain(v) for k, v in m._STATE.items()})
    _out.write(json.dumps(rec) + "\n"); _out.flush()
