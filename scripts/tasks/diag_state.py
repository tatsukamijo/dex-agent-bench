"""Diagnostic for yam_server.replay on tasks whose scorer keeps a _STATE dict and an _update(objects): after every
scoring step write the score, the scorer's flags and every object's position (DEXBENCH_DIAG_OUT, one JSON line per step)."""
import gc, json, os, sys, types

def _is(m):
    try:
        if not isinstance(m, types.ModuleType): return False
        d = object.__getattribute__(m, "__dict__")
        return isinstance(d.get("_STATE"), dict) and callable(d.get("_update")) and "OBJECTS" in d
    except Exception:
        return False
mods = [m for m in list(sys.modules.values()) if _is(m)] or [o for o in gc.get_objects() if _is(o)]
print(f"[diag] scorer modules found: {[getattr(m, '__name__', '?') for m in mods]}", flush=True)
_out = open(os.environ["DEXBENCH_DIAG_OUT"], "w")
def _plain(v):
    if isinstance(v, (bool, int, float, str)) or v is None: return v
    try: return [round(float(x), 5) for x in v][:8]
    except Exception: return str(type(v).__name__)
for M in mods:
    def _wrap(M=M, orig=M._update):
        start = {}
        def _update(objects):
            r = orig(objects)
            try:
                pos = {n: [round(float(x), 5) for x in o.pos] for n, o in objects.items()}
                for n, p in pos.items(): start.setdefault(n, p)
                rec = {"t": round(float(server.t), 3), "ret": _plain(r if not isinstance(r, tuple) else list(r)),
                       "state": {k: _plain(v) for k, v in M._STATE.items() if k != "recent"}, "pos": pos,
                       "moved_mm": {n: round(1000 * sum((a - b) ** 2 for a, b in zip(p, start[n])) ** 0.5, 2) for n, p in pos.items()}}
                for f in ("collet_pressed", "pulled"):
                    if hasattr(M, f):
                        try: rec[f] = round(float(getattr(M, f)(*( [objects["fitting"]] if f == "collet_pressed" else [objects["fitting"], objects["pipe"]]))), 5)
                        except Exception as e: rec[f] = str(e)
            except Exception as e:
                rec = {"t": round(float(server.t), 3), "error": f"{type(e).__name__}: {e}"}
            _out.write(json.dumps(rec) + "\n"); _out.flush()
            return r
        return _update
    M._update = _wrap()
