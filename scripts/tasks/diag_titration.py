"""Diagnostic for yam_server.replay on the burette titration task: every 10 ticks write the titration model's scoring
fields (DEXBENCH_DIAG_OUT, one JSON line each)."""
import gc, json, os

_out = open(os.environ["DEXBENCH_DIAG_OUT"], "w")
_F = ("struck", "spilled", "lost", "ran_dry", "flow", "reading", "v_e", "final_pink", "pink", "mixed", "volume", "added", "tilt_deg")
def _find():
    for o in gc.get_objects():
        try:
            if hasattr(o, "struck") and hasattr(o, "ran_dry") and hasattr(o, "reading"): return o
        except Exception:
            pass
_m = [None]; _n = [0]
def _val(v):
    try: return v if isinstance(v, (bool, int, str)) or v is None else round(float(v), 4)
    except Exception: return type(v).__name__
def tick(server):
    _n[0] += 1
    if _n[0] % 10: return
    if _m[0] is None: _m[0] = _find()
    m = _m[0]
    rec = {"t": round(float(server.t), 2)}
    if m is None: rec["error"] = "no titration model found"
    else:
        for f in _F:
            try: rec[f] = _val(getattr(m, f))
            except Exception as e: rec[f] = "ERR " + type(e).__name__
        try: rec["v_e_p"] = _val(m.p.v_e)
        except Exception: pass
    _out.write(json.dumps(rec) + "\n"); _out.flush()
