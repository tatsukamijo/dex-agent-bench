"""Diagnostic for yam_server.replay on carry-a-stack-of-three-boxes-as-one-with-both-arms: after every scoring step write
what the task's scorer looked at (DEXBENCH_DIAG_OUT, one JSON line per step): the tilt of each box, the gap and the
horizontal offset of each upper box against the one below, and the scorer's history flags."""
import gc, json, os, sys, types

mods = [m for m in list(sys.modules.values()) if isinstance(m, types.ModuleType) and isinstance(getattr(m, "__dict__", {}).get("_HISTORY"), dict) and "_broken_now" in m.__dict__]
mods = mods or [o for o in gc.get_objects() if isinstance(o, types.ModuleType) and isinstance(getattr(o, "__dict__", {}).get("_HISTORY"), dict) and "_broken_now" in o.__dict__]
print(f"[diag] scorer modules found: {[getattr(m, '__name__', '?') for m in mods]}", flush=True)
_out = open(os.environ["DEXBENCH_DIAG_OUT"], "w")
_out.write(json.dumps({"history_at_install": {k: bool(v) for k, v in mods[0]._HISTORY.items() if k != "prev"} if mods else None}) + "\n"); _out.flush()
for M in mods:
    def _wrap(M=M, orig=M._update):
        def _update(objects):
            orig(objects)
            try:
                rec = {"t": round(float(server.t), 3), "broken": bool(M._HISTORY["broken"]), "lifted": bool(M._HISTORY["lifted"]), "broken_now": bool(M._broken_now(objects)),
                       "tilt_deg": {n: round(float(M._tilt_deg(objects[n])), 2) for n in M.ORDER},
                       "gap_mm": {u: round(1000 * float(M._gap(objects, u, l)), 2) for u, l in M._pairs()},
                       "offset_mm": {u: round(1000 * float(M._offset(objects, u, l)), 2) for u, l in M._pairs()},
                       "bottom_lowest_mm_above_table": round(1000 * (float(M._lowest(objects, "bottom_box")) - M.TOP), 2),
                       "bottom_xy": [round(float(x), 4) for x in objects["bottom_box"].pos[:2]],
                       "resting": {n: bool(objects[n].resting()) for n in M.ORDER}, "tier": None}
            except Exception as e:
                rec = {"t": round(float(server.t), 3), "error": f"{type(e).__name__}: {e}"}
            _out.write(json.dumps(rec) + "\n"); _out.flush()
        return _update
    M._update = _wrap()
