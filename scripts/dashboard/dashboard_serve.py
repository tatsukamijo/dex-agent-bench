"""Static file server for the run dashboard that answers byte-range requests (python -m http.server does not, and a
browser can then only seek inside the part of a video it has already downloaded).
Also GET /export/<run id>.mp4: the run as one video with transcript and numbers (scripts/dashboard/export_run_video.py), kept in
<folder>/../exports/.
    python3 scripts/dashboard/dashboard_serve.py <folder> [port=8765]"""
import importlib, os, re, sys
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import export_run_video


class Handler(SimpleHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def send_head(self):
        m = re.fullmatch(r"/export/([A-Za-z0-9._-]+)\.mp4", self.path.split("?")[0])
        if m:                                           # the page's "Export video" button: render (or reuse) and send as a download
            return self.send_export(m.group(1))
        path, rng = self.translate_path(self.path), self.headers.get("Range")
        m = re.fullmatch(r"bytes=(\d*)-(\d*)", rng.strip()) if rng else None
        if not m or not os.path.isfile(path) or not (m.group(1) or m.group(2)):
            self.range = None
            return super().send_head()
        size = os.path.getsize(path)
        if m.group(1):
            a, b = int(m.group(1)), min(int(m.group(2)) if m.group(2) else size - 1, size - 1)
        else:
            a, b = max(0, size - int(m.group(2))), size - 1
        if a > b or a >= size:
            self.send_response(416); self.send_header("Content-Range", f"bytes */{size}"); self.send_header("Content-Length", "0"); self.end_headers()
            return None
        f = open(path, "rb"); f.seek(a)
        self.range = (a, b)
        self.send_response(206)
        self.send_header("Content-Type", self.guess_type(path)); self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Range", f"bytes {a}-{b}/{size}"); self.send_header("Content-Length", str(b - a + 1))
        self.send_header("Last-Modified", self.date_time_string(os.path.getmtime(path))); self.end_headers()
        return f

    def send_export(self, rid):
        self.range = None
        dash = Path(self.directory); out = dash.parent / "exports" / f"{rid}.mp4"; src = dash / "run" / f"{rid}.json"
        try:
            if not src.exists():
                raise FileNotFoundError("no such run")
            code = Path(export_run_video.__file__).stat().st_mtime
            if code != getattr(export_run_video, "_loaded_mtime", None):      # the exporter was edited: use the new code without a restart
                importlib.reload(export_run_video); export_run_video._loaded_mtime = code
            if not out.exists() or out.stat().st_mtime < max(src.stat().st_mtime, code):
                export_run_video.export(dash, rid, out)
        except BaseException as e:
            msg = f"Export failed: {e}".encode()
            self.send_response(500); self.send_header("Content-Type", "text/plain; charset=utf-8"); self.send_header("Content-Length", str(len(msg))); self.end_headers()
            self.wfile.write(msg)
            return None
        self.send_response(200); self.send_header("Content-Type", "video/mp4"); self.send_header("Content-Length", str(out.stat().st_size))
        self.send_header("Content-Disposition", f'attachment; filename="{rid}.mp4"'); self.end_headers()
        return open(out, "rb")

    def copyfile(self, src, dst):
        if not getattr(self, "range", None):
            return super().copyfile(src, dst)
        left = self.range[1] - self.range[0] + 1
        while left > 0:
            buf = src.read(min(1 << 16, left))
            if not buf:
                break
            dst.write(buf); left -= len(buf)

    def end_headers(self):
        if not getattr(self, "range", None):
            self.send_header("Accept-Ranges", "bytes")
        self.send_header("Cache-Control", "no-cache")
        super().end_headers()

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    folder, port = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 8765
    ThreadingHTTPServer(("127.0.0.1", port), partial(Handler, directory=folder)).serve_forever()
