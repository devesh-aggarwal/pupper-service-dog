# /// script
# requires-python = ">=3.9"
# ///
"""Make this Mac's mic Pupper's mic, with a push-to-talk button. Run it on the Mac, before
robot/start.sh on the Pupper:

    uv run mac_mic.py                     # Pupper at pi@pupper5.local
    uv run mac_mic.py pi@192.168.87.23    # or give its address

ffmpeg records the Mac's default input and sends it over SSH to robot/laptop_mic.sh on the
Pupper, which makes it Pupper's default mic ("laptop_mic"), so the app and deaf mode hear
through it. A page opens at http://localhost:8765: hold its button (or the space bar) to talk.
Otherwise Pupper hears silence, so it never hears its own voice come back through the Mac.
"Keep mic open" leaves it on (deaf mode's sounds, the collapse demo's "I'm okay").
Ctrl+C ends it and the Pupper's old default mic comes back. Needs ffmpeg (brew install ffmpeg).
"""
import http.server
import os
import shutil
import subprocess
import sys
import threading
import webbrowser

host = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("PUPPER_HOST", "pi@pupper5.local")
repo = os.environ.get("PUPPER_REPO", "pupper-service-dog")
PORT = 8765
CHUNK = 1920  # 20 ms of 48 kHz mono s16le
if sys.platform != "darwin":
    sys.exit("run this on the Mac (a terminal on your laptop, not an SSH session on the Pupper)")
if not shutil.which("ffmpeg"):
    sys.exit("needs ffmpeg on this Mac: brew install ffmpeg")

talking = threading.Event()  # set: the mic goes through; clear: Pupper hears silence

PAGE = b"""<!doctype html><meta name=viewport content="width=device-width">
<title>Pupper mic</title>
<style>body{font:20px system-ui;background:#111;color:#eee;display:flex;flex-direction:column;
align-items:center;justify-content:center;height:100vh;margin:0;gap:24px;user-select:none}
button{width:320px;height:320px;border-radius:50%;border:0;font:bold 28px system-ui;
background:#333;color:#eee;touch-action:none}button.on{background:#16a34a}</style>
<button id=b>HOLD TO TALK</button>
<div>or hold the space bar</div>
<label><input type=checkbox id=k> keep mic open (deaf mode, collapse demo)</label>
<script>
let on=null, t=null;
function set(v){ clearTimeout(t); if(v===on) return; on=v; fetch(v?'/on':'/off',{method:'POST'});
  b.textContent=v?'LISTENING':'HOLD TO TALK'; b.className=v?'on':''; }
const release=()=>{ if(!k.checked) t=setTimeout(()=>set(false),400); };  // keep the last word
b.onpointerdown=e=>{ b.setPointerCapture(e.pointerId); set(true); };
b.onpointerup=b.onpointercancel=release;
k.onchange=()=>set(k.checked);
onkeydown=e=>{ if(e.code==='Space'){ e.preventDefault(); if(!e.repeat) set(true); } };
onkeyup=e=>{ if(e.code==='Space') release(); };
set(false);
</script>"""


class Page(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/html")
        self.end_headers()
        self.wfile.write(PAGE)

    def do_POST(self):
        (talking.set if self.path == "/on" else talking.clear)()
        print("mic", "ON" if talking.is_set() else "off", flush=True)
        self.send_response(204)
        self.end_headers()

    def log_message(self, *args):
        pass


server = http.server.ThreadingHTTPServer(("127.0.0.1", PORT), Page)
threading.Thread(target=server.serve_forever, daemon=True).start()

print(f"streaming this Mac's mic to {host} (macOS may ask to let your terminal use the mic); Ctrl+C stops")
ssh = subprocess.Popen(["ssh", host, f"bash ~/{repo}/robot/laptop_mic.sh"],
                       stdin=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0)
ready = threading.Event()  # laptop_mic.sh said "ready": the Pupper is reading


def relay_ssh_messages():
    for line in iter(ssh.stderr.readline, b""):
        sys.stderr.write(line.decode(errors="replace"))
        sys.stderr.flush()
        if b"ready" in line:
            ready.set()
    ready.set()  # ssh ended


threading.Thread(target=relay_ssh_messages, daemon=True).start()
ffmpeg = None
silence = bytes(CHUNK)
try:
    # Record only once the Pupper reads. Recording during the password prompt piled up seconds of
    # old audio in the pipes, so the button gated audio from seconds earlier and cut the words out.
    while not ready.wait(0.2):
        pass
    if ssh.poll() is None:
        ffmpeg = subprocess.Popen(["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "avfoundation",
                                   "-i", ":default", "-ac", "1", "-ar", "48000",
                                   # +12 dB: the Mac's mic arrived at about -37 dBFS, too quiet for Gemini's
                                   # speech detection (it missed most commands); the limiter keeps a shout clean
                                   "-af", "volume=12dB,alimiter=limit=0.95", "-f", "s16le",
                                   "-flush_packets", "1", "-"], stdout=subprocess.PIPE, bufsize=0)
        print(f"push-to-talk: http://localhost:{PORT}", flush=True)
        webbrowser.open(f"http://localhost:{PORT}")
        while ssh.poll() is None:
            chunk = ffmpeg.stdout.read(CHUNK)
            if not chunk:
                break
            ssh.stdin.write(chunk if talking.is_set() else silence[:len(chunk)])
except (KeyboardInterrupt, BrokenPipeError):
    pass
finally:
    for p in (ssh, ffmpeg):
        if p:
            p.terminate()
    server.shutdown()
print("mac mic stopped")
