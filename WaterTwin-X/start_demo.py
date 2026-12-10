"""One-click demo launcher: starts the backend, waits until it answers, opens the viewer in your browser.
Usage:  python3 start_demo.py            (uses index_offline.html if you have run make_offline.py, else index.html)
        python3 start_demo.py --no-browser
Stop with Ctrl+C."""
import os, sys, time, subprocess, urllib.request, webbrowser
HERE = os.path.dirname(os.path.abspath(__file__))
_off, _on = os.path.join(HERE, "index_offline.html"), os.path.join(HERE, "index.html")
if os.path.exists(_off) and os.path.getmtime(_off) >= os.path.getmtime(_on):
    page = _off
else:
    page = _on
    if os.path.exists(_off):
        print("Note: index_offline.html is older than index.html, so it was skipped. Run make_offline.py again to refresh it.")
proc = subprocess.Popen([sys.executable, os.path.join(HERE, "server.py")], cwd=HERE)
try:
    for _ in range(60):
        try:
            urllib.request.urlopen("http://localhost:8765/state", timeout=2).read(); break
        except Exception:
            if proc.poll() is not None: sys.exit("The backend stopped while starting. Read the error printed above it; if there is none, port 8765 may already be in use.")
            time.sleep(1)
    else:
        sys.exit("Backend did not start within 60 seconds.")
    print("Backend is up. Viewer: http://localhost:8765/" + os.path.basename(page))
    if "--no-browser" not in sys.argv: webbrowser.open("http://localhost:8765/" + os.path.basename(page))
    print("Demo running. Press Ctrl+C to stop.")
    proc.wait()
except KeyboardInterrupt:
    pass
finally:
    proc.terminate()
