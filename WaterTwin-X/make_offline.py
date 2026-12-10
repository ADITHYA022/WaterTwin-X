"""Run ONCE on a computer with internet. Downloads Three.js into ./vendor and writes index_offline.html,
so the demo works with no internet (e.g. a college hall with bad Wi-Fi). start_demo.py then prefers it.
Usage: python3 make_offline.py"""
import os, sys, urllib.request
HERE = os.path.dirname(os.path.abspath(__file__))
BASE = "https://cdn.jsdelivr.net/npm/three@0.160.0/"
FILES = {"three.module.js": BASE + "build/three.module.js", "OrbitControls.js": BASE + "examples/jsm/controls/OrbitControls.js"}
os.makedirs(os.path.join(HERE, "vendor"), exist_ok=True)
for name, url in FILES.items():
    dest = os.path.join(HERE, "vendor", name)
    try:
        data = urllib.request.urlopen(url, timeout=30).read()
    except Exception as e:
        sys.exit(f"Could not download {url}: {e}\nCheck your internet connection and run this again.")
    if len(data) < 1000: sys.exit(f"{name} looks wrong ({len(data)} bytes); not writing it.")
    open(dest, "wb").write(data); print("saved", dest, f"({len(data)//1024} KB)")
html = open(os.path.join(HERE, "index.html"), encoding="utf-8").read()
old_map = html[html.index('<script type="importmap">'): html.index("</script>", html.index('<script type="importmap">')) + len("</script>")]
new_map = '<script type="importmap">\n{ "imports": { "three": "./vendor/three.module.js", "three/addons/controls/OrbitControls.js": "./vendor/OrbitControls.js" } }\n</script>'
open(os.path.join(HERE, "index_offline.html"), "w", encoding="utf-8").write(html.replace(old_map, new_map))
print("Wrote index_offline.html. Now run: python3 start_demo.py  (it opens http://localhost:8765/index_offline.html)")
