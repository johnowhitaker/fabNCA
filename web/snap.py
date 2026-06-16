"""Screenshot the article and report console errors. Usage: python snap.py [outdir]"""
import sys
import threading
import functools
import http.server
import socketserver
from playwright.sync_api import sync_playwright

PORT = 8731
outdir = sys.argv[1] if len(sys.argv) > 1 else "../results/snaps"

import os
os.makedirs(outdir, exist_ok=True)
handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=os.path.dirname(os.path.abspath(__file__)))
httpd = socketserver.TCPServer(("127.0.0.1", PORT), handler)
threading.Thread(target=httpd.serve_forever, daemon=True).start()

errors = []
with sync_playwright() as p:
    b = p.chromium.launch()
    page = b.new_page(viewport={"width": 1280, "height": 900})
    page.on("console", lambda m: errors.append(m.text) if m.type in ("error", "warning") else None)
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.goto(f"http://127.0.0.1:{PORT}/index.html")
    page.wait_for_timeout(2500)
    page.screenshot(path=f"{outdir}/full.png", full_page=True)
    for sel, name in [("#demo-catch", "catch"), ("#demo-pong", "pong"), ("#demo-maze", "maze")]:
        el = page.query_selector(sel)
        if el:
            el.scroll_into_view_if_needed()
            page.wait_for_timeout(3500)  # let the demo run a bit
            el.screenshot(path=f"{outdir}/{name}.png")
    b.close()

print("console errors/warnings:")
for e in errors[:30]:
    print(" -", e)
print("done" if not errors else f"{len(errors)} messages")
