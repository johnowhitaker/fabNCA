"""Drive the demos with synthetic mouse input and verify they respond."""
import functools
import http.server
import os
import socketserver
import threading

from playwright.sync_api import sync_playwright

PORT = 8732
OUT = "../results/snaps_interact"
os.makedirs(OUT, exist_ok=True)
handler = functools.partial(http.server.SimpleHTTPRequestHandler,
                            directory=os.path.dirname(os.path.abspath(__file__)))
httpd = socketserver.TCPServer(("127.0.0.1", PORT), handler)
threading.Thread(target=httpd.serve_forever, daemon=True).start()

with sync_playwright() as p:
    b = p.chromium.launch()
    page = b.new_page(viewport={"width": 1280, "height": 900})
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.goto(f"http://127.0.0.1:{PORT}/index.html")
    page.wait_for_timeout(1500)

    # --- maze: draw a wall blob, move goal, drop agents, zap ---
    maze = page.locator("#maze-game")
    maze.scroll_into_view_if_needed()
    page.wait_for_timeout(2500)
    box = maze.bounding_box()

    def maze_xy(fx, fy):
        return box["x"] + box["width"] * fx, box["y"] + box["height"] * fy

    # draw walls across a corridor region
    page.check("input[name=maze-tool][value=erase]")
    x0, y0 = maze_xy(0.3, 0.3)
    x1, y1 = maze_xy(0.7, 0.3)
    page.mouse.move(x0, y0)
    page.mouse.down()
    for i in range(20):
        page.mouse.move(x0 + (x1 - x0) * i / 19, y0)
    page.mouse.up()
    # move goal
    page.check("input[name=maze-tool][value=goal]")
    gx, gy = maze_xy(0.5, 0.28)
    page.mouse.click(gx, gy)
    # drop agents
    page.check("input[name=maze-tool][value=agent]")
    for fx, fy in [(0.1, 0.9), (0.9, 0.85), (0.08, 0.1)]:
        ax, ay = maze_xy(fx, fy)
        page.mouse.click(ax, ay)
    page.wait_for_timeout(4000)
    page.locator("#demo-maze").screenshot(path=f"{OUT}/maze_after_edit.png")
    steps_text = page.locator("#maze-stepcount").inner_text()

    # --- catch: drag the ball ---
    catch = page.locator("#catch-game")
    catch.scroll_into_view_if_needed()
    page.wait_for_timeout(1500)
    cb = catch.bounding_box()
    page.mouse.move(cb["x"] + cb["width"] * 0.2, cb["y"] + cb["height"] * 0.4)
    page.mouse.down()
    page.mouse.move(cb["x"] + cb["width"] * 0.85, cb["y"] + cb["height"] * 0.4, steps=15)
    page.mouse.up()
    page.wait_for_timeout(800)
    page.locator("#demo-catch").screenshot(path=f"{OUT}/catch_after_drag.png")

    # --- pong: hover to take the paddle, change sliders ---
    pong = page.locator("#pong-game")
    pong.scroll_into_view_if_needed()
    pb = pong.bounding_box()
    page.mouse.move(pb["x"] + 30, pb["y"] + pb["height"] * 0.3)
    page.wait_for_timeout(1200)
    page.locator("#pong-steps").fill("1")
    page.wait_for_timeout(2500)
    page.locator("#demo-pong").screenshot(path=f"{OUT}/pong_steps1.png")
    s1 = page.locator("#pong-score").inner_text()
    page.locator("#pong-steps").fill("4")
    page.wait_for_timeout(2500)
    s4 = page.locator("#pong-score").inner_text()

    print("maze:", steps_text)
    print("pong score after steps=1 spell:", s1)
    print("pong score after steps=4 spell:", s4)
    print("page errors:", errors if errors else "none")
    b.close()
