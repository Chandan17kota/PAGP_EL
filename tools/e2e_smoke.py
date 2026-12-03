"""Browser smoke test of the whole UI against a running API (python -m tiermind.api.server).

    python tools/e2e_smoke.py [--url http://127.0.0.1:8765] [--shots DIR] [--browser msedge|chromium]

Fails on any page error or console error. Exercises: every page, replay playback, Operation Nightfall's
9 stages, and a live session (start -> step -> Optimize now -> apply a preference).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

PAGES = ["mission", "twin", "parallel", "gpu", "pareto", "performance", "adaptive", "studio", "history", "docs"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8765")
    ap.add_argument("--shots", default=None)
    ap.add_argument("--browser", default="msedge")
    ap.add_argument("--offline", action="store_true",
                    help="replay-only build without the API (replay.bat): skip the live session, expect API OFFLINE")
    a = ap.parse_args()
    shots = Path(a.shots) if a.shots else None
    if shots:
        shots.mkdir(parents=True, exist_ok=True)
    errors: list[str] = []
    with sync_playwright() as p:
        b = p.chromium.launch(channel=a.browser if a.browser != "chromium" else None)
        pg = b.new_page(viewport={"width": 1600, "height": 1000})
        pg.on("pageerror", lambda e: errors.append(f"pageerror: {e}"))

        def on_console(m):
            # offline: the failed /api probes are expected (the app then falls back to the bundled /data)
            if m.type == "error" and not (a.offline and "Failed to load resource" in m.text):
                errors.append(f"console: {m.text}")
        pg.on("console", on_console)

        def shot(name):
            if shots:
                pg.screenshot(path=str(shots / f"{name}.png"))

        pg.goto(a.url + "/#/mission")
        pg.wait_for_selector("text=Virtual data centre", timeout=30000)
        pg.wait_for_selector("text=Operation Nightfall (cpu)", timeout=30000)
        pg.wait_for_timeout(1200)
        if a.offline:
            pg.wait_for_selector("text=/Offline replay/i", timeout=10000)
        shot("01_mission")
        # replay playback: play -> cursor advances
        day0 = pg.locator("text=/Day \\d+/").first.inner_text()
        pg.locator("button[title='Play recorded epochs']").click()
        pg.wait_for_timeout(3600 * 1)
        pg.locator("button[title='Pause']").click()
        day1 = pg.locator("text=/Day \\d+/").first.inner_text()
        print("playback:", day0, "->", day1)
        assert day0 != day1, "playback did not advance"
        for name in PAGES:
            pg.goto(f"{a.url}/#/{name}")
            pg.wait_for_timeout(1500)
            assert pg.locator("main").inner_text().strip(), f"{name} rendered nothing"
            shot(f"page_{name}")
            print("page ok:", name)
        # Pareto at an optimisation epoch; GPU stages
        pg.goto(a.url + "/#/gpu")
        for k, st in enumerate(["Work decomposition", "File-level computation", "Memory architecture", "Parallel reduction", "Back to the CPU"], 2):
            pg.get_by_role("button", name=f"{k}{st}", exact=True).click()
            pg.wait_for_selector(f"text={k}. {st}", timeout=5000)
            pg.wait_for_timeout(400)
        shot("gpu_stage6")
        # Operation Nightfall: 9 stages
        pg.goto(a.url + "/#/mission")
        pg.get_by_role("button", name="Launch Operation Nightfall").click()
        pg.wait_for_selector("text=Operation Nightfall · 1/9")
        for s in range(2, 10):
            pg.get_by_role("button", name="Next", exact=True).click()
            pg.wait_for_selector(f"text=Operation Nightfall · {s}/9", timeout=15000)
            pg.wait_for_timeout(900)
            shot(f"nightfall_{s}")
        print("nightfall: 9 stages ok")
        pg.locator("div.fixed button:has(svg.lucide-x)").first.click()
        if a.offline:
            b.close()
            return finish(errors)
        # live session
        pg.goto(a.url + "/#/mission")
        pg.get_by_role("button", name="Start live simulation").click()
        pg.wait_for_selector("text=/session [0-9a-f]{6}/", timeout=60000)
        pg.locator("button[title*='Advance one epoch']").click()
        pg.wait_for_selector("text=/Day 0/", timeout=120000)
        pg.get_by_role("button", name="Optimize now").click()
        pg.wait_for_selector("text=Decision for day 1", timeout=120000)
        pg.wait_for_selector("text=/candidates · \\d+ feasible/", timeout=180000)
        shot("live_decision")
        pg.locator("button:has-text('Balanced')").first.click()
        pg.wait_for_selector("text=/Day 1/", timeout=120000)
        pg.wait_for_timeout(1500)
        shot("live_after_commit")
        print("live session: start, step, optimise, apply ok")
        b.close()
    finish(errors)


def finish(errors):
    if errors:
        print("\n".join(errors))
        sys.exit(1)
    print("E2E OK: no page or console errors")


if __name__ == "__main__":
    main()
