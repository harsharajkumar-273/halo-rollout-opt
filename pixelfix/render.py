"""Render a page in headless Chromium and extract a layout snapshot of every [data-pf-id] element.

The snapshot is plain JSON so checks (checks.py) are pure Python and unit-testable. The same
snapshot feeds the agent's structured `render` observation (format_observation).

Backends: local Playwright (uses installed Google Chrome via channel="chrome" if PIXELFIX_CHANNEL is
set, else Playwright's Chromium). For a separate browser process or machine, see render_server.py (PIXELFIX_RENDER_URL).
Network is blocked; pages are self-contained.
"""

from __future__ import annotations

import os
import re

from .conditions import Condition

VIEWPORT_HEIGHT = 2000
TIMEOUT_MS = int(os.environ.get("PIXELFIX_TIMEOUT_MS", "10000"))  # generous: CPU contention under parallel evals

SNAPSHOT_JS = r"""
() => {
  const vw = window.innerWidth, vh = window.innerHeight;
  const out = {vw, scrollWidth: document.documentElement.scrollWidth, els: {}};
  const pfid = (n) => { const c = n && n.closest ? n.closest('[data-pf-id]') : null; return c ? c.getAttribute('data-pf-id') : (n && n.tagName ? n.tagName.toLowerCase() : null); };
  for (const el of document.querySelectorAll('[data-pf-id]')) {
    const id = el.getAttribute('data-pf-id');
    const r = el.getBoundingClientRect();
    const cs = getComputedStyle(el);
    let visible = r.width > 0 && r.height > 0;
    if (visible && el.checkVisibility) visible = el.checkVisibility({opacityProperty: true, visibilityProperty: true});
    if (visible && parseFloat(cs.opacity) < 0.05) visible = false;
    const clippedSelf = (cs.overflowX !== 'visible' && el.scrollWidth > el.clientWidth + 1) ||
                        (cs.overflowY !== 'visible' && el.scrollHeight > el.clientHeight + 1);
    let clippedBy = null;
    if (visible) {
      for (let a = el.parentElement; a && a !== document.documentElement; a = a.parentElement) {
        const acs = getComputedStyle(a);
        if (acs.overflowX !== 'visible' || acs.overflowY !== 'visible') {
          const ar = a.getBoundingClientRect();
          if (r.left < ar.left - 1 || r.right > ar.right + 1 || r.top < ar.top - 1 || r.bottom > ar.bottom + 1) { clippedBy = pfid(a); break; }
        }
      }
    }
    let occludedBy = null;
    if (visible) {
      const pts = [[0.5, 0.5], [0.25, 0.5], [0.75, 0.5]];
      for (const [fx, fy] of pts) {
        const x = r.left + r.width * fx, y = r.top + r.height * fy;
        if (x < 0 || y < 0 || x >= vw || y >= vh) continue;
        const hit = document.elementFromPoint(x, y);
        if (hit && hit !== el && !el.contains(hit) && !hit.contains(el)) { occludedBy = pfid(hit); break; }
      }
    }
    out.els[id] = {
      tag: el.tagName.toLowerCase(),
      text: (el.textContent || '').replace(/\s+/g, ' ').trim(),
      x: Math.round(r.left), y: Math.round(r.top), w: Math.round(r.width), h: Math.round(r.height),
      visible, clippedSelf, clippedBy, occludedBy,
      noovl: el.getAttribute('data-pf-noovl'),
    };
  }
  return out;
}
"""

SET_LONG_JS = r"""
(longText) => {
  for (const [id, txt] of Object.entries(longText)) {
    const el = document.querySelector(`[data-pf-id="${id}"]`);
    if (el) el.textContent = txt;
  }
}
"""


def inline_page(files: dict[str, str]) -> str:
    """Inline styles.css into index.html so the page renders from memory with no network."""
    html = files.get("index.html", "")
    css = files.get("styles.css", "")
    link = re.compile(r"<link[^>]*href=[\"']styles\.css[\"'][^>]*>", re.I)
    style = f"<style>\n{css}\n</style>"
    if link.search(html):
        return link.sub(lambda _m: style, html, count=1)
    return html.replace("</head>", style + "\n</head>", 1) if "</head>" in html else style + html


class Renderer:
    """One browser per Renderer; one fresh page per snapshot. Use as a context manager.

    Playwright's sync API refuses to run in a thread that has an asyncio loop (Halo's async rollout
    workers may) or a second sync instance. So the browser lives on a private worker thread and every
    call is marshalled to it: safe from any thread or event loop, renders serialised per Renderer."""

    def __init__(self, reuse_page: bool | None = None, cache_size: int = 4096):
        from collections import OrderedDict
        from concurrent.futures import ThreadPoolExecutor
        # Reusing one page (fresh document per render, see _open) avoids a new browser context per
        # snapshot. PIXELFIX_REUSE_PAGE=0 restores one page per snapshot.
        self._reuse = reuse_page if reuse_page is not None else os.environ.get("PIXELFIX_REUSE_PAGE", "1") != "0"
        self._page = None
        self._errors: list[str] = []
        # Rendering is deterministic for a given (files, condition, long text, toggles), so identical
        # requests (e.g. GRPO rollouts that submit the same CSS) are answered from an LRU cache.
        self._cache: "OrderedDict[str, dict]" = OrderedDict()
        self._cache_size = cache_size
        self.cache_hits = 0
        import threading
        self._cache_lock = threading.Lock()
        self._exec = ThreadPoolExecutor(max_workers=1, thread_name_prefix="pixelfix-browser")
        self._exec.submit(self._start).result()

    def _start(self):
        from playwright.sync_api import sync_playwright  # lazy import: pure-Python modules stay importable
        self._pw = sync_playwright().start()
        channel = os.environ.get("PIXELFIX_CHANNEL")  # e.g. "chrome" to use installed Google Chrome
        self._browser = self._pw.chromium.launch(channel=channel) if channel else self._pw.chromium.launch()

    def _run(self, fn, *args):
        return self._exec.submit(fn, *args).result()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        if getattr(self, "_exec", None) is None:
            return

        def _stop():
            try:
                self._browser.close()
            finally:
                self._pw.stop()
        try:
            self._run(_stop)
        finally:
            self._exec.shutdown(wait=True)
            self._exec = None

    def _new_page(self, width: int):
        page = self._browser.new_page(viewport={"width": width, "height": VIEWPORT_HEIGHT})
        page.set_default_timeout(TIMEOUT_MS)
        page.on("pageerror", lambda e: self._errors.append(f"pageerror: {e}"))
        page.on("console", lambda m: self._errors.append(f"console.error: {m.text}") if m.type == "error" else None)
        page.route("**/*", lambda route: route.abort())
        return page

    def _open(self, files, cond, long_text, toggles, attempts: int = 3):
        """Open the page for one render. A browser timeout (e.g. CPU contention) is infrastructure, not a
        property of the page: drop the page and retry on a fresh one instead of crashing the run."""
        for i in range(attempts):
            try:
                return self._open_once(files, cond, long_text, toggles)
            except Exception:
                if self._page is not None:
                    try:
                        self._page.close()
                    except Exception:
                        pass
                    self._page = None
                if i == attempts - 1:
                    raise

    def _open_once(self, files: dict[str, str], cond: Condition, long_text: dict[str, str] | None,
                   toggles: list[str] | tuple[str, ...]):
        if self._reuse and self._page is not None and not self._page.is_closed():
            page = self._page
            # about:blank first: a new document AND a new JS global, so no script state, listeners or
            # timers from the previous render survive (set_content alone keeps the window object).
            page.goto("about:blank")
            page.set_viewport_size({"width": cond.width, "height": VIEWPORT_HEIGHT})
        else:
            page = self._new_page(cond.width)
            if self._reuse:
                self._page = page
        self._errors = errors = []
        page.set_content(inline_page(files), wait_until="load")
        if cond.content == "long" and long_text:
            page.evaluate(SET_LONG_JS, long_text)
        if cond.state == "expanded":
            for t in toggles:
                try:
                    page.click(f'[data-pf-id="{t}"]', timeout=1000)
                except Exception as e:  # missing / unclickable toggle is a behaviour failure, recorded
                    errors.append(f"toggle {t}: {type(e).__name__}")
        page.wait_for_timeout(30)
        return page, errors

    def _release(self, page):
        if not self._reuse or page is not self._page:
            page.close()

    def _discard(self, page):
        """A render that crashed may leave the page in a bad state: start the next one fresh."""
        if page is self._page:
            self._page = None
            page.close()

    def snapshot(self, files: dict[str, str], cond: Condition, long_text: dict[str, str] | None = None,
                 toggles: list[str] | tuple[str, ...] = ()) -> dict:
        import copy
        import hashlib
        import json as _json
        key = hashlib.sha256(_json.dumps([files, cond.key, long_text or {}, list(toggles or ())],
                                         sort_keys=True).encode()).hexdigest()
        with self._cache_lock:
            hit = self._cache.get(key)
            if hit is not None:
                self._cache.move_to_end(key)
                self.cache_hits += 1
                return copy.deepcopy(hit)
        snap = self._run(self._snapshot, files, cond, long_text, toggles)
        if "crash" not in snap and self._cache_size > 0:
            with self._cache_lock:
                self._cache[key] = copy.deepcopy(snap)
                if len(self._cache) > self._cache_size:
                    self._cache.popitem(last=False)
        return snap

    def _snapshot(self, files, cond, long_text, toggles) -> dict:
        page, errors = self._open(files, cond, long_text, toggles)
        try:
            snap = page.evaluate(SNAPSHOT_JS)
        except Exception as e:
            snap = {"vw": cond.width, "scrollWidth": 0, "els": {}, "crash": f"{type(e).__name__}: {e}"[:300]}
            self._discard(page)
        finally:
            self._release(page)
        snap["errors"] = errors
        snap["condition"] = cond.key
        return snap

    def screenshot(self, files: dict[str, str], cond: Condition, long_text: dict[str, str] | None = None,
                   toggles: list[str] | tuple[str, ...] = ()) -> bytes:
        """PNG for the inference-only screenshot study and the trajectory viewer."""
        return self._run(self._screenshot, files, cond, long_text, toggles)

    def _screenshot(self, files, cond, long_text, toggles) -> bytes:
        page, _ = self._open(files, cond, long_text, toggles)
        try:
            w, h = page.evaluate("() => [document.documentElement.scrollWidth, document.documentElement.scrollHeight]")
            # include any horizontal overflow (that IS the bug), crop the empty space below the content
            clip = {"x": 0, "y": 0, "width": min(max(w, cond.width), 2 * cond.width), "height": max(1, min(h, VIEWPORT_HEIGHT))}
            return page.screenshot(clip=clip, full_page=True)
        finally:
            self._release(page)


def format_observation(snap: dict) -> str:
    """Structured layout evidence for the agent: boxes, visibility, clipping, occlusion, overflow, errors."""
    vw, sw = snap.get("vw", 0), snap.get("scrollWidth", 0)
    lines = [f"Rendered at width {vw}px ({snap.get('condition', '')}).",
             f"page scrollWidth={sw}px" + (f"  <-- wider than the {vw}px viewport (horizontal scroll)" if sw > vw + 1 else "")]
    if snap.get("crash"):
        lines.append(f"render crashed: {snap['crash']}")
    for eid, e in snap.get("els", {}).items():
        notes = []
        if not e["visible"]:
            notes.append("NOT VISIBLE")
        else:
            if e["x"] < -1 or e["x"] + e["w"] > vw + 1:
                notes.append(f"extends outside viewport (x {e['x']}..{e['x'] + e['w']})")
            if e["clippedSelf"]:
                notes.append("content overflows its own box")
            if e["clippedBy"]:
                notes.append(f"clipped by {e['clippedBy']}")
            if e["occludedBy"]:
                notes.append(f"covered by {e['occludedBy']}")
        text = e["text"][:60] + ("..." if len(e["text"]) > 60 else "")
        lines.append(f"[{eid}] <{e['tag']}> \"{text}\" box=({e['x']},{e['y']},{e['w']}x{e['h']})"
                     + (" ; " + "; ".join(notes) if notes else ""))
    errs = snap.get("errors") or []
    lines.append("console errors: " + ("; ".join(errs[:5]) if errs else "none"))
    return "\n".join(lines)
