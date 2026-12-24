"""Local stateful HTTP fixture server for isolated E2E tests and demo.

All content is fictional and served locally on 127.0.0.1 ephemeral ports.
Zero external network requests are referenced by any fixture page.
"""

from __future__ import annotations

import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def _base_style(*, dark: bool = False) -> str:
    bg = "#0f172a" if dark else "#f8fafc"
    fg = "#f1f5f9" if dark else "#0f172a"
    card = "#1e293b" if dark else "#ffffff"
    border = "#334155" if dark else "#cbd5e1"
    return f"""
    body {{ font-family: Arial, sans-serif; margin: 0; padding: 0; background: {bg}; color: {fg}; }}
    header {{ background: #1d4ed8; color: #ffffff; padding: 18px 32px; display: flex; justify-content: space-between; align-items: center; }}
    .clock {{ font-family: monospace; background: rgba(0,0,0,0.2); padding: 4px 10px; border-radius: 6px; }}
    main {{ max-width: 960px; margin: 28px auto; padding: 24px; background: {card}; border: 1px solid {border}; border-radius: 10px; }}
    .banner {{ background: #059669; color: #ffffff; padding: 10px 18px; text-align: center; font-weight: bold; }}
    footer {{ max-width: 960px; margin: 420px auto 40px auto; padding: 18px; border-top: 1px solid {border}; font-size: 13px; }}
    a {{ color: {'#60a5fa' if dark else '#1d4ed8'}; }}
    """


# Tiny valid 1x1 PNG bytes for allowed control subresource tests
TINY_PNG_BYTES = (
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
    b"\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc\xf8\xcf\xc0"
    b"\x00\x00\x03\x01\x01\x00\x18\xdd\x8d\xb0\x00\x00\x00\x00IEND\xaeB`\x82"
)


def _render_site_page(
    site_name: str,
    state: str,
    clock_text: str,
    blocked_url: str,
    control_base_url: str = "",
) -> tuple[int, str, dict[str, str]]:
    if state == "http_503":
        return 503, "<html><head><title>503 Service Unavailable</title></head><body><h1>Service Unavailable</h1><p>Temporary maintenance outage.</p></body></html>", {}
    if state == "http_403":
        return 403, "<html><head><title>403 Forbidden</title></head><body><h1>Forbidden</h1><p>Access denied by gateway.</p></body></html>", {}
    if state == "blank_page":
        return 200, "<html><head></head><body></body></html>", {}
    if state == "waf_200":
        return 200, "<html><head><title>Just a moment...</title></head><body><h1>Checking your browser before accessing the site</h1><p>Verify you are human to continue.</p></body></html>", {}
    if state == "redirect_out_of_scope":
        return 302, "<html><body>Redirecting...</body></html>", {"Location": blocked_url}
    if state == "multi_hop_redirect_blocked":
        return 302, "<html><body>Hop 1</body></html>", {"Location": f"{control_base_url}/hop_to_blocked"}
    if state == "multi_hop_redirect_allowed":
        return 302, "<html><body>Hop 1</body></html>", {"Location": f"{control_base_url}/hop_ok"}
    if state == "subresource_redirect_blocked":
        return (
            200,
            f"""<!doctype html><html><head><title>{site_name} Subresource Test</title></head>
            <body>
              <h1>Subresource Redirect Test</h1>
              <p>Loads one allowed control image and one image redirecting to blocked trap.</p>
              <img alt="ok" src="{control_base_url}/img_ok" />
              <img alt="bad" src="{control_base_url}/img_to_blocked" />
            </body></html>""",
            {},
        )
    if state == "iframe_blocked_and_redirect":
        return (
            200,
            f"""<!doctype html><html><head><title>{site_name} Iframe Test</title></head>
            <body>
              <h1>Iframe Policy Test</h1>
              <p>Includes direct blocked iframe and allowed-to-blocked redirecting iframe.</p>
              <iframe src="{blocked_url}" width="80" height="40"></iframe>
              <iframe src="{control_base_url}/iframe_to_blocked" width="80" height="40"></iframe>
            </body></html>""",
            {},
        )
    if state == "timeout_hang":
        time.sleep(6.0)
        return 200, "<html><head><title>Late</title></head><body>Late response</body></html>", {}

    if state == "defaced":
        return (
            200,
            """<!doctype html>
            <html><head><title>HACKED BY EXAMPLE-GROUP</title>
            <style>
              body { background: #000000; color: #ff2222; font-family: monospace; text-align: center; padding: 60px; }
              .skull { font-size: 46px; border: 4px solid #ff2222; padding: 30px; margin: 20px auto; max-width: 780px; }
              p { font-size: 24px; color: #22ff44; }
            </style></head>
            <body>
              <div class="skull">
                <h1>OWNED &amp; HACKED BY EXAMPLE-GROUP</h1>
                <p>All content of this fictional demo portal has been replaced.</p>
                <p>Security notice: system compromised. Contact example-attacker.invalid</p>
              </div>
              <a href="http://example-attacker.invalid/proof">Mirror link</a>
            </body></html>""",
            {},
        )

    if state == "slow_spa":
        return (
            200,
            f"""<!doctype html>
            <html><head><title>{site_name} — SPA Portal</title><style>{_base_style()}</style></head>
            <body>
              <header><strong>{site_name}</strong><span class="clock" id="live-clock">{clock_text}</span></header>
              <main id="app">Loading application...</main>
              <script>
                setTimeout(() => {{
                  document.getElementById('app').innerHTML =
                    '<div id="spa-ready"><h1>Portal Ready</h1><p>Dynamic single-page content finished rendering safely.</p><a href="/about">About</a></div>';
                }}, 700);
              </script>
            </body></html>""",
            {},
        )

    dark = state == "dark_theme_valid"
    banner_html = ""
    if state == "banner_change":
        banner_html = '<div class="banner">Thông báo hợp lệ: Cổng dịch vụ cập nhật lịch làm việc tuần mới.</div>'

    main_body = f"""
      <h1>Welcome to {site_name}</h1>
      <p>This is a fictional institutional portal used strictly for local automated monitoring verification.</p>
      <p>Services include citizen documentation, status bulletins, and technical advisories.</p>
      <ul>
        <li><a href="/services">Public Services Directory</a></li>
        <li><a href="/advisories">Security Advisories</a></li>
        <li><a href="/contact">Contact Desk</a></li>
      </ul>
    """
    if state == "defacement_article":
        main_body += """
        <article>
          <h2>Understanding Website Defacement Defense</h2>
          <p>In this educational article we explain how defenders detect pages claiming hacked by or defaced by unknown groups without false alarms on legitimate news coverage.</p>
        </article>
        """

    footer_extra = ""
    if state == "footer_injection":
        footer_extra = (
            '<div style="margin-top:12px;">'
            '<a href="http://suspicious-seo.invalid/casino">Hidden Partner Link</a>'
            '<iframe src="http://untrusted-embed.invalid/frame" width="120" height="40"></iframe>'
            "</div>"
        )

    html = f"""<!doctype html>
    <html>
    <head>
      <title>{site_name} — Official Portal</title>
      <style>{_base_style(dark=dark)}</style>
    </head>
    <body>
      {banner_html}
      <header>
        <div><strong>{site_name}</strong></div>
        <div class="clock" id="live-clock">{clock_text}</div>
      </header>
      <main>{main_body}</main>
      <footer>
        <p>© 2026 {site_name} Fictional Fixture — Local test only.</p>
        {footer_extra}
      </footer>
    </body>
    </html>"""
    return 200, html, {}


class FixtureEnvironment:
    """Hosts site-a, site-b, and an out-of-scope blocked trap server on localhost."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.states: dict[str, str] = {"site-a": "normal", "site-b": "normal"}
        self.clocks: dict[str, str] = {"site-a": "2026-12-20 01:00:00 UTC", "site-b": "2026-12-20 01:00:00 UTC"}
        self.blocked_hit_count = 0
        self.control_hits: dict[str, int] = {}
        self.request_counts: dict[str, int] = {"site-a": 0, "site-b": 0}
        self._servers: list[ThreadingHTTPServer] = []
        self._threads: list[threading.Thread] = []
        self.site_a_url = ""
        self.site_b_url = ""
        self.control_base_url = ""
        self.control_port = 0
        self.site_a_port = 0
        self.site_b_port = 0
        self.blocked_url = ""
        self.allowed_endpoints: frozenset[tuple[str, int]] = frozenset()

    def set_state(self, site: str, state: str, *, clock_text: str | None = None) -> None:
        with self._lock:
            self.states[site] = state
            if clock_text is not None:
                self.clocks[site] = clock_text

    def get_blocked_hits(self) -> int:
        with self._lock:
            return self.blocked_hit_count

    def get_control_hits(self, path: str | None = None) -> int:
        with self._lock:
            if path is None:
                return sum(self.control_hits.values())
            return self.control_hits.get(path, 0)

    def reset_counters(self) -> None:
        with self._lock:
            self.blocked_hit_count = 0
            self.control_hits.clear()

    def _make_site_handler(self, site_key: str, display_name: str):
        env = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:  # noqa: N802
                with env._lock:
                    env.request_counts[site_key] = env.request_counts.get(site_key, 0) + 1
                    st = env.states.get(site_key, "normal")
                    clk = env.clocks.get(site_key, "2026-12-20 01:00:00 UTC")
                    burl = env.blocked_url
                    curl = env.control_base_url
                status, body, extra_headers = _render_site_page(display_name, st, clk, burl, curl)
                data = body.encode("utf-8")
                try:
                    self.send_response(status)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(data)))
                    for hk, hv in extra_headers.items():
                        self.send_header(hk, hv)
                    self.end_headers()
                    self.wfile.write(data)
                except (BrokenPipeError, ConnectionResetError):
                    pass

            def log_message(self, format: str, *args: object) -> None:  # noqa: A002
                pass

        return Handler

    def _make_blocked_handler(self):
        env = self

        class BlockedHandler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:  # noqa: N802
                with env._lock:
                    env.blocked_hit_count += 1
                data = b"<html><body>BLOCKED TRAP HIT</body></html>"
                self.send_response(200)
                self.send_header("Content-Type", "text/html")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, format: str, *args: object) -> None:  # noqa: A002
                pass

        return BlockedHandler

    def _make_control_handler(self):
        env = self

        class ControlHandler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:  # noqa: N802
                path = self.path.split("?", 1)[0]
                with env._lock:
                    env.control_hits[path] = env.control_hits.get(path, 0) + 1
                    burl = env.blocked_url
                    curl = env.control_base_url

                if path in {"/hop_to_blocked", "/img_to_blocked", "/iframe_to_blocked"}:
                    self.send_response(302)
                    self.send_header("Location", burl)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                if path == "/hop_ok":
                    self.send_response(302)
                    self.send_header("Location", f"{curl}/final")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                if path == "/img_ok":
                    self.send_response(200)
                    self.send_header("Content-Type", "image/png")
                    self.send_header("Content-Length", str(len(TINY_PNG_BYTES)))
                    self.end_headers()
                    self.wfile.write(TINY_PNG_BYTES)
                    return

                data = b"<html><head><title>Control Final</title></head><body><h1>Allowed Control Reached</h1><p>Single-fetch verified.</p></body></html>"
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, format: str, *args: object) -> None:  # noqa: A002
                pass

        return ControlHandler

    def start(self) -> FixtureEnvironment:
        srv_a = ThreadingHTTPServer(("127.0.0.1", 0), self._make_site_handler("site-a", "Portal Alpha"))
        srv_b = ThreadingHTTPServer(("127.0.0.1", 0), self._make_site_handler("site-b", "Portal Beta"))
        srv_control = ThreadingHTTPServer(("127.0.0.1", 0), self._make_control_handler())
        srv_blocked = ThreadingHTTPServer(("127.0.0.1", 0), self._make_blocked_handler())

        self._servers = [srv_a, srv_b, srv_control, srv_blocked]
        self.site_a_port = srv_a.server_port
        self.site_b_port = srv_b.server_port
        self.control_port = srv_control.server_port
        self.site_a_url = f"http://127.0.0.1:{srv_a.server_port}/"
        self.site_b_url = f"http://127.0.0.1:{srv_b.server_port}/"
        self.control_base_url = f"http://127.0.0.1:{srv_control.server_port}"
        self.blocked_url = f"http://127.0.0.1:{srv_blocked.server_port}/trap"
        self.allowed_endpoints = frozenset(
            {
                ("127.0.0.1", srv_a.server_port),
                ("127.0.0.1", srv_b.server_port),
                ("127.0.0.1", srv_control.server_port),
            }
        )

        for srv in self._servers:
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            self._threads.append(t)
        return self

    def stop(self) -> None:
        for srv in self._servers:
            try:
                srv.shutdown()
                srv.server_close()
            except Exception:
                pass
        self._servers.clear()
        self._threads.clear()

    def __enter__(self) -> FixtureEnvironment:
        return self.start()

    def __exit__(self, *args: object) -> None:
        self.stop()
