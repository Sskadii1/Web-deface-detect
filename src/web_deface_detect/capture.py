"""Playwright Chromium capture engine with strict sandbox, TLS, and network policy."""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from playwright.sync_api import Error as PlaywrightError
from playwright.sync_api import TimeoutError as PlaywrightTimeoutError
from playwright.sync_api import sync_playwright

from .compare import PageSnapshot, Rect, extract_dom_signature, is_external_url
from .config import PolicyConfig, RenderConfig, TargetConfig
from .detectors.dom_pqgram import extract_dom_pqgrams
from .detectors.supply_chain import extract_security_headers, extract_supply_chain_artifacts
from .evidence import atomic_write_bytes, random_evidence_path
from .network_policy import (
    NetworkPolicyError,
    TestNetworkAllowance,
    redact_url,
    validate_url_policy,
)

WAF_CHALLENGE_MARKERS = (
    "checking your browser before accessing",
    "cf-browser-verification",
    "attention required! | cloudflare",
    "just a moment...",
    "ddos-guard",
    "verify you are human",
    "enable javascript and cookies to continue",
)


@dataclass(frozen=True)
class CaptureResult:
    capture_status: str  # OK | TIMEOUT | TLS_ERROR | NETWORK_ERROR | POLICY_BLOCKED | HTTP_403 | HTTP_4XX | HTTP_5XX | BLANK_PAGE | WAF_CHALLENGE
    reason_codes: list[str]
    final_url_redacted: str
    http_status: int | None
    redirect_chain_redacted: list[str]
    duration_ms: int
    viewport_path: str | None = None
    full_page_path: str | None = None
    content_sha256: str = ""
    snapshot: PageSnapshot | None = None
    blocked_requests: list[dict[str, str]] = field(default_factory=list)
    error_detail: str | None = None


def _build_allowed_hosts(target: TargetConfig, policy: PolicyConfig) -> set[str]:
    from urllib.parse import urlsplit

    target_host = (urlsplit(target.url).hostname or "").lower()
    hosts = {target_host} if target_host else set()
    hosts.update(h.lower() for h in target.allowed_hosts)
    hosts.update(h.lower() for h in policy.allow_subresource_hosts)
    hosts.update(h.lower() for h in policy.allow_iframe_hosts)
    return hosts


def _classify_http_and_content(
    http_status: int | None,
    title: str,
    visible_text: str,
    html_text: str,
) -> tuple[str, list[str]]:
    if http_status is None:
        return "NETWORK_ERROR", ["NO_HTTP_RESPONSE"]
    if http_status == 403:
        return "HTTP_403", ["HTTP_STATUS_403"]
    if 500 <= http_status <= 599:
        return "HTTP_5XX", [f"HTTP_STATUS_{http_status}"]
    if 400 <= http_status <= 499:
        return "HTTP_4XX", [f"HTTP_STATUS_{http_status}"]

    lower_blob = f"{title}\n{visible_text}\n{html_text[:4000]}".lower()
    for marker in WAF_CHALLENGE_MARKERS:
        if marker in lower_blob:
            return "WAF_CHALLENGE", ["WAF_OR_CHALLENGE_PAGE_200"]

    if len(visible_text.strip()) < 5 and len(title.strip()) == 0:
        return "BLANK_PAGE", ["BLANK_OR_UNRENDERED_PAGE"]

    return "OK", ["CAPTURE_OK"]


def _classify_playwright_error(exc: Exception) -> tuple[str, list[str]]:
    msg = str(exc).lower()
    if "cert" in msg or "ssl" in msg or "tls" in msg or "err_cert" in msg:
        return "TLS_ERROR", ["TLS_VERIFICATION_FAILED"]
    if "timeout" in msg or isinstance(exc, PlaywrightTimeoutError):
        return "TIMEOUT", ["CAPTURE_TIMEOUT"]
    return "NETWORK_ERROR", ["NAVIGATION_FAILED"]


def capture_target(
    *,
    target: TargetConfig,
    render: RenderConfig,
    policy: PolicyConfig,
    evidence_dir: str | Path,
    test_allowance: TestNetworkAllowance | None = None,
) -> CaptureResult:
    """Capture a single target in an isolated, sandboxed Playwright Chromium context."""
    start = time.monotonic()
    allowed_hosts = _build_allowed_hosts(target, policy)
    blocked_requests: list[dict[str, str]] = []
    redirect_chain: list[str] = []
    policy_violation_code: str | None = None
    request_count = 0

    # Pre-validate initial URL before launching browser.
    try:
        initial_parsed = validate_url_policy(
            target.url,
            allowed_hosts=allowed_hosts,
            block_private_ips=policy.block_private_ips,
            test_allowance=test_allowance,
            require_scope=True,
            resolve_dns=True,
        )
    except NetworkPolicyError as exc:
        dur = int((time.monotonic() - start) * 1000)
        return CaptureResult(
            capture_status="POLICY_BLOCKED",
            reason_codes=[exc.reason_code],
            final_url_redacted=redact_url(target.url),
            http_status=None,
            redirect_chain_redacted=[],
            duration_ms=dur,
            blocked_requests=[{"url": redact_url(target.url), "reason": exc.reason_code}],
            error_detail=str(exc),
        )

    browser = None
    context = None
    page = None
    try:
        with sync_playwright() as p:
            launch_kwargs: dict[str, Any] = {
                "headless": True,
                "chromium_sandbox": policy.chromium_sandbox,
            }
            browser = p.chromium.launch(**launch_kwargs)
            ctx_kwargs: dict[str, Any] = {
                "viewport": {
                    "width": render.viewport_width,
                    "height": render.viewport_height,
                },
                "locale": render.locale,
                "timezone_id": render.timezone_id,
                "device_scale_factor": render.device_scale_factor,
                "color_scheme": render.color_scheme,
                "accept_downloads": False,
                "ignore_https_errors": policy.ignore_https_errors,
                "java_script_enabled": True,
            }
            if render.user_agent:
                ctx_kwargs["user_agent"] = render.user_agent

            context = browser.new_context(**ctx_kwargs)
            context.set_default_timeout(render.timeout_ms)

            def route_handler(route: Any) -> None:
                nonlocal request_count, policy_violation_code
                from urllib.parse import urljoin

                req = route.request
                req_url = req.url
                request_count += 1
                if request_count > policy.max_requests_per_scan:
                    blocked_requests.append(
                        {"url": redact_url(req_url), "reason": "MAX_REQUESTS_EXCEEDED"}
                    )
                    route.abort("blockedbyclient")
                    return

                # Allow safe inline data/blob URLs for local CSS/fonts only if not navigation
                if req.resource_type in {"image", "font", "stylesheet"} and req_url.startswith(
                    ("data:", "blob:")
                ):
                    route.continue_()
                    return

                is_main_nav = req.is_navigation_request() and req.frame == page.main_frame if page else False
                if is_main_nav and req_url != target.url:
                    redirect_chain.append(redact_url(req_url))
                    if len(redirect_chain) > policy.max_redirects:
                        policy_violation_code = "MAX_REDIRECTS_EXCEEDED"
                        blocked_requests.append(
                            {"url": redact_url(req_url), "reason": policy_violation_code}
                        )
                        route.abort("blockedbyclient")
                        return

                scope_hosts = allowed_hosts
                if req.resource_type == "document" and req.frame != (page.main_frame if page else None):
                    scope_hosts = {initial_parsed.host, *policy.allow_iframe_hosts}

                try:
                    validate_url_policy(
                        req_url,
                        allowed_hosts=scope_hosts,
                        block_private_ips=policy.block_private_ips,
                        test_allowance=test_allowance,
                        require_scope=True,
                        resolve_dns=True,
                    )
                except NetworkPolicyError as exc:
                    reason = (
                        "OUT_OF_SCOPE_REDIRECT"
                        if is_main_nav and exc.reason_code == "OUT_OF_SCOPE_HOST"
                        else exc.reason_code
                    )
                    if is_main_nav:
                        policy_violation_code = reason
                    blocked_requests.append({"url": redact_url(req_url), "reason": reason})
                    route.abort("blockedbyclient")
                    return

                # Fetch every HTTP(S) request (main nav, iframes, and subresources) with
                # max_redirects=0 and follow allowed 3xx hops manually so EVERY hop is
                # validated BEFORE connecting and NO URL is double-fetched.
                current_url = req_url
                hops = 0
                try:
                    api_resp = route.fetch(max_redirects=0)
                except Exception as exc:
                    try:
                        if is_main_nav and _classify_playwright_error(exc)[0] == "TIMEOUT":
                            route.abort("timedout")
                        else:
                            route.abort("failed")
                    except Exception:
                        pass
                    return

                while api_resp.status in {301, 302, 303, 307, 308}:
                    loc = api_resp.headers.get("location") or api_resp.headers.get("Location")
                    if not loc:
                        break
                    hops += 1
                    next_url = urljoin(current_url, loc)
                    if is_main_nav:
                        redirect_chain.append(redact_url(next_url))
                    if hops > policy.max_redirects or (is_main_nav and len(redirect_chain) > policy.max_redirects):
                        if is_main_nav:
                            policy_violation_code = "MAX_REDIRECTS_EXCEEDED"
                        blocked_requests.append(
                            {"url": redact_url(next_url), "reason": "MAX_REDIRECTS_EXCEEDED"}
                        )
                        try:
                            api_resp.dispose()
                        except Exception:
                            pass
                        route.abort("blockedbyclient")
                        return
                    try:
                        validate_url_policy(
                            next_url,
                            allowed_hosts=scope_hosts,
                            block_private_ips=policy.block_private_ips,
                            test_allowance=test_allowance,
                            require_scope=True,
                            resolve_dns=True,
                        )
                    except NetworkPolicyError as exc:
                        reason = (
                            "OUT_OF_SCOPE_REDIRECT"
                            if exc.reason_code in {
                                "OUT_OF_SCOPE_HOST",
                                "BLOCKED_LOOPBACK_IP",
                                "BLOCKED_PRIVATE_IP",
                                "BLOCKED_METADATA_IP",
                                "BLOCKED_METADATA_HOST",
                                "BLOCKED_LINK_LOCAL_IP",
                                "BLOCKED_UNSPECIFIED_IP",
                            }
                            else exc.reason_code
                        )
                        if is_main_nav:
                            policy_violation_code = reason
                        blocked_requests.append(
                            {"url": redact_url(next_url), "reason": reason}
                        )
                        try:
                            api_resp.dispose()
                        except Exception:
                            pass
                        route.abort("blockedbyclient")
                        return

                    # Follow allowed redirect hop manually with max_redirects=0 (single hit).
                    try:
                        api_resp.dispose()
                    except Exception:
                        pass
                    current_url = next_url
                    try:
                        api_resp = context.request.get(
                            current_url,
                            max_redirects=0,
                            timeout=max(500, render.timeout_ms - int((time.monotonic() - start) * 1000)),
                        )
                    except Exception as exc:
                        try:
                            if is_main_nav and _classify_playwright_error(exc)[0] == "TIMEOUT":
                                route.abort("timedout")
                            else:
                                route.abort("failed")
                        except Exception:
                            pass
                        return

                try:
                    route.fulfill(response=api_resp)
                except Exception:
                    pass
                finally:
                    try:
                        api_resp.dispose()
                    except Exception:
                        pass
                return

            page = context.new_page()
            context.route("**/*", route_handler)

            response = None
            nav_error: Exception | None = None
            try:
                response = page.goto(
                    target.url,
                    wait_until="domcontentloaded",
                    timeout=render.timeout_ms,
                )
            except Exception as exc:
                nav_error = exc

            if policy_violation_code is not None:
                dur = int((time.monotonic() - start) * 1000)
                return CaptureResult(
                    capture_status="POLICY_BLOCKED",
                    reason_codes=[policy_violation_code],
                    final_url_redacted=redact_url(page.url or target.url),
                    http_status=response.status if response else None,
                    redirect_chain_redacted=redirect_chain,
                    duration_ms=dur,
                    blocked_requests=blocked_requests,
                    error_detail=f"Blocked navigation ({policy_violation_code})",
                )

            if nav_error is not None:
                status, reasons = _classify_playwright_error(nav_error)
                dur = int((time.monotonic() - start) * 1000)
                return CaptureResult(
                    capture_status=status,
                    reason_codes=reasons,
                    final_url_redacted=redact_url(page.url or target.url),
                    http_status=response.status if response else None,
                    redirect_chain_redacted=redirect_chain,
                    duration_ms=dur,
                    blocked_requests=blocked_requests,
                    error_detail=str(nav_error),
                )

            # Check server-side HTTP redirect chain recorded by Playwright.
            if response is not None:
                req_obj = response.request
                chain: list[str] = []
                while req_obj.redirected_from is not None:
                    chain.append(req_obj.url)
                    req_obj = req_obj.redirected_from
                for rurl in reversed(chain):
                    red = redact_url(rurl)
                    if red not in redirect_chain:
                        redirect_chain.append(red)

            # Enforce remaining budget for ready_selector and settle delay.
            elapsed_ms = int((time.monotonic() - start) * 1000)
            remaining_ms = max(500, render.timeout_ms - elapsed_ms)

            if target.ready_selector:
                try:
                    page.wait_for_selector(
                        target.ready_selector,
                        state="visible",
                        timeout=min(remaining_ms, max(1000, render.timeout_ms - 1000)),
                    )
                except PlaywrightTimeoutError:
                    dur = int((time.monotonic() - start) * 1000)
                    return CaptureResult(
                        capture_status="BLANK_PAGE",
                        reason_codes=["READY_SELECTOR_TIMEOUT"],
                        final_url_redacted=redact_url(page.url or target.url),
                        http_status=response.status if response else None,
                        redirect_chain_redacted=redirect_chain,
                        duration_ms=dur,
                        blocked_requests=blocked_requests,
                        error_detail=f"Ready selector '{target.ready_selector}' did not appear",
                    )

            if render.settle_ms > 0:
                page.wait_for_timeout(min(render.settle_ms, 5000))

            # Double-check final URL is still inside scope.
            final_url = page.url or target.url
            try:
                validate_url_policy(
                    final_url,
                    allowed_hosts=allowed_hosts,
                    block_private_ips=policy.block_private_ips,
                    test_allowance=test_allowance,
                    require_scope=True,
                    resolve_dns=True,
                )
            except NetworkPolicyError as exc:
                dur = int((time.monotonic() - start) * 1000)
                return CaptureResult(
                    capture_status="POLICY_BLOCKED",
                    reason_codes=["OUT_OF_SCOPE_REDIRECT", exc.reason_code],
                    final_url_redacted=redact_url(final_url),
                    http_status=response.status if response else None,
                    redirect_chain_redacted=redirect_chain,
                    duration_ms=dur,
                    blocked_requests=blocked_requests,
                    error_detail=str(exc),
                )

            http_status = response.status if response else None
            title = page.title() or ""
            html_text = page.content() or ""
            extracted = page.evaluate(
                """(selectors) => {
                    const cloneText = (root) => {
                        const txt = (root && root.innerText) ? root.innerText : '';
                        return txt;
                    };
                    const mainEl = document.querySelector('main, article, #main, #content') || document.body;
                    const links = Array.from(document.querySelectorAll('a[href]')).map(a => a.href).slice(0, 200);
                    const scripts = Array.from(document.querySelectorAll('script[src]')).map(s => s.src).slice(0, 100);
                    const iframes = Array.from(document.querySelectorAll('iframe[src]')).map(f => f.src).slice(0, 50);
                    const rects = [];
                    const ignoredTexts = [];
                    for (const sel of selectors) {
                        try {
                            for (const el of document.querySelectorAll(sel)) {
                                const r = el.getBoundingClientRect();
                                if (r.width > 0 && r.height > 0) {
                                    rects.push({
                                        x: r.left + window.scrollX,
                                        y: r.top + window.scrollY,
                                        width: r.width,
                                        height: r.height
                                    });
                                }
                                if (el.innerText) ignoredTexts.push(el.innerText.trim());
                            }
                        } catch (e) {}
                    }
                    const fullHeight = Math.max(
                        document.documentElement.scrollHeight || 0,
                        document.body ? (document.body.scrollHeight || 0) : 0
                    );
                    const fullWidth = Math.max(
                        document.documentElement.scrollWidth || 0,
                        document.body ? (document.body.scrollWidth || 0) : 0
                    );
                    return {
                        visible_text: cloneText(document.body),
                        main_text: cloneText(mainEl),
                        links,
                        scripts,
                        iframes,
                        rects,
                        ignored_texts: ignoredTexts,
                        full_height: fullHeight,
                        full_width: fullWidth,
                    };
                }""",
                list(target.ignore_selectors),
            )

            visible_text = str(extracted.get("visible_text") or "")
            main_text = str(extracted.get("main_text") or "")
            for ig_txt in extracted.get("ignored_texts") or ():
                if ig_txt and len(ig_txt) >= 3:
                    visible_text = visible_text.replace(ig_txt, " ")
                    main_text = main_text.replace(ig_txt, " ")

            cap_status, cap_reasons = _classify_http_and_content(
                http_status, title, visible_text, html_text
            )

            # Capture viewport PNG
            vp_bytes = page.screenshot(
                full_page=False,
                type="png",
                timeout=max(2000, render.timeout_ms - int((time.monotonic() - start) * 1000)),
            )
            if len(vp_bytes) > render.max_image_bytes:
                dur = int((time.monotonic() - start) * 1000)
                return CaptureResult(
                    capture_status="NETWORK_ERROR",
                    reason_codes=["SCREENSHOT_SIZE_LIMIT_EXCEEDED"],
                    final_url_redacted=redact_url(final_url),
                    http_status=http_status,
                    redirect_chain_redacted=redirect_chain,
                    duration_ms=dur,
                    blocked_requests=blocked_requests,
                    error_detail=f"Viewport PNG {len(vp_bytes)} exceeds limit {render.max_image_bytes}",
                )

            vp_path = random_evidence_path(evidence_dir, ".png")
            atomic_write_bytes(vp_path, vp_bytes)

            # Capture bounded full-page PNG (capped by height and pixel budget)
            raw_full_h = int(extracted.get("full_height") or render.viewport_height)
            max_h_by_pixels = max(render.viewport_height, render.max_pixels // render.viewport_width)
            cap_h = min(raw_full_h, render.max_full_page_height, max_h_by_pixels)
            truncated = raw_full_h > cap_h

            full_bytes = page.screenshot(
                full_page=True,
                clip={
                    "x": 0,
                    "y": 0,
                    "width": render.viewport_width,
                    "height": cap_h,
                },
                type="png",
                timeout=max(2000, render.timeout_ms - int((time.monotonic() - start) * 1000)),
            )
            full_path_str: str | None = None
            if len(full_bytes) <= render.max_image_bytes:
                full_path = random_evidence_path(evidence_dir, ".png")
                atomic_write_bytes(full_path, full_bytes)
                full_path_str = str(full_path)
            else:
                truncated = True
                cap_reasons.append("FULL_PAGE_IMAGE_CAP_EXCEEDED")

            if truncated and "FULL_PAGE_TRUNCATED" not in cap_reasons:
                cap_reasons.append("FULL_PAGE_TRUNCATED")

            rects_full = tuple(
                Rect(
                    x=float(r["x"]),
                    y=float(r["y"]),
                    width=float(r["width"]),
                    height=float(r["height"]),
                )
                for r in (extracted.get("rects") or ())
            )
            rects_vp = tuple(
                r for r in rects_full if r.y < render.viewport_height and (r.y + r.height) > 0
            )

            links = tuple(sorted(set(str(u) for u in (extracted.get("links") or ()))))
            ext_links = tuple(
                sorted(
                    u
                    for u in links
                    if is_external_url(u, initial_parsed.host, target.trusted_external_domains)
                )
            )
            scripts = tuple(sorted(set(str(u) for u in (extracted.get("scripts") or ()))))
            iframes = tuple(sorted(set(str(u) for u in (extracted.get("iframes") or ()))))

            resp_headers: dict[str, Any] = {}
            if response is not None:
                try:
                    raw_hdrs = response.all_headers()
                    if isinstance(raw_hdrs, dict):
                        resp_headers = raw_hdrs
                except Exception:
                    try:
                        raw_hdrs = response.headers
                        if isinstance(raw_hdrs, dict):
                            resp_headers = raw_hdrs
                    except Exception:
                        resp_headers = {}

            sc_artifacts = extract_supply_chain_artifacts(html_text, base_url=final_url)
            sec_headers = extract_security_headers(resp_headers)
            dom_pqgrams = extract_dom_pqgrams(html_text)

            snapshot = PageSnapshot(
                title=title,
                visible_text=visible_text,
                main_text=main_text,
                dom_signature=extract_dom_signature(html_text),
                links=links,
                external_links=ext_links,
                script_srcs=scripts,
                iframe_srcs=iframes,
                ignored_rects_viewport=rects_vp,
                ignored_rects_full=rects_full,
                full_page_truncated=truncated,
                full_page_height=cap_h,
                viewport_height=render.viewport_height,
                dom_pqgrams=dom_pqgrams,
                inline_script_hashes=sc_artifacts.inline_script_hashes,
                form_actions=sc_artifacts.form_actions,
                script_sri=sc_artifacts.script_sri,
                security_headers=sec_headers,
            )

            content_sha = hashlib.sha256(vp_bytes).hexdigest()
            dur = int((time.monotonic() - start) * 1000)
            return CaptureResult(
                capture_status=cap_status,
                reason_codes=cap_reasons,
                final_url_redacted=redact_url(final_url),
                http_status=http_status,
                redirect_chain_redacted=redirect_chain,
                duration_ms=dur,
                viewport_path=str(vp_path),
                full_page_path=full_path_str,
                content_sha256=content_sha,
                snapshot=snapshot,
                blocked_requests=blocked_requests,
            )

    except PlaywrightError as exc:
        status, reasons = _classify_playwright_error(exc)
        dur = int((time.monotonic() - start) * 1000)
        return CaptureResult(
            capture_status=status,
            reason_codes=reasons,
            final_url_redacted=redact_url(target.url),
            http_status=None,
            redirect_chain_redacted=redirect_chain,
            duration_ms=dur,
            blocked_requests=blocked_requests,
            error_detail=str(exc),
        )
    finally:
        for obj in (page, context, browser):
            if obj is not None:
                try:
                    obj.close()
                except Exception:
                    pass
