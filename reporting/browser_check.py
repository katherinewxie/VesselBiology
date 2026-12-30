"""Offline Firefox checks for the single-file research report.

Run with Python 3.11+, Pillow and an installed Firefox. No browser driver,
network server, browser plug-in, or project imports are required. Render the
untouched HTML directly and exercise the same source with a temporary probe.
External links are syntax-checked only. The smaller viewport tests responsive
layout in desktop Firefox, with the same event handlers as the wide layout.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import secrets
import shutil
import signal
import subprocess
import tempfile
import time
from pathlib import Path

from PIL import Image

SIZES = ((1440, 960),)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def scratch(browser):
    """Choose private scratch space visible to Firefox, adapted from claude 47d6745."""
    override = os.environ.get("ARBORST_BROWSER_TMP")
    if override:
        return Path(override).expanduser().resolve(strict=True)
    executable = Path(browser)
    path = executable.resolve()
    # Snap uses its own /tmp. Both the report and the temporary profile
    # must live in visible, owner-only subdirectories on the host.
    snap = executable.is_relative_to("/snap") or path.is_relative_to("/snap") or path.name == "snap"
    if not snap:
        try:
            with path.open("rb") as f:
                head = f.read(4096)
            snap = head.startswith(b"#!") and b"/snap/bin/firefox" in head
        except PermissionError:
            # Some sites grant execute-only access to browser launchers.
            pass
    return Path.home() if snap else Path("/tmp")


def configure(tmp):
    profile = tmp / "profile"
    profile.mkdir(mode=0o700)
    prefs = {
        "browser.dom.window.dump.enabled": True,
        "browser.shell.checkDefaultBrowser": False,
        "browser.aboutwelcome.enabled": False,
        "browser.startup.homepage_override.mstone": "ignore",
        "datareporting.policy.dataSubmissionEnabled": False,
        "toolkit.telemetry.enabled": False,
        "app.update.auto": False,
        "network.captive-portal-service.enabled": False,
        "network.connectivity-service.enabled": False,
        "network.prefetch-next": False,
        "network.dns.disablePrefetch": True,
        "network.http.speculative-parallel-limit": 0,
        "network.proxy.type": 1,
        "network.proxy.no_proxies_on": "",
        "network.proxy.http": "127.0.0.1",
        "network.proxy.http_port": 1,
        "network.proxy.ssl": "127.0.0.1",
        "network.proxy.ssl_port": 1,
        "ui.prefersReducedMotion": 1,
        "general.smoothScroll": False,
    }
    (profile / "user.js").write_text(
        "".join(f'user_pref("{k}", {json.dumps(v)});\n' for k, v in prefs.items())
    )
    return profile


class NoBrowserResult(RuntimeError):
    """Firefox did not produce a complete probe or screenshot."""


def firefox(executable, source, size, timeout, screenshot=None, fragment="", probe_source=None):
    w, h = size
    with tempfile.TemporaryDirectory(prefix="arbor-browser-", dir=scratch(executable)) as folder:
        tmp = Path(folder)
        profile = configure(tmp)
        env = {
            **os.environ,
            **dict.fromkeys(
                ["HOME", "XDG_RUNTIME_DIR", "XDG_CACHE_HOME", "XDG_CONFIG_HOME", "TMPDIR"], folder
            ),
        }
        env.update(
            MOZ_CRASHREPORTER_DISABLE="1",
            MOZ_DISABLE_LANGPACKS="1",
            MOZ_HEADLESS_WIDTH=str(w + 100),
            MOZ_HEADLESS_HEIGHT=str(h + 260),
        )
        cmd = [executable, "--headless", "--no-remote", "--profile", str(profile)]
        marker = secrets.token_hex(16)
        url = source.as_uri() + fragment
        if screenshot is None:
            raw = source.read_bytes()
            tag = re.search(rb"<script\b", raw, re.IGNORECASE)
            if not tag:
                raise ValueError("No inline scripts in report")
            script = probe_source.replace("__MARKER__", marker).encode()
            with (tmp / "probe.html").open("wb") as probe:
                probe.write(memoryview(raw)[: tag.start()])
                probe.write(b"<script>" + script + b"</script>")
                probe.write(memoryview(raw)[tag.start() :])
            del raw
            url = "./probe.html"
        # Firefox screenshots always capture the top of the root document.
        # Within an iframe the browser scrolls to the requested anchor.
        if screenshot is None or fragment:
            wrapper = tmp / "frame.html"
            wrapper.write_text(
                '<!doctype html><meta charset="utf-8"><style>body{margin:0;overflow:hidden}'
                "iframe{border:0;display:block}</style>"
                f'<iframe width="{w}" height="{h}" src="{url}"></iframe>'
            )
            url = wrapper.as_uri()
        if screenshot is not None:
            png = tmp / "render.png"
            cmd += [f"--window-size={w},{h}", "--screenshot", str(png), url]
        else:
            cmd += ["--width", str(w + 80), "--height", str(h + 200), url]
        log = tmp / "browser.log"
        with (
            log.open("wb") as stream,
            subprocess.Popen(
                cmd, cwd=tmp, env=env, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True
            ) as proc,
        ):
            try:
                deadline = time.monotonic() + timeout
                while time.monotonic() < deadline:
                    if screenshot is not None:
                        if png.exists() and png.stat().st_size >= 12:
                            with png.open("rb") as f:
                                f.seek(-8, 2)
                                complete = f.read() == b"IEND\xaeB\x60\x82"
                            if complete:
                                with Image.open(png) as image:
                                    lo, hi = image.convert("L").getextrema()
                                    if image.size != size or hi - lo < 10:
                                        raise ValueError(f"Invalid screenshot {image.size}")
                                screenshot.parent.mkdir(parents=True, exist_ok=True)
                                shutil.copyfile(png, screenshot)
                                return {"sha256": sha(screenshot), "size": list(size)}
                    else:
                        raw = log.read_bytes()
                        for line in raw.split(b"\n")[:-1]:
                            if marker.encode() in line:
                                return json.loads(line.split(marker.encode(), 1)[1])
                    if proc.poll() is not None:
                        break
                    time.sleep(0.12)
                status = proc.poll()
                reason = f"exit code {status}" if status is not None else f"timeout after {timeout} s"
                errors = [
                    line[:180].replace(str(tmp), "<profile>")
                    for line in log.read_text(errors="replace").splitlines()
                    if marker not in line
                ]
                raise NoBrowserResult(f"Firefox returned no result ({reason}). " + " ".join(errors[-4:]))
            finally:
                if proc.poll() is None:
                    os.killpg(proc.pid, signal.SIGTERM)
                    try:
                        proc.wait(3)
                    except subprocess.TimeoutExpired:
                        os.killpg(proc.pid, signal.SIGKILL)


def capture(log, label, *args):
    """Retry a missing process result once. Never retry a completed page check."""
    try:
        return firefox(*args)
    except NoBrowserResult as exc:
        log.append({"check": label, "reason": str(exc)})
        return firefox(*args)
