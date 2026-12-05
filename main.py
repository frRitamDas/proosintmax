"""Vercel serverless web UI for the user-scanner OSINT engine.

Entry point auto-detected by Vercel's Python runtime (root ``main.py``
exporting an ``app`` callable).  Serves a single-page UI plus a small JSON
API that runs bounded scans against the same engine the CLI uses.
"""

from __future__ import annotations

import asyncio
import importlib.util
import os
import threading
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Any

# Trust a real CA bundle before any HTTP client is imported.  Some runtimes
# ship without a usable system store; certifi always comes with httpx.
try:
    import certifi

    os.environ.setdefault("SSL_CERT_FILE", certifi.where())
except Exception:  # pragma: no cover - defensive
    pass

from flask import Flask, jsonify, render_template, request  # noqa: E402

import user_scanner  # noqa: E402
from user_scanner.core import engine  # noqa: E402
from user_scanner.core.helpers import (  # noqa: E402
    ScanConfig,
    find_category,
    get_site_name,
    is_valid_email,
    load_categories,
    load_modules,
    set_global_timeout,
)
from user_scanner.core.result import Result, Status  # noqa: E402

app = Flask(__name__)

# ---------------------------------------------------------------------------
# Scan budget / limits (env-overridable)
# ---------------------------------------------------------------------------
BUDGET = max(3.0, min(120.0, float(os.environ.get("SCAN_TIME_BUDGET", "25"))))
CONCURRENCY = max(1, min(100, int(os.environ.get("SCAN_CONCURRENCY", "40"))))
MODULE_TIMEOUT = max(2.0, min(60.0, float(os.environ.get("SCAN_MODULE_TIMEOUT", "10"))))
MAX_RESULTS = 400
MAX_MODULES_PER_REQUEST = 60

# Per-module HTTP timeout honoured by modules that read the global setting.
set_global_timeout(MODULE_TIMEOUT)

_PKG_ROOT = Path(user_scanner.__file__).resolve().parent

# ---------------------------------------------------------------------------
# Rate limiting (best-effort, per instance)
# ---------------------------------------------------------------------------
RATE_LIMIT = max(1, int(os.environ.get("SCAN_RATE_LIMIT", "12")))  # scans / minute / IP
_rate: dict[str, deque[float]] = defaultdict(deque)
_rate_lock = threading.Lock()


def _allow(ip: str) -> bool:
    now = time.monotonic()
    with _rate_lock:
        hits = _rate[ip]
        while hits and now - hits[0] > 60.0:
            hits.popleft()
        if len(hits) >= RATE_LIMIT:
            return False
        hits.append(now)
        return True


def _client_ip() -> str:
    forwarded = request.headers.get("X-Forwarded-For", "")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.remote_addr or "unknown"


# ---------------------------------------------------------------------------
# Fast module resolution.
#
# helpers.find_module() executes every module file in the tree on first use
# (lru_cache per category).  On serverless that bills cold-start latency for
# a ~30-module quick scan, so we index file *paths* first (no execution) and
# only exec the handful of modules a request actually needs.
# ---------------------------------------------------------------------------
_QUICK_USERNAMES = [
    "github", "gitlab", "reddit", "instagram", "x", "tiktok", "youtube",
    "pinterest", "medium", "stackoverflow", "linkedin", "twitch", "steam",
    "spotify", "figma", "discord", "telegram", "patreon", "kaggle",
    "codepen", "dribbble", "behance", "vk", "tumblr", "wordpress",
    "substack", "snapchat", "paypal", "quora", "chess",
]

_QUICK_EMAILS = [
    "github", "instagram", "pinterest", "medium", "spotify", "patreon",
    "facebook", "amazon", "quora", "dropbox", "tumblr", "hackerrank",
    "codepen", "coursera", "etsy", "figma", "deviantart", "disqus",
    "deezer", "envato", "adobe", "canva", "chess_com", "atlassian",
]

_index_cache: dict[tuple[bool, bool], dict[str, list[Path]]] = {}
_module_cache: dict[str, Any] = {}
_index_lock = threading.Lock()


def _module_index(is_email: bool, no_nsfw: bool) -> dict[str, list[Path]]:
    """Map lower-cased file stem -> module paths, without executing them."""
    key = (is_email, no_nsfw)
    with _index_lock:
        cached = _index_cache.get(key)
        if cached is not None:
            return cached
        tree = _PKG_ROOT / ("email_scan" if is_email else "user_scan")
        index: dict[str, list[Path]] = {}
        for path in sorted(tree.rglob("*.py")):
            if path.name == "__init__.py":
                continue
            if no_nsfw and "adult" in path.relative_to(tree).parts:
                continue
            index.setdefault(path.stem.lower(), []).append(path)
        _index_cache[key] = index
        return index


def _load_module(path: Path) -> Any:
    """Execute a single module file (cached per instance)."""
    cache_key = str(path)
    with _index_lock:
        cached = _module_cache.get(cache_key)
    if cached is not None:
        return cached
    spec = importlib.util.spec_from_file_location(path.stem, str(path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load module from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    with _index_lock:
        _module_cache[cache_key] = module
    return module


def _find_fast(name: str, is_email: bool, no_nsfw: bool) -> list[Any]:
    paths = _module_index(is_email, no_nsfw).get(name.lower(), [])
    return [_load_module(p) for p in paths]


def _dedupe(modules: list[Any]) -> list[Any]:
    seen: set[str] = set()
    out = []
    for mod in modules:
        name = getattr(mod, "__name__", str(id(mod)))
        if name not in seen:
            seen.add(name)
            out.append(mod)
    return out


def _resolve_modules(
    is_email: bool,
    scope: str,
    category: str,
    modules_param: str,
    no_nsfw: bool,
) -> tuple[list[Any], list[str]]:
    """Return (modules, unknown_module_names) for the requested scope."""
    scope = (scope or "quick").strip().lower()

    if scope == "quick":
        names = _QUICK_EMAILS if is_email else _QUICK_USERNAMES
        found: list[Any] = []
        for name in names:
            found.extend(_find_fast(name, is_email, no_nsfw))
        return _dedupe(found), []

    if scope == "category":
        cats = load_categories(is_email=is_email, no_nsfw=no_nsfw)
        key = (category or "").strip().lower()
        if key not in cats:
            if key == "adult" and no_nsfw:
                raise ValueError(
                    "The adult category is hidden — enable NSFW to scan it."
                )
            available = ", ".join(sorted(cats))
            raise ValueError(
                f"Unknown category '{category}'. Available: {available}"
            )
        return _dedupe(load_modules(cats[key])), []

    if scope == "modules":
        names = [
            n.strip() for n in (modules_param or "").split(",") if n.strip()
        ]
        if not names:
            raise ValueError(
                "Scope 'modules' needs a comma-separated 'modules' list."
            )
        if len(names) > MAX_MODULES_PER_REQUEST:
            raise ValueError(
                f"At most {MAX_MODULES_PER_REQUEST} modules per request."
            )
        unknown: list[str] = []
        for name in names:
            if not _module_index(is_email, no_nsfw).get(name.lower()):
                unknown.append(name)
        if len(unknown) == len(names):
            raise ValueError(f"No matching modules for: {', '.join(names)}")
        found = []
        for name in names:
            found.extend(_find_fast(name, is_email, no_nsfw))
        return _dedupe(found), unknown

    if scope == "full":
        all_modules: list[Any] = []
        for path in load_categories(is_email=is_email, no_nsfw=no_nsfw).values():
            all_modules.extend(load_modules(path))
        return _dedupe(all_modules), []

    raise ValueError("scope must be one of: quick, category, modules, full")


# ---------------------------------------------------------------------------
# Scan runner
# ---------------------------------------------------------------------------
async def _scan_async(
    modules: list[Any],
    target: str,
    configs: ScanConfig,
    is_email: bool,
) -> tuple[list[Result], bool]:
    sem = asyncio.Semaphore(CONCURRENCY)

    async def _one(mod: Any) -> Result:
        async with sem:
            try:
                return await asyncio.wait_for(
                    engine.check(mod, target, configs),
                    timeout=MODULE_TIMEOUT + 5.0,
                )
            except asyncio.TimeoutError:
                result: Result = Result.error("Timed out")
            except Exception as exc:  # engine already guards; belt & braces
                result = Result.error(exc)
            return result.update(
                site_name=get_site_name(mod),
                category=find_category(mod) or "",
                username=target,
                is_email=is_email,
            )

    tasks = [asyncio.create_task(_one(mod)) for mod in modules]
    if not tasks:
        return [], False

    done, pending = await asyncio.wait(tasks, timeout=BUDGET)
    for task in pending:
        task.cancel()

    results: list[Result] = []
    for task in done:
        try:
            result = task.result()
        except Exception:
            continue
        if isinstance(result, Result):
            results.append(result)
    return results, bool(pending)


def _summarize(results: list[Result]) -> dict[str, int]:
    counts = {"hits": 0, "misses": 0, "errors": 0, "skipped": 0}
    for res in results:
        if res.status == Status.TAKEN:
            counts["hits"] += 1
        elif res.status == Status.AVAILABLE:
            counts["misses"] += 1
        elif res.status == Status.ERROR:
            counts["errors"] += 1
        else:
            counts["skipped"] += 1
    return counts


_STATUS_ORDER = {
    Status.TAKEN: 0,
    Status.ERROR: 1,
    Status.AVAILABLE: 2,
    Status.SKIPPED: 3,
}


def _serialize(
    results: list[Result], include_misses: bool
) -> tuple[list[dict[str, Any]], bool]:
    ordered = sorted(results, key=lambda r: _STATUS_ORDER.get(r.status, 9))
    if not include_misses:
        ordered = [r for r in ordered if r.status != Status.AVAILABLE]
    ordered = [r for r in ordered if r.status != Status.SKIPPED]
    truncated = len(ordered) > MAX_RESULTS
    return [r.to_dict() for r in ordered[:MAX_RESULTS]], truncated


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.get("/")
def index() -> str:
    try:
        from importlib.metadata import version

        ver = version("user-scanner")
    except Exception:
        ver = "dev"
    return render_template("index.html", version=ver)


@app.get("/api/health")
def health() -> Any:
    return jsonify({"ok": True, "service": "user-scanner-web"})


@app.get("/api/categories")
def categories() -> Any:
    out: dict[str, dict[str, int]] = {}
    for is_email, key in ((False, "username"), (True, "email")):
        entry: dict[str, int] = {}
        for name, path in load_categories(
            is_email=is_email, no_nsfw=False
        ).items():
            entry[name] = sum(
                1 for f in path.glob("*.py") if f.name != "__init__.py"
            )
        out[key] = dict(sorted(entry.items()))
    return jsonify(out)


def _parse_scan_request() -> dict[str, Any]:
    if request.method == "POST":
        data = request.get_json(silent=True) or request.form.to_dict()
    else:
        data = request.args.to_dict()

    target = str(data.get("target") or "").strip()
    if not target:
        raise ValueError("Missing 'target'.")
    if len(target) > 254:
        raise ValueError("Target is too long.")

    type_raw = str(data.get("type") or "auto").strip().lower()
    if type_raw in ("auto", ""):
        is_email = "@" in target
    elif type_raw in ("email", "e", "mail"):
        is_email = True
    elif type_raw in ("username", "user", "u"):
        is_email = False
    else:
        raise ValueError("type must be auto, username, or email.")

    if is_email:
        if not is_valid_email(target):
            raise ValueError("That does not look like a valid email address.")
    else:
        if len(target) > 100 or any(
            ord(ch) < 32 or ch in "<>\"'`\\" for ch in target
        ):
            raise ValueError("Invalid username.")

    no_nsfw = str(data.get("nsfw", "0")).lower() not in ("1", "true", "yes")
    include_misses = str(data.get("all", "0")).lower() in ("1", "true", "yes")

    return {
        "target": target,
        "is_email": is_email,
        "scope": str(data.get("scope") or "quick"),
        "category": str(data.get("category") or ""),
        "modules": str(data.get("modules") or ""),
        "no_nsfw": no_nsfw,
        "include_misses": include_misses,
    }


@app.route("/api/scan", methods=["GET", "POST"])
def scan() -> Any:
    if not _allow(_client_ip()):
        return (
            jsonify(
                {
                    "ok": False,
                    "error": "Rate limit exceeded — try again in a minute.",
                }
            ),
            429,
        )

    try:
        params = _parse_scan_request()
    except ValueError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400

    try:
        modules, unknown = _resolve_modules(
            is_email=params["is_email"],
            scope=params["scope"],
            category=params["category"],
            modules_param=params["modules"],
            no_nsfw=params["no_nsfw"],
        )
    except ValueError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400

    if not modules:
        return jsonify({"ok": False, "error": "No modules matched."}), 400

    configs = ScanConfig(no_nsfw=params["no_nsfw"], allow_loud=False)

    started = time.monotonic()
    try:
        results, partial = asyncio.run(
            _scan_async(modules, params["target"], configs, params["is_email"])
        )
    except Exception as exc:  # pragma: no cover - last-resort guard
        return jsonify({"ok": False, "error": f"Scan failed: {exc}"}), 500
    elapsed_ms = int((time.monotonic() - started) * 1000)

    counts = _summarize(results)
    payload, truncated = _serialize(results, params["include_misses"])

    return jsonify(
        {
            "ok": True,
            "target": params["target"],
            "type": "email" if params["is_email"] else "username",
            "scope": params["scope"],
            "checked": len(results),
            "total": len(modules),
            "hits": counts["hits"],
            "misses": counts["misses"],
            "errors": counts["errors"],
            "skipped": counts["skipped"],
            "partial": partial,
            "truncated": truncated,
            "elapsed_ms": elapsed_ms,
            "unknown_modules": unknown,
            "results": payload,
        }
    )


# CORS for the JSON API (Flask provides automatic OPTIONS handling).
@app.after_request
def _cors(response: Any) -> Any:
    if request.path.startswith("/api/"):
        response.headers["Access-Control-Allow-Origin"] = "*"
        response.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
        response.headers["Access-Control-Allow-Headers"] = "Content-Type"
    return response


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "8000"))
    app.run(host="0.0.0.0", port=port, threaded=True)
