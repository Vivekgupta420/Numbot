"""
ICMR + HITEK Search API — Upgraded (v2.0)
=========================================
Based on: github.com/cyber-punk-h/Icmr-and-hitek  (original dev: @kzr0x / @api_wallah)
Dataset:  HuggingFace `Kzr0xx/icrm-hitek-full-db-mixed` — 2.5B records, remote Parquet indexes.

Upgrades over the base version
------------------------------
 1. Smart query detection — phone / Aadhaar / email / name all work on /search
    (base only handled numeric queries; names silently returned nothing)
 2. "contains" AND new "prefix" match modes for every field
    (base returned empty results for name + contains)
 3. /search/parallel — flexible input formats ({q}, {query}, {mobile}, {field, value}),
    per-query error isolation (one bad query no longer 500s the whole batch),
    Pydantic validation with clear 422 messages
 4. Optional API-key auth — set env ICMR_API_KEY (accepts X-API-Key header or ?api_key=)
 5. Per-IP rate limiting — env ICMR_RATE_LIMIT (default 60 req/min, 0 disables)
 6. In-memory TTL cache — repeated queries answer in ~0 ms (ICMR_CACHE_TTL / ICMR_CACHE_MAX)
 7. Response metadata — detected_type, elapsed_ms, cached flag on every search
 8. Data cleaning — null bytes / control chars stripped, whitespace normalised, "NA"→null
 9. "fast" summary mode — fewer columns → quicker remote Parquet scans (?fast=true)
10. Modern lifespan startup (replaces deprecated on_event), security-headers middleware,
    DuckDB connections created OUTSIDE the pool lock (no more blocking all threads),
    Gradio UI now actually reachable at /ui (base mounted it at "/" where JSON shadowed it)
11. requirements.txt with pinned versions
12. Dynamic data-source discovery — the original Kzr0xx HF dataset's files are
    now 401 (taken down), so the default points at the live ig-magic mirror.
    File lists are fetched from the HF API at connection time, so ANY mirror
    layout works (swap via ICMR_HF_DATASET / ICMR_HF_INDEX_BASE env vars).
"""

import asyncio
import contextlib
import hmac
import json
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from typing import Any, Optional

import duckdb
import gradio as gr
import httpx
from fastapi import FastAPI, HTTPException, Query, Request, Response
from pydantic import BaseModel, Field

# ── Config ──────────────────────────────────────────────────────────────────
BASE = os.path.dirname(os.path.abspath(__file__))
# Default data source: ig-magic mirror (Kzr0xx's original files are 401/taken down)
HF_INDEX_BASE = os.environ.get(
    "ICMR_HF_INDEX_BASE",
    "https://huggingface.co/datasets/ig-magic/icmr-sorted-index/resolve/main",
).rstrip("/")
HF_DATASET = os.environ.get("ICMR_HF_DATASET", "ig-magic/icmr-sorted-index")
INDEX_SOURCE = os.environ.get("ICMR_INDEX_SOURCE", "remote").lower()
PARALLELISM = int(os.environ.get("ICMR_PARALLEL", "2"))
THREADS_PER_CONN = int(os.environ.get("ICMR_THREADS_PER_CONN", "2"))
DUPLICATE_CAP = int(os.environ.get("ICMR_DUP_CAP", "2"))

# Optional auth: set ICMR_API_KEY to enable. If unset, API is public.
API_KEY = os.environ.get("ICMR_API_KEY", "").strip()
# Rate limit: requests per minute per IP (0 disables)
RATE_LIMIT = int(os.environ.get("ICMR_RATE_LIMIT", "60"))
# Search-result cache
CACHE_TTL = int(os.environ.get("ICMR_CACHE_TTL", "3600"))   # seconds
CACHE_MAX = int(os.environ.get("ICMR_CACHE_MAX", "512"))    # max entries

SEARCH_FIELDS = [
    "name", "fathersName", "phoneNumber", "aadharNumber", "otherNumber",
    "address", "district", "pincode", "state", "town", "source",
]
NUMBER_FIELDS = ["phoneNumber", "aadharNumber", "otherNumber"]
MATCH_MODES = ["exact", "contains", "prefix"]

# ── Schema modes ────────────────────────────────────────────────────────────
# "igmagic" = prebuilt sorted indexes (ig-magic/Kzr0xx style columns)
# "inddata" = raw users_data.parquet (warmifans/Inddatainonefile style columns:
#             mobile, name, fname, address, alt, circle, id, email)
SCHEMA_MODE = os.environ.get("ICMR_SCHEMA", "igmagic").lower()

COLUMN_MAPS = {
    "igmagic": {
        "fathersName": "fathersName", "phoneNumber": "phoneNumber",
        "aadharNumber": "aadharNumber", "otherNumber": "otherNumber",
        "district": "district", "pincode": "pincode", "state": "state",
        "town": "town", "source": "source",
    },
    "inddata": {
        "fathersName": "fname", "phoneNumber": "mobile",
        "aadharNumber": "id", "otherNumber": "alt",
        "district": "circle", "pincode": "address", "state": "address",
        "town": "address", "source": "name",
    },
}


def _col(field: str) -> str:
    """Logical field name → actual column name for the active schema."""
    return COLUMN_MAPS.get(SCHEMA_MODE, {}).get(field, field)


def _normalize_row(row: dict) -> dict:
    """Rename schema-specific columns back to logical names + clean values."""
    inv = {v: k for k, v in COLUMN_MAPS.get(SCHEMA_MODE, {}).items()}
    out = {}
    for k, val in row.items():
        out[inv.get(k, k)] = _clean_value(val)
    return out

INDEX_KINDS = ("phone", "aadhar")


def _idx_ready(kind: str) -> bool:
    """Remote mode: index files are discovered at connection time (see _remote_urls)."""
    return kind in INDEX_KINDS


def _remote_urls(kind: str) -> list[str]:
    """Discover remote Parquet files for an index kind.

    Tries the HF API first (works with any mirror layout — e.g. ig-magic's
    data/idx_phone.0_part0.parquet split parts), then falls back to the
    classic Kzr0xx-style static pattern (idx_phone.0.parquet … idx_phone.6.parquet).
    """
    files: list[str] = []
    try:
        with httpx.Client(timeout=15) as client:
            resp = client.get(f"https://huggingface.co/api/datasets/{HF_DATASET}")
            resp.raise_for_status()
            files = [s["rfilename"] for s in resp.json().get("siblings", [])]
    except Exception:
        files = []

    matched = sorted(f for f in files if f.endswith(".parquet") and f"idx_{kind}" in f)
    if not matched:
        parquet = sorted(f for f in files if f.endswith(".parquet"))
        if len(parquet) == 1:
            matched = parquet  # single-file dataset → reuse for every index kind
    if not matched:
        matched = [f"idx_{kind}.{i}.parquet" for i in range(7)]  # static fallback
    return [f"{HF_INDEX_BASE}/{f}" for f in matched]

EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
NULLISH = {"NA", "N/A", "NULL", "NONE", "-"}

# ── DuckDB Connection Pool (fix: creation happens OUTSIDE the lock) ────────
_conns: dict[int, duckdb.DuckDBPyConnection] = {}
_conns_lock = threading.Lock()
_thread_local = threading.local()
_next_conn_id = 0
pool = ThreadPoolExecutor(max_workers=PARALLELISM, thread_name_prefix="duck")


def _new_conn() -> duckdb.DuckDBPyConnection:
    con = duckdb.connect()
    con.execute("SET home_directory='/tmp'")
    con.execute("SET extension_directory='/tmp/duckdb_extensions'")
    con.execute("INSTALL parquet; LOAD parquet;")
    con.execute("INSTALL httpfs; LOAD httpfs;")
    # Create sorted index views from remote HF parts
    for kind in INDEX_KINDS:
        view = f"people_{kind}"
        lst = ", ".join(f"'{u}'" for u in _remote_urls(kind))
        con.execute(f"CREATE OR REPLACE VIEW {view} AS SELECT * FROM read_parquet([{lst}])")
    con.execute(f"SET threads = {THREADS_PER_CONN}")
    return con


def _thread_id() -> int:
    """Unique id per thread (no collisions even if connections aren't appended yet)."""
    global _next_conn_id
    tid = getattr(_thread_local, "id", None)
    if tid is None:
        with _conns_lock:
            tid = _next_conn_id
            _next_conn_id += 1
            _thread_local.id = tid
    return tid


def _get_conn() -> duckdb.DuckDBPyConnection:
    tid = _thread_id()
    con = _conns.get(tid)
    if con is None:
        con = _new_conn()  # slow INSTALL/LOAD — kept outside the lock on purpose
        with _conns_lock:
            con = _conns.setdefault(tid, con)
    return con


# ── Data cleaning ───────────────────────────────────────────────────────────
def _clean_value(v: Any) -> Optional[str]:
    if v is None:
        return None
    s = CONTROL_CHARS_RE.sub("", str(v))          # strip null bytes & control chars
    s = re.sub(r"\s+", " ", s).strip()            # collapse whitespace
    if s.upper() in NULLISH:
        return None                               # "NA" / "N/A" / "NULL" → proper null
    return s or None


def _clean_row(row: dict) -> dict:
    return {k: _clean_value(v) for k, v in row.items()}


# ── Dedup & Connected Records ───────────────────────────────────────────────
def _person_key(row: dict) -> tuple:
    ph = (row.get("phoneNumber") or "").strip()
    ad = (row.get("aadharNumber") or "").strip()
    if ph or ad:
        return (ph, ad)
    # name fallback: case-insensitive so "Rahul" == "rahul"
    return (row.get("name") or "").strip().lower(), (row.get("fathersName") or "").strip().lower()


def _connected_numbers(row: dict) -> list[dict]:
    connected, seen = [], set()
    for field in NUMBER_FIELDS:
        raw = row.get(field)
        if raw is None:
            continue
        value = str(raw).strip()
        if not value or value in seen:
            continue
        seen.add(value)
        connected.append({"field": field, "value": value})
    return connected


def _cap_duplicates(rows: list[dict]) -> list[dict]:
    """Keep at most DUPLICATE_CAP rows per person (same phone+aadhaar identity)."""
    seen: dict[tuple, int] = {}
    out = []
    for r in rows:
        k = _person_key(r)
        n = seen.get(k, 0)
        if n < DUPLICATE_CAP:
            seen[k] = n + 1
            record = dict(r)
            record["connected_numbers"] = _connected_numbers(record)
            out.append(record)
    return out


# ── Cache (simple TTL dict, thread-safe) ────────────────────────────────────
_cache: dict[str, tuple[float, dict]] = {}
_cache_lock = threading.Lock()


def _cache_get(key: str) -> Optional[dict]:
    with _cache_lock:
        hit = _cache.get(key)
        if not hit:
            return None
        ts, data = hit
        if time.time() - ts > CACHE_TTL:
            del _cache[key]
            return None
        return data


def _cache_put(key: str, data: dict) -> None:
    with _cache_lock:
        if len(_cache) >= CACHE_MAX:
            oldest = min(_cache, key=lambda k: _cache[k][0])
            del _cache[oldest]
        _cache[key] = (time.time(), data)


# ── Rate limiting (sliding window per IP) ───────────────────────────────────
_rate: dict[str, list[float]] = {}
_rate_lock = threading.Lock()


def _rate_ok(ip: str) -> bool:
    if RATE_LIMIT <= 0:
        return True
    now = time.time()
    with _rate_lock:
        hits = [t for t in _rate.get(ip, []) if now - t < 60]
        if len(hits) >= RATE_LIMIT:
            _rate[ip] = hits
            return False
        hits.append(now)
        _rate[ip] = hits
        return True


# ── Auth ────────────────────────────────────────────────────────────────────
def _check_auth(request: Request) -> None:
    """No-op when ICMR_API_KEY is unset (public mode). Otherwise require a key."""
    if not API_KEY:
        return
    key = request.headers.get("X-API-Key") or request.query_params.get("api_key") or ""
    if not hmac.compare_digest(key, API_KEY):
        raise HTTPException(401, detail="Invalid or missing API key (X-API-Key header or ?api_key=).")


def _check_rate(request: Request) -> None:
    if RATE_LIMIT <= 0:
        return
    ip = request.headers.get("cf-connecting-ip") or (request.client.host if request.client else "unknown")
    if not _rate_ok(ip):
        raise HTTPException(429, detail=f"Rate limit exceeded: max {RATE_LIMIT} requests/min per IP.")


# ── Search Logic ────────────────────────────────────────────────────────────
def _index_view_for(field: str) -> str:
    """Sorted index view for hot fields; everyone else scans people_phone."""
    if field == "phoneNumber" and _idx_ready("phone"):
        return "people_phone"
    if field == "aadharNumber" and _idx_ready("aadhar"):
        return "people_aadhar"
    return "people_phone"


def _run_field_search(field: str, value: str, mode: str, limit: int, fast: bool = False) -> dict:
    if field not in SEARCH_FIELDS:
        raise ValueError(f"Unknown field: {field}. Valid fields: {SEARCH_FIELDS}")
    if mode not in MATCH_MODES:
        raise ValueError(f"Unknown mode: {mode}. Use one of {MATCH_MODES}")

    key = f"f|{field}|{value}|{mode}|{limit}|{fast}"
    hit = _cache_get(key)
    if hit is not None:
        out = dict(hit)
        out["cached"] = True
        return out

    start = time.perf_counter()
    v = value.replace("'", "''")
    c = _col(field)  # schema-mapped column name
    cols = f"name, {_col('phoneNumber')}, {_col('aadharNumber')}, {_col('otherNumber')}" if fast else "*"
    view = _index_view_for(field)

    if mode == "exact":
        sql = f"SELECT {cols} FROM {view} WHERE {c} = '{v}' LIMIT {limit * DUPLICATE_CAP + 20}"
    elif mode == "contains":
        v2 = v.replace("%", r"\%").replace("_", r"\_")
        sql = (f"SELECT {cols} FROM {view} WHERE {c} ILIKE '%{v2}%' "
               f"ESCAPE '\\' LIMIT {limit * DUPLICATE_CAP + 20}")
    else:  # prefix
        v2 = v.replace("%", r"\%").replace("_", r"\_")
        sql = (f"SELECT {cols} FROM {view} WHERE {c} LIKE '{v2}%' "
               f"ESCAPE '\\' LIMIT {limit * DUPLICATE_CAP + 20}")

    con = _get_conn()
    rows = con.execute(sql).fetchall()
    col_names = [d[0] for d in con.description]
    results = _cap_duplicates([_normalize_row(dict(zip(col_names, r))) for r in rows])[:limit]

    out = {
        "field": field, "value": value, "mode": mode, "fast": fast,
        "count": len(results), "results": results, "cached": False,
        "elapsed_ms": round((time.perf_counter() - start) * 1000, 1),
    }
    _cache_put(key, out)
    return out


def _detect_type(q: str) -> str:
    """Classify a query so /search can route it correctly."""
    if EMAIL_RE.match(q):
        return "email"
    if q.isdigit():
        if len(q) == 12:
            return "aadhaar"
        if 10 <= len(q) <= 13:
            return "phone"
        return "number"
    return "name"


def _unified_search(q: str, limit: int = 10, mode: str = "auto", fast: bool = False) -> dict:
    """Smart unified search: detects phone / Aadhaar / email / name and searches accordingly."""
    q = q.strip()
    key = f"u|{q}|{limit}|{mode}|{fast}"
    hit = _cache_get(key)
    if hit is not None:
        out = dict(hit)
        out["cached"] = True
        return out

    start = time.perf_counter()
    dtype = _detect_type(q)

    if mode == "auto":
        mode = "exact" if dtype in ("phone", "aadhaar", "number") else "contains"
    if mode not in MATCH_MODES:
        mode = "exact"

    all_rows: list[dict] = []
    searched: list[str] = []

    if dtype in ("phone", "aadhaar", "number"):
        # phone index first (fast); Aadhaar only if phone found nothing (base behaviour, kept)
        r = _run_field_search("phoneNumber", q, mode, limit, fast)
        all_rows.extend(r["results"])
        searched.append("phoneNumber")
        if not all_rows and mode == "exact" and _idx_ready("aadhar"):
            r = _run_field_search("aadharNumber", q, mode, limit, fast)
            all_rows.extend(r["results"])
            searched.append("aadharNumber")
        if not all_rows:
            # contains fallback handles +91 / 91-prefix / spaces / dashes
            r = _run_field_search("phoneNumber", q, "contains", limit, fast)
            all_rows.extend(r["results"])
            searched.append("phoneNumber(contains-fallback)")
    else:
        # name / email / free text → contains (or prefix/exact if requested) on text fields
        for f in ("name", "fathersName"):
            r = _run_field_search(f, q, mode, limit, fast)
            all_rows.extend(r["results"])
            searched.append(f)

    all_rows = _cap_duplicates(all_rows)[:limit]
    out = {
        "query": q, "detected_type": dtype, "match": mode,
        "searched_fields": searched, "fast": fast,
        "count": len(all_rows), "results": all_rows, "cached": False,
        "elapsed_ms": round((time.perf_counter() - start) * 1000, 1),
    }
    _cache_put(key, out)
    return out


# ── FastAPI ─────────────────────────────────────────────────────────────────
async def _pinger():
    """Ping /health every 2 min — keeps connections warm. NOTE: Render free-tier
    sleep is based on EXTERNAL traffic, so pair this with an external uptime
    monitor (UptimeRobot / cron-job.org) hitting the public /health."""
    port = os.getenv("PORT", "7860")
    url = f"http://localhost:{port}/health"
    async with httpx.AsyncClient(timeout=10) as client:
        while True:
            await asyncio.sleep(120)
            try:
                resp = await client.get(url)
                print(f"[Pinger] {resp.status_code} at t={asyncio.get_running_loop().time():.0f}s")
            except Exception as e:
                print(f"[Pinger] error: {e}")


@asynccontextmanager
async def lifespan(app: FastAPI):
    task = asyncio.create_task(_pinger())
    yield
    task.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await task


fastapi_app = FastAPI(
    title="ICMR + HITEK Search API (upgraded)",
    description="DuckDB-backed search over 2.5B records — phone, Aadhaar, email, name & more.",
    version="2.0",
    lifespan=lifespan,
)


@fastapi_app.middleware("http")
async def security_headers(request: Request, call_next):
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "no-referrer"
    return response


class BatchQuery(BaseModel):
    """Flexible: value can come as q / query / mobile / value."""
    q: Optional[str] = None
    query: Optional[str] = None
    mobile: Optional[str] = None
    value: Optional[str] = None
    field: Optional[str] = None
    mode: Optional[str] = None
    limit: Optional[int] = Field(None, ge=1, le=1000)


class BatchRequest(BaseModel):
    queries: list[BatchQuery]
    limit: int = Field(10, ge=1, le=1000)


@fastapi_app.get("/")
def root():
    return {
        "app": "ICMR + HITEK Search API",
        "version": "2.0",
        "records": 2_504_793_870,
        "indexes": {"phone": _idx_ready("phone"), "aadhar": _idx_ready("aadhar")},
        "index_source": INDEX_SOURCE,
        "hf_dataset": HF_DATASET,
        "columns": SEARCH_FIELDS,
        "modes": MATCH_MODES,
        "auth_enabled": bool(API_KEY),
        "rate_limit_per_min": RATE_LIMIT,
        "cache_ttl_s": CACHE_TTL,
        "docs": "/docs",
        "ui": "/ui",
        "developer": "base by @kzr0x | channel @api_wallah — upgraded fork",
    }


@fastapi_app.get("/health")
def health():
    return {
        "status": "ok",
        "raw_database_required": False,
        "indexes": {"phone": _idx_ready("phone"), "aadhar": _idx_ready("aadhar")},
        "index_source": INDEX_SOURCE,
        "hf_dataset": HF_DATASET,
        "auth_enabled": bool(API_KEY),
        "cache_entries": len(_cache),
    }


@fastapi_app.get("/search")
async def search(
    request: Request,
    q: Optional[str] = Query(None),
    mobile: Optional[str] = Query(None),
    field: Optional[str] = Query(None),
    mode: str = Query("auto", pattern="^(auto|exact|contains|prefix)$"),
    limit: int = Query(10, ge=1, le=1000),
    fast: bool = Query(False, description="Summary mode: fewer columns → faster remote scans"),
    pretty: bool = Query(True),
):
    _check_auth(request)
    _check_rate(request)
    q_val = (q or mobile or "").strip()
    if not q_val:
        raise HTTPException(422, "Provide q or mobile")

    loop = asyncio.get_running_loop()
    if field:
        if field not in SEARCH_FIELDS:
            raise HTTPException(400, f"Unknown field '{field}'. Valid: {SEARCH_FIELDS}")
        m = mode
        if m == "auto":
            m = "exact" if field in ("phoneNumber", "aadharNumber") else "contains"
        data = await loop.run_in_executor(pool, _run_field_search, field, q_val, m, limit, fast)
    else:
        data = await loop.run_in_executor(pool, _unified_search, q_val, limit, mode, fast)

    result = {"success": bool(data["count"]), "number": q_val, "total": data["count"], **data}
    content = json.dumps(result, indent=2 if pretty else None, ensure_ascii=False)
    return Response(content=content, media_type="application/json")


@fastapi_app.post("/search/parallel")
async def search_parallel(request: Request, req: BatchRequest):
    """Run up to 50 searches in parallel. One bad query never kills the batch."""
    _check_auth(request)
    _check_rate(request)
    if not req.queries:
        raise HTTPException(400, "queries must not be empty")
    if len(req.queries) > 50:
        raise HTTPException(400, "max 50 queries per batch")

    loop = asyncio.get_running_loop()

    async def one(item: BatchQuery) -> dict:
        value = next(
            (v.strip() for v in (item.q, item.query, item.mobile, item.value) if v and v.strip()),
            None,
        )
        if not value:
            return {"error": "Missing value — provide q, query, mobile or value"}
        field = item.field or ("phoneNumber" if value.isdigit() else "name")
        if field not in SEARCH_FIELDS:
            return {"error": f"Unknown field: {field}. Valid: {SEARCH_FIELDS}", "field": field}
        mode = item.mode if item.mode in MATCH_MODES else (
            "exact" if field in ("phoneNumber", "aadharNumber") else "contains"
        )
        limit = item.limit or req.limit
        try:
            return await loop.run_in_executor(pool, _run_field_search, field, value, mode, limit)
        except Exception as exc:  # isolate failures per query
            return {"error": str(exc), "field": field, "value": value}

    results = await asyncio.gather(*(one(i) for i in req.queries))
    payload = {"searches": len(req.queries), "results": list(results)}
    return Response(content=json.dumps(payload, indent=2, ensure_ascii=False),
                    media_type="application/json")


# ── Gradio UI ───────────────────────────────────────────────────────────────
FIELD_LABELS = [
    ("name", "Name"),
    ("fathersName", "Father's Name"),
    ("phoneNumber", "Phone Number"),
    ("aadharNumber", "Aadhaar / ID"),
    ("otherNumber", "Other Number"),
    ("address", "Address"),
    ("district", "District"),
    ("town", "Town"),
    ("state", "State"),
    ("pincode", "Pincode"),
    ("source", "Source"),
]

MODE_MAP = {"Auto": "auto", "Exact": "exact", "Starts with": "prefix", "Contains": "contains"}


def format_result(row: dict) -> str:
    """Format a single result record as readable Markdown."""
    lines = []
    for field, label in FIELD_LABELS:
        val = row.get(field)
        if val:
            lines.append(f"**{label}:** {val}")
    cn = row.get("connected_numbers", [])
    if cn:
        lines.append("**Connected:** " + ", ".join(f"{c['field']}={c['value']}" for c in cn))
    return "\n\n".join(lines) if lines else "*(empty record)*"


def search_ui(query: str, limit: int, mode: str, fast: bool) -> str:
    """Main Gradio search function."""
    if not query or not query.strip():
        return "⚠️ Kuch toh search karo — phone, Aadhaar, email, ya name daalo."
    q = query.strip()
    try:
        data = _unified_search(q, int(limit), mode=MODE_MAP.get(mode, "auto"), fast=bool(fast))
    except Exception as e:
        return f"❌ Error: {str(e)}"

    count = data["count"]
    results = data["results"]
    searched = ", ".join(data.get("searched_fields", []))
    badges = f"`{data.get('detected_type', '?')}` · `{data.get('match', '?')}` · {data.get('elapsed_ms', '?')} ms"
    if data.get("cached"):
        badges += " · ⚡cached"

    if not results:
        return (f"🔍 **Query:** `{q}` — {badges}\n"
                f"**Searched:** {searched}\n\n"
                f"❌ **No data found.**")

    header = f"🔍 **Query:** `{q}` — {badges}\n**Found:** {count} results | **Searched:** {searched}\n\n---\n\n"
    parts = [f"### Result {i}\n{format_result(row)}" for i, row in enumerate(results, 1)]
    return header + "\n\n---\n\n".join(parts)


def build_ui():
    with gr.Blocks(
        title="ICMR + HITEK Search API",
        theme=gr.themes.Soft(),
        css="""
        .main-title { text-align: center; margin-bottom: 0; }
        .subtitle { text-align: center; color: #666; margin-top: 0; }
        .footer { text-align: center; color: #888; margin-top: 20px; }
        """
    ) as demo:
        gr.Markdown("# 🔍 ICMR + HITEK Search API", elem_classes="main-title")
        gr.Markdown(
            "Search **2.5 billion records** — phone, Aadhaar, email, name, address & more",
            elem_classes="subtitle",
        )

        with gr.Row():
            query_input = gr.Textbox(
                label="Search Query",
                placeholder="Phone number, Aadhaar, email, ya name daalo...",
                lines=1, scale=3,
            )
            mode_dd = gr.Dropdown(
                choices=list(MODE_MAP.keys()), value="Auto",
                label="Match Mode", scale=1,
            )
            limit_slider = gr.Slider(
                minimum=1, maximum=50, value=10, step=1,
                label="Max Results", scale=1,
            )
        fast_chk = gr.Checkbox(label="⚡ Superfast summary (fewer columns, quicker scans)", value=False)

        search_btn = gr.Button("🔍 Search", variant="primary", size="lg")
        output = gr.Markdown(label="Results")

        inputs = [query_input, limit_slider, mode_dd, fast_chk]
        search_btn.click(fn=search_ui, inputs=inputs, outputs=output)
        query_input.submit(fn=search_ui, inputs=inputs, outputs=output)

        gr.Markdown("---")
        with gr.Accordion("📡 API Info", open=False):
            gr.Markdown("""
**Endpoints:**
- `GET /search?q=<number|name|email>` — Unified search (auto-detects type)
- `GET /search?mobile=<number>` — Phone alias
- `GET /search?field=district&q=Panipat&mode=exact` — Single-field search
- `GET /search?q=ram&mode=prefix&fast=true` — Prefix + summary mode
- `POST /search/parallel` — Batch up to 50 queries (`{"queries": [{"q": "9876543210"}, ...]}`)
- `GET /health` — Health check | `GET /docs` — Swagger UI

**Modes:** `exact` · `contains` · `prefix` (new) · `auto`

**Source:** [HF Dataset](https://huggingface.co/datasets/Kzr0xx/icrm-hitek-full-db-mixed)
""")

        gr.Markdown(
            "---\n"
            "<div class='footer'>"
            "👨‍💻 **Base:** @kzr0x (channel @api_wallah)  |  **Upgraded fork v2.0**"
            "</div>",
            elem_classes="footer",
        )

    return demo


# ── Mount Gradio UI at /ui (base mounted at "/" where JSON shadowed it) ─────
demo = build_ui()
app = gr.mount_gradio_app(fastapi_app, demo, path="/ui")
