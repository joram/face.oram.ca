"""Face -> 3D API. Collects photos into jobs (Postgres-backed); a separate GPU worker consumes them."""
import hmac, io, json, os, re, secrets
from contextlib import asynccontextmanager
from pathlib import Path

import psycopg
from fastapi import Cookie, Depends, FastAPI, Header, HTTPException, Query, Request, Response, UploadFile, File
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb
from psycopg_pool import ConnectionPool
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parent.parent
DATA = Path(os.environ.get("DATA_DIR", ROOT / "data"))
DB_URL = os.environ.get("DATABASE_URL", "postgresql://face:face@127.0.0.1:5433/face")
API_KEY = os.environ.get("WORKER_API_KEY", "")
COOKIE_SECURE = os.environ.get("COOKIE_SECURE", "0") == "1"
WEB = Path(os.environ.get("WEB_DIR", ROOT / "web"))

REQUIRED = ("center", "turn_left", "turn_right")          # needed to submit
YAWS = ("yaw_p20", "yaw_p40", "yaw_n20", "yaw_n40")        # intermediate head turns (+ = person's left), used for texturing
PHOTOS = REQUIRED + YAWS + ("up", "down")                   # extras are stored for later use
RESULTS = ("stl", "glb", "obj")
MAX_UPLOAD = 12 * 1024 * 1024
STALE_SECONDS = 120
MAX_ATTEMPTS = 3
EMAIL_RE = re.compile(r"^[^@\s]{1,64}@[^@\s]{1,255}\.[^@\s]{2,}$")

pool: ConnectionPool


@asynccontextmanager
async def lifespan(app):
    global pool
    if not API_KEY:
        raise RuntimeError("WORKER_API_KEY must be set")
    DATA.mkdir(parents=True, exist_ok=True)
    pool = ConnectionPool(DB_URL, min_size=1, max_size=8, kwargs={"row_factory": dict_row}, open=True)
    with pool.connection() as c:
        c.execute((Path(__file__).parent / "schema.sql").read_text())
    yield
    pool.close()


app = FastAPI(title="Face to 3D", lifespan=lifespan)


# ---------- helpers ----------
def slug(email: str | None) -> str:
    if not email:
        return ""
    s = re.sub(r"[^a-z0-9@._-]", "_", email.lower()).lstrip(".")
    return "_" + s[:80]


def folder_name(job_id, email):
    return f"{job_id}{slug(email)}"


def job_dir(job) -> Path:
    d = (DATA / job["folder"]).resolve()
    if DATA.resolve() not in d.parents:
        raise HTTPException(500, "bad folder")
    return d


def public(job, files=()):
    j = {k: job[k] for k in ("id", "status", "progress", "message", "error", "params",
                             "created_at", "submitted_at", "finished_at", "emailed_at", "email_error")}
    j["id"] = str(j["id"])
    j["files"] = sorted(files)
    return j


def get_session(sid: str | None = Cookie(None)):
    if not sid:
        raise HTTPException(401, "no session")
    with pool.connection() as c:
        s = c.execute("select * from sessions where id=%s", (sid,)).fetchone()
    if not s:
        raise HTTPException(401, "unknown session")
    return s


def own_job(job_id: str, session=Depends(get_session)):
    with pool.connection() as c:
        try:
            job = c.execute("select * from jobs where id=%s and session_id=%s", (job_id, session["id"])).fetchone()
        except psycopg.errors.InvalidTextRepresentation:
            job = None
    if not job:
        raise HTTPException(404, "no such job")
    return job


def require_worker(x_api_key: str | None = Header(None)):
    if not x_api_key or not hmac.compare_digest(x_api_key, API_KEY):
        raise HTTPException(401, "bad api key")


def files_of(job_id, kind=None):
    with pool.connection() as c:
        rows = c.execute("select name from job_files where job_id=%s" + (" and kind=%s" if kind else ""),
                         (job_id, kind) if kind else (job_id,)).fetchall()
    return [r["name"] for r in rows]


async def save_stream(request: Request, dest: Path, limit: int):
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    n = 0
    with open(tmp, "wb") as f:
        async for chunk in request.stream():
            n += len(chunk)
            if n > limit:
                tmp.unlink(missing_ok=True)
                raise HTTPException(413, "too large")
            f.write(chunk)
    tmp.replace(dest)
    return n


# ---------- sessions ----------
@app.post("/api/session")
def new_session(response: Response, sid: str | None = Cookie(None)):
    with pool.connection() as c:
        if sid and c.execute("select 1 from sessions where id=%s", (sid,)).fetchone():
            return {"session": "existing"}
        sid = secrets.token_urlsafe(32)
        c.execute("insert into sessions(id) values (%s)", (sid,))
    response.set_cookie("sid", sid, max_age=30 * 86400, httponly=True, samesite="lax", secure=COOKIE_SECURE)
    return {"session": "new"}


@app.get("/api/session")
def read_session(session=Depends(get_session)):
    with pool.connection() as c:
        jobs = c.execute("select * from jobs where session_id=%s order by created_at desc limit 20",
                         (session["id"],)).fetchall()
    return {"email": session["email"], "jobs": [public(j) for j in jobs]}


class EmailIn(BaseModel):
    email: str


@app.put("/api/session/email")
def set_email(body: EmailIn, session=Depends(get_session)):
    email = body.email.strip()
    if len(email) > 254 or not EMAIL_RE.match(email):
        raise HTTPException(422, "invalid email")
    with pool.connection() as c:
        c.execute("update sessions set email=%s, email_set_at=now() where id=%s", (email, session["id"]))
        # jobs the worker hasn't started yet move to <job id>_<email> folders
        for j in c.execute("select * from jobs where session_id=%s and status in ('collecting','queued')",
                           (session["id"],)).fetchall():
            new = folder_name(j["id"], email)
            if new != j["folder"]:
                old = DATA / j["folder"]
                if old.exists():
                    old.rename(DATA / new)
                c.execute("update jobs set folder=%s where id=%s", (new, j["id"]))
    return {"email": email}


# ---------- jobs (browser side) ----------
@app.post("/api/jobs")
def create_job(session=Depends(get_session)):
    with pool.connection() as c:
        row = c.execute("select gen_random_uuid() as id").fetchone()
        jid = row["id"]
        folder = folder_name(jid, session["email"])
        c.execute("insert into jobs(id, session_id, access_token, folder) values (%s,%s,%s,%s)",
                  (jid, session["id"], secrets.token_urlsafe(24), folder))
        job = c.execute("select * from jobs where id=%s", (jid,)).fetchone()
    (DATA / folder / "photos").mkdir(parents=True, exist_ok=True)
    return public(job)


@app.put("/api/jobs/{job_id}/photos/{name}")
async def put_photo(name: str, request: Request, job=Depends(own_job), x_capture_meta: str | None = Header(None)):
    if name not in PHOTOS:
        raise HTTPException(404, "unknown photo name")
    if job["status"] != "collecting":
        raise HTTPException(409, "job already submitted")
    raw = await request.body()
    if len(raw) > MAX_UPLOAD:
        raise HTTPException(413, "too large")
    try:
        img = Image.open(io.BytesIO(raw)).convert("RGB")   # re-encoding also strips metadata
    except Exception:
        raise HTTPException(400, "not a valid image")
    img.thumbnail((2560, 2560))
    path = job_dir(job) / "photos" / f"{name}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path)
    meta = None
    if x_capture_meta and len(x_capture_meta) < 2000:
        try:
            meta = json.loads(x_capture_meta)
            meta = meta if isinstance(meta, dict) else None
        except ValueError:
            meta = None
    with pool.connection() as c:
        c.execute("""insert into job_files(job_id,name,kind,bytes,meta) values (%s,%s,'photo',%s,%s)
                     on conflict (job_id,name) do update set bytes=excluded.bytes, meta=excluded.meta, created_at=now()""",
                  (job["id"], name, path.stat().st_size, Jsonb(meta) if meta else None))
    return {"name": name}


class SubmitIn(BaseModel):
    steps: int = 5
    resolution: int = 320
    ensemble: int = 5      # >= 3: run the model that many times, align on the face and fuse
    texture: bool = True   # colour the mesh from the capture photos (GLB)


@app.post("/api/jobs/{job_id}/submit")
def submit(body: SubmitIn, job=Depends(own_job)):
    have = set(files_of(job["id"], "photo"))
    missing = [n for n in REQUIRED if n not in have]
    if missing:
        raise HTTPException(422, f"missing photos: {', '.join(missing)}")
    params = {"steps": max(3, min(body.steps, 50)), "resolution": max(128, min(body.resolution, 384)),
              "ensemble": 1 if body.ensemble < 3 else min(body.ensemble, 7),
              "texture": body.texture}
    with pool.connection() as c:
        r = c.execute("""update jobs set status='queued', params=%s, submitted_at=now(), message='Waiting for a worker'
                         where id=%s and status='collecting' returning *""", (Jsonb(params), job["id"])).fetchone()
    if not r:
        raise HTTPException(409, "job already submitted")
    return public(r, have)


@app.get("/api/jobs/{job_id}")
def read_job(job_id: str, t: str | None = Query(None), sid: str | None = Cookie(None)):
    job = job_for_read(job_id, t, sid)
    return public(job, files_of(job["id"]))


def job_for_read(job_id, token, sid):
    with pool.connection() as c:
        try:
            job = c.execute("select * from jobs where id=%s", (job_id,)).fetchone()
        except psycopg.errors.InvalidTextRepresentation:
            job = None
    ok = job and ((token and hmac.compare_digest(token, job["access_token"])) or (sid and sid == job["session_id"]))
    if not ok:
        raise HTTPException(404, "no such job")
    return job


@app.get("/api/jobs/{job_id}/files/{name}")
def read_file(job_id: str, name: str, t: str | None = Query(None), sid: str | None = Cookie(None)):
    job = job_for_read(job_id, t, sid)
    if name in RESULTS:
        p = job_dir(job) / f"result.{name}"
    elif name in PHOTOS and sid == job["session_id"]:   # photos: owner only, never via the emailed token
        p = job_dir(job) / "photos" / f"{name}.png"
    else:
        raise HTTPException(404)
    if not p.exists():
        raise HTTPException(404, "not available")
    return FileResponse(p, filename=f"face-{str(job['id'])[:8]}{p.suffix}" if name in RESULTS else None)


# ---------- worker side (shared API key) ----------
@app.post("/api/worker/claim", dependencies=[Depends(require_worker)])
def claim(worker_id: str = Query(...), response: Response = None):
    with pool.connection() as c:
        # recover jobs whose worker went quiet
        c.execute("""update jobs set status = case when attempts >= %s then 'failed' else 'queued' end,
                            error = case when attempts >= %s then 'worker lost' else error end,
                            message = 'Requeued after worker timeout', worker_id = null
                     where status='running' and heartbeat_at < now() - make_interval(secs => %s)""",
                  (MAX_ATTEMPTS, MAX_ATTEMPTS, STALE_SECONDS))
        job = c.execute("""update jobs set status='running', worker_id=%s, claimed_at=now(), heartbeat_at=now(),
                                  attempts=attempts+1, progress=0, message='Claimed by worker'
                           where id = (select id from jobs where status='queued'
                                       order by submitted_at for update skip locked limit 1)
                           returning *""", (worker_id,)).fetchone()
        if not job:
            return Response(status_code=204)
        email = c.execute("select email from sessions where id=%s", (job["session_id"],)).fetchone()["email"]
    return {"id": str(job["id"]), "params": job["params"], "email": email, "access_token": job["access_token"],
            "photos": files_of(job["id"], "photo"), "meta": photo_meta(job["id"])}


def photo_meta(job_id):
    with pool.connection() as c:
        rows = c.execute("select name, meta from job_files where job_id=%s and kind='photo'", (job_id,)).fetchall()
    return {r["name"]: r["meta"] for r in rows if r["meta"]}


def worker_job(job_id: str, worker_id: str):
    with pool.connection() as c:
        job = c.execute("select * from jobs where id=%s", (job_id,)).fetchone()
    if not job or job["status"] != "running" or job["worker_id"] != worker_id:
        raise HTTPException(409, "job is not running on this worker")
    return job


@app.get("/api/worker/jobs/{job_id}/photos/{name}", dependencies=[Depends(require_worker)])
def worker_photo(job_id: str, name: str, worker_id: str = Query(...)):
    job = worker_job(job_id, worker_id)
    p = job_dir(job) / "photos" / f"{name}.png"
    if name not in PHOTOS or not p.exists():
        raise HTTPException(404)
    return FileResponse(p)


class ProgressIn(BaseModel):
    worker_id: str
    progress: float
    message: str = ""


@app.post("/api/worker/jobs/{job_id}/progress", dependencies=[Depends(require_worker)])
def worker_progress(job_id: str, body: ProgressIn):
    worker_job(job_id, body.worker_id)
    with pool.connection() as c:
        c.execute("update jobs set progress=%s, message=%s, heartbeat_at=now() where id=%s",
                  (max(0.0, min(body.progress, 1.0)), body.message[:200], job_id))
    return {"ok": True}


@app.put("/api/worker/jobs/{job_id}/files/{name}", dependencies=[Depends(require_worker)])
async def worker_put_file(job_id: str, name: str, request: Request, worker_id: str = Query(...)):
    job = worker_job(job_id, worker_id)
    if name not in RESULTS:
        raise HTTPException(404)
    n = await save_stream(request, job_dir(job) / f"result.{name}", 200 * 1024 * 1024)
    with pool.connection() as c:
        c.execute("""insert into job_files(job_id,name,kind,bytes) values (%s,%s,'result',%s)
                     on conflict (job_id,name) do update set bytes=excluded.bytes, created_at=now()""",
                  (job["id"], name, n))
    return {"bytes": n}


class DoneIn(BaseModel):
    worker_id: str
    ok: bool
    error: str | None = None
    emailed: bool = False
    email_error: str | None = None


@app.post("/api/worker/jobs/{job_id}/finish", dependencies=[Depends(require_worker)])
def worker_finish(job_id: str, body: DoneIn):
    worker_job(job_id, body.worker_id)
    with pool.connection() as c:
        c.execute("""update jobs set status=%s, progress=case when %s then 1 else progress end, error=%s,
                            message=%s, finished_at=now(),
                            emailed_at=case when %s then now() else null end, email_error=%s
                     where id=%s""",
                  ("done" if body.ok else "failed", body.ok, (body.error or "")[:500] or None,
                   "Done" if body.ok else "Failed", body.emailed, (body.email_error or "")[:300] or None, job_id))
    return {"ok": True}


@app.get("/api/health")
def health():
    with pool.connection() as c:
        q = c.execute("select status, count(*) n from jobs group by status").fetchall()
    return {"ok": True, "jobs": {r["status"]: r["n"] for r in q}}


if WEB.is_dir():   # dev convenience; in production the face-web (nginx) image serves the UI
    app.mount("/", StaticFiles(directory=WEB, html=True), name="web")
