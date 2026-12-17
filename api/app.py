"""Face -> 3D API. Collects photos into jobs (Postgres-backed); a separate GPU worker consumes them."""
import hashlib, hmac, io, json, os, re, secrets, shutil, time
from itertools import zip_longest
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
ADMIN_PASSWORD = os.environ.get("ADMIN_PASSWORD", "")      # empty = admin disabled
COOKIE_SECURE = os.environ.get("COOKIE_SECURE", "0") == "1"
WEB = Path(os.environ.get("WEB_DIR", ROOT / "web"))

REQUIRED = ("center", "turn_left", "turn_right")          # needed to submit
YAWS = ("yaw_p20", "yaw_p40", "yaw_n20", "yaw_n40")        # intermediate head turns (+ = person's left), used for texturing
PHOTOS = REQUIRED + YAWS + ("up", "down")                   # extras are stored for later use
RESULTS = ("stl", "glb", "obj")
MAX_AGG_SETS = 40                                          # capture sets fused in one aggregate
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


@app.get("/api/jobs")
def list_jobs(session=Depends(get_session)):
    """every job of this session (the /jobs.html page); other people's jobs are never visible"""
    with pool.connection() as c:
        jobs = c.execute("select * from jobs where session_id=%s order by created_at desc limit 500", (session["id"],)).fetchall()
        files = {}
        for r in c.execute("select f.job_id, f.name, f.kind from job_files f join jobs j on j.id=f.job_id where j.session_id=%s", (session["id"],)).fetchall():
            files.setdefault(str(r["job_id"]), []).append((r["name"], r["kind"]))
    out = []
    for j in jobs:
        f = files.get(str(j["id"]), [])
        out.append({**public(j, [n for n, k in f if k == "result"]), "photos": sorted(n for n, k in f if k == "photo")})
    return {"email": session["email"], "jobs": out}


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
        row = c.execute("select email from sessions where id=%s", (job["session_id"],)).fetchone() if job["session_id"] else None
        email = row["email"] if row else None
    out = {"id": str(job["id"]), "params": job["params"], "email": email, "access_token": job["access_token"],
           "photos": files_of(job["id"], "photo"), "meta": photo_meta(job["id"])}
    if job["kind"] in ("aggregate", "merge"):     # source scans (aggregate: capture sets; merge: finished models), primary first
        out["sources"] = [{"id": sid, "photos": files_of(sid, "photo"), "results": files_of(sid, "result"), "meta": photo_meta(sid)}
                          for sid in (x["job"] for x in job["params"].get("sources", []))]
    return out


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
def worker_photo(job_id: str, name: str, worker_id: str = Query(...), src: str | None = Query(None)):
    job = worker_job(job_id, worker_id)
    if src:                            # aggregate job: photos live in the source capture jobs listed in its params
        if job["kind"] not in ("aggregate", "merge") or src not in [x["job"] for x in job["params"].get("sources", [])]:
            raise HTTPException(404)
        with pool.connection() as c:
            job = c.execute("select * from jobs where id=%s", (src,)).fetchone()
    p = job_dir(job) / "photos" / f"{name}.png"
    if name not in PHOTOS or not p.exists():
        raise HTTPException(404)
    return FileResponse(p)


@app.get("/api/worker/jobs/{job_id}/results/{name}", dependencies=[Depends(require_worker)])
def worker_result(job_id: str, name: str, worker_id: str = Query(...), src: str = Query(...)):
    """a merge job reads the finished models of its source scans"""
    job = worker_job(job_id, worker_id)
    if job["kind"] != "merge" or src not in [x["job"] for x in job["params"].get("sources", [])] or name not in RESULTS:
        raise HTTPException(404)
    with pool.connection() as c:
        srcjob = c.execute("select * from jobs where id=%s", (src,)).fetchone()
    p = job_dir(srcjob) / f"result.{name}"
    if not p.exists():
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



# ---------- admin (password in ADMIN_PASSWORD; signed cookie) ----------
ADMIN_TTL = 12 * 3600
_fails: list[float] = []


def _admin_key():
    return hashlib.sha256(f"admin|{API_KEY}|{ADMIN_PASSWORD}".encode()).digest()


def _admin_token():
    exp = str(int(time.time()) + ADMIN_TTL)
    return f"{exp}.{hmac.new(_admin_key(), exp.encode(), 'sha256').hexdigest()}"


def require_admin(adm: str | None = Cookie(None)):
    if ADMIN_PASSWORD and adm and "." in adm:
        exp, sig = adm.split(".", 1)
        if exp.isdigit() and int(exp) > time.time() and hmac.compare_digest(sig, hmac.new(_admin_key(), exp.encode(), "sha256").hexdigest()):
            return True
    raise HTTPException(401, "admin login required")


class LoginIn(BaseModel):
    password: str


@app.post("/api/admin/login")
def admin_login(body: LoginIn, response: Response):
    now = time.time()
    _fails[:] = [t for t in _fails if now - t < 300]
    if not ADMIN_PASSWORD:
        raise HTTPException(503, "admin disabled")
    if len(_fails) >= 8:                                   # crude global throttle: 8 bad tries per 5 minutes
        raise HTTPException(429, "too many attempts, wait a few minutes")
    if not hmac.compare_digest(hashlib.sha256(body.password.encode()).digest(), hashlib.sha256(ADMIN_PASSWORD.encode()).digest()):
        _fails.append(now)
        raise HTTPException(401, "wrong password")
    response.set_cookie("adm", _admin_token(), max_age=ADMIN_TTL, httponly=True, samesite="strict", secure=COOKIE_SECURE, path="/")
    return {"ok": True}


@app.post("/api/admin/logout")
def admin_logout(response: Response):
    response.delete_cookie("adm", path="/")
    return {"ok": True}


@app.get("/api/admin/me", dependencies=[Depends(require_admin)])
def admin_me():
    return {"ok": True}


PUB = "left(encode(sha256(convert_to(s.id,'UTF8')),'hex'),16)"     # opaque session handle (the real id is the user's cookie secret)


def _sid(c, pub: str):
    r = c.execute(f"select s.id from sessions s where {PUB}=%s", (pub,)).fetchone()
    if not r:
        raise HTTPException(404, "no such session")
    return r["id"]


def _admin_job(j, files=()):
    out = public(j, files)
    out["token"] = j["access_token"]
    return out


@app.get("/api/admin/overview", dependencies=[Depends(require_admin)])
def admin_overview():
    with pool.connection() as c:
        sessions = c.execute(f"""select {PUB} as id, s.email, s.created_at, gm.group_id from sessions s
                                 left join group_members gm on gm.session_id=s.id order by s.created_at desc""").fetchall()
        jobs = c.execute(f"""select j.*, {PUB} as spub from jobs j join sessions s on s.id=j.session_id
                             order by j.created_at desc""").fetchall()
        groups = c.execute("select * from groups order by created_at").fetchall()
        aggs = c.execute("select * from jobs where kind='aggregate' order by created_at desc").fetchall()
        merges = c.execute("select * from jobs where kind='merge' order by created_at desc").fetchall()
        files = {}
        for r in c.execute("select job_id, name, kind from job_files").fetchall():
            files.setdefault(str(r["job_id"]), []).append((r["name"], r["kind"]))
    by_s = {}
    for j in jobs:
        f = files.get(str(j["id"]), [])
        by_s.setdefault(j["spub"], []).append({**_admin_job(j, [n for n, k in f if k == "result"]),
                                               "photos": sorted(n for n, k in f if k == "photo")})
    return {
        "merges": [_admin_job(m, [n for n, k in files.get(str(m["id"]), []) if k == "result"]) for m in merges],
        "sessions": [{"id": s["id"], "email": s["email"], "created_at": s["created_at"], "group_id": str(s["group_id"]) if s["group_id"] else None,
                      "jobs": by_s.get(s["id"], [])} for s in sessions],
        "groups": [{"id": str(g["id"]), "name": g["name"], "created_at": g["created_at"],
                    "aggregates": [_admin_job(a, [n for n, k in files.get(str(a["id"]), []) if k == "result"]) for a in aggs if str(a["group_id"]) == str(g["id"])]}
                   for g in groups],
    }


class GroupIn(BaseModel):
    name: str
    sessions: list[str] = []


@app.post("/api/admin/groups", dependencies=[Depends(require_admin)])
def admin_group_create(body: GroupIn):
    name = body.name.strip()[:80]
    if not name:
        raise HTTPException(422, "name required")
    with pool.connection() as c:
        gid = c.execute("insert into groups(name) values (%s) returning id", (name,)).fetchone()["id"]
        for pub in body.sessions[:200]:
            c.execute("insert into group_members(session_id, group_id) values (%s,%s) on conflict (session_id) do update set group_id=excluded.group_id",
                      (_sid(c, pub), gid))
    return {"id": str(gid)}


class MembersIn(BaseModel):
    sessions: list[str]


@app.post("/api/admin/groups/{gid}/members", dependencies=[Depends(require_admin)])
def admin_group_add(gid: str, body: MembersIn):
    with pool.connection() as c:
        if not c.execute("select 1 from groups where id=%s", (gid,)).fetchone():
            raise HTTPException(404, "no such group")
        for pub in body.sessions[:200]:
            c.execute("insert into group_members(session_id, group_id) values (%s,%s) on conflict (session_id) do update set group_id=excluded.group_id",
                      (_sid(c, pub), gid))
    return {"ok": True}


@app.post("/api/admin/ungroup", dependencies=[Depends(require_admin)])
def admin_ungroup(body: MembersIn):
    with pool.connection() as c:
        for pub in body.sessions[:200]:
            c.execute("delete from group_members where session_id=%s", (_sid(c, pub),))
    return {"ok": True}


class DeleteIn(BaseModel):
    sessions: list[str]


@app.post("/api/admin/sessions/delete", dependencies=[Depends(require_admin)])
def admin_delete_sessions(body: DeleteIn):
    """remove sessions with all their jobs, photos and results (DB rows cascade; job folders are deleted from disk).
    Refused for a session with work in progress, or whose captures a queued/running aggregate is about to read."""
    deleted, refused = 0, []
    with pool.connection() as c:
        busy_sources = set()
        for a in c.execute("select params from jobs where kind in ('aggregate','merge') and status in ('queued','running')").fetchall():
            busy_sources |= {x["job"] for x in a["params"].get("sources", [])}
        for pub in body.sessions[:200]:
            sid = _sid(c, pub)
            jobs = c.execute("select * from jobs where session_id=%s", (sid,)).fetchall()
            if any(j["status"] in ("queued", "running") or str(j["id"]) in busy_sources for j in jobs):
                refused.append(pub); continue
            for j in jobs:
                shutil.rmtree(job_dir(j), ignore_errors=True)
            c.execute("delete from sessions where id=%s", (sid,))
            deleted += 1
    return {"deleted": deleted, "refused": refused}


class DeleteJobsIn(BaseModel):
    jobs: list[str]


@app.post("/api/admin/jobs/delete", dependencies=[Depends(require_admin)])
def admin_delete_jobs(body: DeleteJobsIn):
    """delete scans (single or aggregate) with their photos and results. Queued/running jobs must be cancelled first
    (aggregates) or finish (singles); a capture a queued/running aggregate will read is protected too."""
    deleted, refused = 0, []
    with pool.connection() as c:
        busy_sources = set()
        for a in c.execute("select params from jobs where kind in ('aggregate','merge') and status in ('queued','running')").fetchall():
            busy_sources |= {x["job"] for x in a["params"].get("sources", [])}
        for jid in body.jobs[:200]:
            try:
                j = c.execute("select * from jobs where id=%s", (jid,)).fetchone()
            except psycopg.errors.InvalidTextRepresentation:
                j = None
            if not j:
                continue
            if j["status"] in ("queued", "running") or str(j["id"]) in busy_sources:
                refused.append(jid); continue
            shutil.rmtree(job_dir(j), ignore_errors=True)
            c.execute("delete from jobs where id=%s", (j["id"],))
            deleted += 1
    return {"deleted": deleted, "refused": refused}


@app.put("/api/admin/groups/{gid}", dependencies=[Depends(require_admin)])
def admin_group_rename(gid: str, body: GroupIn):
    with pool.connection() as c:
        c.execute("update groups set name=%s where id=%s", (body.name.strip()[:80] or "group", gid))
    return {"ok": True}


@app.delete("/api/admin/groups/{gid}", dependencies=[Depends(require_admin)])
def admin_group_delete(gid: str):
    with pool.connection() as c:
        c.execute("delete from groups where id=%s", (gid,))
    return {"ok": True}


class AggIn(BaseModel):
    steps: int = 5
    resolution: int = 320


@app.post("/api/admin/groups/{gid}/aggregate", dependencies=[Depends(require_admin)])
def admin_aggregate(gid: str, body: AggIn):
    """one job that fuses the group's capture sets: every finished job (one model each; centre + both turns on file) of every member session
    contributes; the worker runs the shape model on every set and fuses the runs like the single-capture ensemble"""
    with pool.connection() as c:
        g = c.execute("select * from groups where id=%s", (gid,)).fetchone()
        if not g:
            raise HTTPException(404, "no such group")
        per, skipped = [], []
        for m in c.execute("""select gm.session_id, s.email from group_members gm join sessions s on s.id=gm.session_id
                              where gm.group_id=%s order by gm.added_at""", (gid,)).fetchall():
            mine = []     # every complete capture of this session, newest first
            for j in c.execute("select id from jobs where session_id=%s and kind='single' and status='done' order by created_at desc", (m["session_id"],)).fetchall():
                have = {r["name"] for r in c.execute("select name from job_files where job_id=%s and kind='photo'", (j["id"],)).fetchall()}
                if all(n in have for n in REQUIRED):
                    mine.append({"job": str(j["id"]), "email": m["email"]})
            (per.append(mine) if mine else skipped.append(m["email"] or "(no email)"))
        # interleave the sessions (newest capture of each first) so a cap never drops a whole session
        sources = [x for row in zip_longest(*per) for x in row if x][:MAX_AGG_SETS]
        if len(sources) < 2:
            raise HTTPException(422, f"need at least 2 complete captures in the group (have {len(sources)}; sessions skipped: {len(skipped)})")
        params = {"steps": max(3, min(body.steps, 50)), "resolution": max(128, min(body.resolution, 384)),
                  "aggregate": True, "group": g["name"], "sources": sources, "skipped": skipped, "texture": True}
        jid = c.execute("select gen_random_uuid() as id").fetchone()["id"]
        folder = f"agg_{jid}"
        c.execute("""insert into jobs(id, session_id, group_id, kind, access_token, folder, status, params, submitted_at, message)
                     values (%s,null,%s,'aggregate',%s,%s,'queued',%s,now(),'Waiting for a worker')""",
                  (jid, gid, secrets.token_urlsafe(24), folder, Jsonb(params)))
    (DATA / folder).mkdir(parents=True, exist_ok=True)
    return {"id": str(jid), "sources": len(sources), "skipped": skipped}


@app.post("/api/admin/jobs/{job_id}/cancel", dependencies=[Depends(require_admin)])
def admin_cancel(job_id: str):
    """cancel a queued or running aggregate. A running worker finds out on its next progress report (409) and abandons it."""
    with pool.connection() as c:
        try:
            r = c.execute("""update jobs set status='failed', error='Cancelled by admin', message='Cancelled', worker_id=null, finished_at=now()
                             where id=%s and kind in ('aggregate','merge') and status in ('queued','running') returning id""", (job_id,)).fetchone()
        except psycopg.errors.InvalidTextRepresentation:
            r = None
    if not r:
        raise HTTPException(409, "not a queued or running aggregate/merge")
    return {"ok": True}


class MergeIn(BaseModel):
    jobs: list[str]               # scans to merge; the first is the reference (alignment, texture, eye landmarks)
    label: str = ""
    resolution: int = 256


@app.post("/api/admin/merges", dependencies=[Depends(require_admin)])
def admin_merge(body: MergeIn):
    """a merging job: fuse the finished models of the listed scans into one (see worker/merge.py)"""
    ids = list(dict.fromkeys(body.jobs))[:MAX_AGG_SETS]
    with pool.connection() as c:
        sources, bad = [], []
        for jid in ids:
            try:
                j = c.execute("select j.*, s.email from jobs j left join sessions s on s.id=j.session_id where j.id=%s", (jid,)).fetchone()
            except psycopg.errors.InvalidTextRepresentation:
                j = None
            have = {r["name"] for r in c.execute("select name from job_files where job_id=%s and kind='result'", (jid,)).fetchall()} if j else set()
            if not j or j["kind"] != "single" or j["status"] != "done" or "glb" not in have:
                bad.append(jid[:8]); continue
            sources.append({"job": str(j["id"]), "email": j["email"]})
        if bad:
            raise HTTPException(422, f"not finished single scans with a model: {', '.join(bad)}")
        if len(sources) < 2:
            raise HTTPException(422, "pick at least 2 finished scans")
        params = {"merge": True, "label": body.label.strip()[:80], "resolution": max(128, min(body.resolution, 320)),
                  "sources": sources, "texture": True}
        jid = c.execute("select gen_random_uuid() as id").fetchone()["id"]
        folder = f"merge_{jid}"
        c.execute("""insert into jobs(id, session_id, kind, access_token, folder, status, params, submitted_at, message)
                     values (%s,null,'merge',%s,%s,'queued',%s,now(),'Waiting for a worker')""",
                  (jid, secrets.token_urlsafe(24), folder, Jsonb(params)))
    (DATA / folder).mkdir(parents=True, exist_ok=True)
    return {"id": str(jid), "sources": len(sources)}


@app.post("/api/admin/jobs/{job_id}/restart", dependencies=[Depends(require_admin)])
def admin_restart(job_id: str):
    """put a cancelled or failed job back in the queue with its original parameters"""
    with pool.connection() as c:
        try:
            j = c.execute("select * from jobs where id=%s", (job_id,)).fetchone()
        except psycopg.errors.InvalidTextRepresentation:
            j = None
        if not j or j["status"] != "failed" or not j["submitted_at"]:
            raise HTTPException(409, "only a cancelled or failed, submitted job can be restarted")
        if j["kind"] in ("aggregate", "merge"):      # the scans it reads must still be there
            for src in j["params"].get("sources", []):
                r = c.execute("select status from jobs where id=%s", (src["job"],)).fetchone()
                if not r:
                    raise HTTPException(409, "one of its source scans has been deleted")
        else:
            have = set(files_of(j["id"], "photo"))
            if not all(n in have for n in REQUIRED):
                raise HTTPException(409, "its photos are gone")
        c.execute("""update jobs set status='queued', progress=0, error=null, message='Waiting for a worker', worker_id=null, attempts=0,
                            claimed_at=null, heartbeat_at=null, finished_at=null, emailed_at=null, email_error=null, submitted_at=now()
                     where id=%s and status='failed'""", (j["id"],))
    return {"ok": True}


@app.get("/api/admin/jobs/{job_id}/photos/{name}", dependencies=[Depends(require_admin)])
def admin_photo(job_id: str, name: str):
    with pool.connection() as c:
        try:
            job = c.execute("select * from jobs where id=%s", (job_id,)).fetchone()
        except psycopg.errors.InvalidTextRepresentation:
            job = None
    p = job_dir(job) / "photos" / f"{name}.png" if job else None
    if name not in PHOTOS or not p or not p.exists():
        raise HTTPException(404)
    return FileResponse(p, headers={"Cache-Control": "private, max-age=300"})

@app.get("/api/health")
def health():
    with pool.connection() as c:
        q = c.execute("select status, count(*) n from jobs group by status").fetchall()
    return {"ok": True, "jobs": {r["status"]: r["n"] for r in q}}


PAGES = {"scan": "scan.html", "view": "view.html", "admin": "admin.html"}   # clean URLs (nginx does the same in production)
for _path, _file in PAGES.items():
    app.add_api_route(f"/{_path}", (lambda f: (lambda: FileResponse(WEB / f)))(_file), methods=["GET"], include_in_schema=False)


if WEB.is_dir():   # dev convenience; in production the face-web (nginx) image serves the UI
    app.mount("/", StaticFiles(directory=WEB, html=True), name="web")
