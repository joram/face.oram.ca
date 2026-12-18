"""GPU worker: claims jobs from the API (shared API key), runs Hunyuan3D-2mv, uploads results, emails the user."""
import os, re, socket, smtplib, sys, tempfile, time, traceback, uuid
from email.message import EmailMessage
from pathlib import Path

import numpy as np
import requests

HY3D = os.environ.get("HY3D_PATH", str(Path(__file__).resolve().parent.parent / "vendor" / "Hunyuan3D-2"))
sys.path.insert(0, HY3D)

API = os.environ.get("API_URL", "http://127.0.0.1:8001").rstrip("/")
KEY = os.environ["WORKER_API_KEY"]
PUBLIC_URL = os.environ.get("PUBLIC_BASE_URL", API).rstrip("/")
WORKER_ID = os.environ.get("WORKER_ID", f"{socket.gethostname()}-{uuid.uuid4().hex[:6]}")
PRIOR_DIR = Path(os.environ.get("PRIOR_DIR", "/prior"))     # optional FLAME files + face_landmarker.task (mounted)
POLL = float(os.environ.get("POLL_SECONDS", "3"))
SMTP_HOST = os.environ.get("SMTP_HOST", "")
SMTP_PORT = int(os.environ.get("SMTP_PORT", "25"))
SMTP_USER, SMTP_PASS = os.environ.get("SMTP_USER", ""), os.environ.get("SMTP_PASS", "")
SMTP_FROM = os.environ.get("SMTP_FROM", "Face to 3D <noreply@localhost>")
SMTP_STARTTLS = os.environ.get("SMTP_STARTTLS", "0") == "1"
ATTACH_LIMIT = 20 * 1024 * 1024

MODEL, SUBFOLDER = "tencent/Hunyuan3D-2mv", "hunyuan3d-dit-v2-mv-turbo"
# Capture name (user's frame) -> Hunyuan view. Turning your head to YOUR left shows the camera
# your RIGHT cheek, i.e. the model's "right" view, and vice versa. up/down have no model view.
VIEW_OF = {"center": "front", "turn_left": "right", "turn_right": "left"}

http = requests.Session()
http.headers["X-API-Key"] = KEY


class Lost(Exception):
    """The API says this job is no longer ours."""


def api(method, path, **kw):
    r = http.request(method, f"{API}{path}", timeout=kw.pop("timeout", 60), **kw)
    if r.status_code == 409:
        raise Lost(path)
    r.raise_for_status()
    return r


def report(job_id, progress, message):
    api("POST", f"/api/worker/jobs/{job_id}/progress",
        json={"worker_id": WORKER_ID, "progress": progress, "message": message})
    print(f"[{job_id[:8]}] {progress:4.0%} {message}", flush=True)


def write_stl(mesh, path, height_mm=100.0):
    """STL for printing/CAD: Z-up, millimetres, bust ~height_mm tall, sitting on z=0."""
    m = mesh.copy()
    m.apply_transform(np.array([[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], float))
    m.apply_scale(height_mm / float(m.extents[2]))
    m.apply_translation([-m.centroid[0], -m.centroid[1], -m.bounds[0][2]])
    m.export(str(path))


def send_email(job, stl_path):
    if not job.get("email"):
        return False, "no email associated with session"
    if not SMTP_HOST:
        return False, "SMTP_HOST not configured"
    link = f"{PUBLIC_URL}/view?job={job['id']}&t={job['access_token']}"
    msg = EmailMessage()
    msg["Subject"], msg["From"], msg["To"] = "Your 3D face model is ready", SMTP_FROM, job["email"]
    size = stl_path.stat().st_size
    attach = size <= ATTACH_LIMIT
    msg.set_content(
        "Your 3D face model is ready.\n\n"
        f"View and download it here:\n{link}\n\n"
        + ("The STL file is attached (millimetres, about 100 mm tall)." if attach else
           f"The STL is {size/1e6:.0f} MB, too large to attach; use the link above."))
    if attach:
        msg.add_attachment(stl_path.read_bytes(), maintype="model", subtype="stl", filename="face.stl")
    try:
        with smtplib.SMTP(SMTP_HOST, SMTP_PORT, timeout=30) as s:
            if SMTP_STARTTLS:
                s.starttls()
            if SMTP_USER:
                s.login(SMTP_USER, SMTP_PASS)
            s.send_message(msg)
        return True, None
    except Exception as e:
        return False, f"{type(e).__name__}: {e}"[:300]


class Engine:
    def __init__(self):
        import torch
        from hy3dgen.rembg import BackgroundRemover
        from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline
        self.torch = torch
        self.rembg = BackgroundRemover()
        self.pipe = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(
            MODEL, subfolder=SUBFOLDER, variant="fp16", use_safetensors=True, device="cuda")
        self.pipe.enable_flashvdm()

    def ensemble(self, views, n, steps, res, report, members_out=None):
        from ensemble import ensemble_mesh
        return ensemble_mesh(self.pipe, views, n, steps, res, report, members_out=members_out)

    def photo_views(self, files, rgba, meta):
        import numpy as np
        from PIL import Image
        from texture import View, DEFAULT_YAW
        views = []
        for name, path in files.items():
            im = Image.open(path).convert("RGB")
            src = rgba.get(name)
            if src is None:
                src = self.rembg(im)
            mask = np.asarray(src.convert("RGBA"))[..., 3] > 127
            yaw = (meta.get(name) or {}).get("yaw")
            views.append(View(name, np.asarray(im, np.float32) / 255, mask,
                              DEFAULT_YAW[name] if yaw is None else yaw, trusted=yaw is not None))
        return views

    def flame_eyes(self, mesh, files, rgba, meta, log):
        """optional geometry prior: needs the FLAME files mounted at PRIOR_DIR (FLAME 2023 Open is CC-BY-4.0; the full model is non-commercial; neither is baked in)"""
        task = PRIOR_DIR / "face_landmarker.task"
        fl = next((f for f in (PRIOR_DIR / "flame" / "flame2023_open.npz", PRIOR_DIR / "flame" / "flame2023.npz") if f.exists()), None)
        if fl is None or not task.exists():
            return mesh, {"flame": "not mounted"}
        import flame_prior
        views = self.photo_views(files, rgba, meta)
        lm = flame_prior.landmarks(files, task)
        new, info = flame_prior.flame_eyes(mesh, views, lm, fl, log=log)
        return new, info

    def texture(self, mesh, files, rgba, meta, log, precision=False):
        """colour the mesh from the capture photos (see texture.py); masks reuse the model-input background removal.
        precision: the scan has precision frames: calibrated cameras + bundle adjustment first (precision.py); any failure falls back"""
        import numpy as np
        from PIL import Image
        from texture import texture_mesh, DEFAULT_YAW
        tm = None
        if precision:
            task = PRIOR_DIR / "face_landmarker.task"
            try:
                if not task.exists():
                    raise RuntimeError("face_landmarker.task not mounted")
                import precision as prec
                tm, info = prec.refine_and_texture(mesh, files, task, self.rembg, log=log)
                self.precision_info = {k: v for k, v in info.items() if k != "texture"}
                print(f"precision texture {self.precision_info}", flush=True)
            except Exception as ex:
                traceback.print_exc()
                self.precision_info = {"fallback": f"{type(ex).__name__}: {ex}"[:200]}
                tm = None
        if tm is None:
            views = self.photo_views({n: f for n, f in files.items() if n in DEFAULT_YAW}, rgba, meta)
            tm, info = texture_mesh(mesh, views, log=log)
        # glTF COLOR_0 is linear; the photo colours are sRGB
        c = tm.visual.vertex_colors.astype(np.float64) / 255
        lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
        lin[:, 3] = 1.0
        import trimesh
        return trimesh.Trimesh(tm.vertices, tm.faces, vertex_colors=(lin * 255).round().astype(np.uint8), process=False), info

    def finish_scan(self, jid, mesh, files, rgba, meta0, tmp):
        """eyes prior + texture from the reference photos + exports (used by merge jobs)"""
        try:
            report(jid, 0.84, "Shaping eyes")
            mesh, finfo = self.flame_eyes(mesh, files, rgba, meta0, lambda m: None)
            print(f"[{jid[:8]}] flame {finfo}", flush=True)
        except Exception:
            traceback.print_exc()
        report(jid, 0.85, "Exporting meshes")
        out = {"glb": tmp / "face.glb", "obj": tmp / "face.obj", "stl": tmp / "face.stl"}
        colored = None
        try:
            colored = self.texture(mesh, files, rgba, meta0, lambda m: report(jid, 0.86, m))
            print(f"[{jid[:8]}] texture {colored[1]}", flush=True)
        except Exception:
            traceback.print_exc()
        (colored[0] if colored else mesh).export(str(out["glb"]), include_normals=True)
        mesh.export(str(out["obj"]))
        write_stl(mesh, out["stl"])
        self.torch.cuda.empty_cache()
        return out

    def silhouette_score(self, mesh, views):
        """mean silhouette overlap of `mesh` with the photos (the views the shape model never saw, when there are any)"""
        import numpy as np
        from texture import fit_silhouette
        V = np.asarray(mesh.vertices)
        ymin, ymax = V[:, 1].min(), V[:, 1].max()
        ious = {}
        for v in views:
            v.p, iou = fit_silhouette(v, V[::5], ymin, ymax)
            ious[v.name] = float(iou)
        held = [i for n, i in ious.items() if n not in ("center", "turn_left", "turn_right")]
        return float(np.mean(held or list(ious.values())))

    def run_merge(self, job, tmp: Path):
        """pool every individual model of every selected scan (the runs a scan's ensemble was fused from; a scan that kept
        none contributes its final model), see merge.py.  The best scan (an ensemble, then the highest resolution) supplies
        the reference model, the texture photos and the eye landmarks.  The result is scored against its inputs."""
        import trimesh
        from merge import load_members, merge_meshes
        from texture import DEFAULT_YAW
        jid, params = job["id"], job["params"]
        srcs = job["sources"]

        def quality(k):
            p = srcs[k].get("params") or {}
            return (p.get("ensemble", 1) >= 3, p.get("resolution", 256), -k)
        ref_k = max(range(len(srcs)), key=quality)
        models, weights, owner, finals = [], [], [], {}
        for k, src in enumerate(srcs):
            report(jid, 0.02 + 0.12 * k / len(srcs), f"Downloading models {k + 1}/{len(srcs)}")
            p = src.get("params") or {}
            got = []
            if src.get("members"):
                f = tmp / f"m{k}.npz"
                f.write_bytes(api("GET", f"/api/worker/jobs/{jid}/results/members", params={"worker_id": WORKER_ID, "src": src["id"]}).content)
                got = load_members(f)
                w = [1.0] * len(got)
            if k == ref_k or not got:
                f = tmp / f"m{k}.glb"
                f.write_bytes(api("GET", f"/api/worker/jobs/{jid}/results/glb", params={"worker_id": WORKER_ID, "src": src["id"]}).content)
                finals[k] = trimesh.load(str(f), force="mesh")
                if not got:                       # no member models kept: the final model stands in (an ensemble's counts for several runs)
                    got, w = [finals[k]], [2.5 if p.get("ensemble", 1) >= 3 else 0.6]
            models += got; weights += w; owner += [k] * len(got)
        ref_src = srcs[ref_k]
        files = {}
        for name in [n for n in ref_src["photos"] if n in DEFAULT_YAW]:
            f = tmp / f"{name}.png"
            f.write_bytes(api("GET", f"/api/worker/jobs/{jid}/photos/{name}", params={"worker_id": WORKER_ID, "src": ref_src["id"]}).content)
            files[name] = f
        print(f"[{jid[:8]}] merging {len(models)} models from {len(srcs)} scans (reference = scan {ref_k + 1}): "
              f"{[owner.count(k) for k in range(len(srcs))]}", flush=True)
        mesh, info = merge_meshes(models, ref=finals[ref_k], weights=weights, res=int(params.get("resolution", 320)),
                                  report=lambda f, m: report(jid, 0.15 + 0.6 * f, m))
        used = sorted({owner[i] for i in range(len(models)) if i not in info["dropped"]})
        # self-check: silhouette overlap with the reference scan's photos, merged vs the inputs
        report(jid, 0.76, "Scoring the merge against its inputs")
        views = self.photo_views(files, {}, ref_src.get("meta") or {})
        scores = {"merged": self.silhouette_score(mesh, views)}
        for k, fm in finals.items():
            scores[f"scan {k + 1}"] = self.silhouette_score(fm, views)
        best = max(v for kk, v in scores.items() if kk != "merged")
        self.last_info = {"scans": len(srcs), "models": len(models), "models_used": len(models) - len(info["dropped"]),
                          "scans_used": [k + 1 for k in used], "reference_scan": ref_k + 1,
                          "scores": {kk: round(v, 4) for kk, v in scores.items()}, "worse_than_best_input": bool(scores["merged"] < best - 0.005),
                          "align_scales": [a["scale"] for a in info["align"]], "dropped_models": info["dropped"]}
        print(f"[{jid[:8]}] merge {self.last_info}", flush=True)
        return self.finish_scan(jid, mesh, files, {}, ref_src.get("meta") or {}, tmp)

    def run(self, job, tmp: Path):
        from PIL import Image
        if job.get("sources"):
            return self.run_merge(job, tmp)
        jid, params = job["id"], job["params"]
        views, rgba, files = {}, {}, {}
        want_tex = bool(params.get("texture", True))
        from texture import DEFAULT_YAW
        names = [n for n in job["photos"] if n in VIEW_OF or (want_tex and n in DEFAULT_YAW)]
        for i, name in enumerate(names):
            report(jid, 0.03 + 0.12 * i / len(names), f"Downloading {name}")
            files[name] = tmp / f"{name}.png"
            files[name].write_bytes(api("GET", f"/api/worker/jobs/{jid}/photos/{name}", params={"worker_id": WORKER_ID}).content)
        px_files = {}
        if want_tex and params.get("photo_refine"):                    # precision frames: texture-only extras, kept apart from the 7 standard views
            px = sorted(n for n in job["photos"] if re.fullmatch(r"px\d{2}", n))
            for i, name in enumerate(px):
                report(jid, 0.12 + 0.03 * i / max(len(px), 1), f"Downloading precision frame {i + 1}/{len(px)}")
                px_files[name] = tmp / f"{name}.png"
                px_files[name].write_bytes(api("GET", f"/api/worker/jobs/{jid}/photos/{name}", params={"worker_id": WORKER_ID}).content)
        model_names = [n for n in names if n in VIEW_OF]
        for i, name in enumerate(model_names):
            report(jid, 0.05 + 0.12 * (i + .5) / len(model_names), f"Removing background: {name}")
            rgba[name] = self.rembg(Image.open(files[name]).convert("RGB"))
            views[VIEW_OF[name]] = rgba[name]
        image = views["front"] if len(views) == 1 else views
        steps = int(params.get("steps", 5))

        n_ens = int(params.get("ensemble", 1))
        members = []
        res = int(params.get("resolution", 320))
        if n_ens >= 3:
            members = []
            mesh, info = self.ensemble(image if isinstance(image, dict) else {"front": image}, n_ens, steps, res,
                                       lambda f, m: report(jid, 0.2 + 0.63 * f, m), members_out=members)
            print(f"[{jid[:8]}] ensemble {info}", flush=True)
        else:
            def cb(i, t, outputs):
                report(jid, 0.2 + 0.6 * (i + 1) / steps, f"Diffusion step {i + 1}/{steps}")

            report(jid, 0.2, f"Generating from {len(views)} view(s)")
            with self.torch.inference_mode():
                mesh = self.pipe(image=image, num_inference_steps=steps, octree_resolution=res, num_chunks=20000,
                                 generator=self.torch.manual_seed(1234), callback=cb, callback_steps=1)[0]
        if want_tex and len(files) >= 3 and params.get("flame", True):
            try:
                report(jid, 0.84, "Shaping eyes")
                mesh, finfo = self.flame_eyes(mesh, files, rgba, job.get("meta") or {}, lambda m: None)
                print(f"[{jid[:8]}] flame {finfo}", flush=True)
            except Exception:
                traceback.print_exc()          # optional prior: keep the plain mesh
        report(jid, 0.85, "Exporting meshes")
        out = {"glb": tmp / "face.glb", "obj": tmp / "face.obj", "stl": tmp / "face.stl"}
        colored = None
        if want_tex and len(files) >= 2:
            try:
                self.precision_info = None
                colored = self.texture(mesh, {**files, **px_files}, rgba, job.get("meta") or {}, lambda m: report(jid, 0.86, m), precision=bool(px_files))
                print(f"[{jid[:8]}] texture {colored[1]}", flush=True)
                if self.precision_info:
                    self.last_info = {"precision": self.precision_info}
            except Exception:
                traceback.print_exc()          # texturing is a bonus: never fail the job over it
        (colored[0] if colored else mesh).export(str(out["glb"]), include_normals=True)
        mesh.export(str(out["obj"]))
        write_stl(mesh, out["stl"])
        if members:
            from merge import save_members
            save_members(members, tmp / "members.npz")
            out["members"] = tmp / "members.npz"
        self.torch.cuda.empty_cache()
        return out


def process(engine, job):
    jid = job["id"]
    engine.last_info = None
    with tempfile.TemporaryDirectory() as td:
        out = engine.run(job, Path(td))
        for i, (name, path) in enumerate(out.items()):
            report(jid, 0.9 + 0.05 * i / len(out), f"Uploading {name}")
            with open(path, "rb") as f:
                api("PUT", f"/api/worker/jobs/{jid}/files/{name}", params={"worker_id": WORKER_ID},
                    data=f, timeout=300)
        report(jid, 0.96, "Emailing" if job.get("email") else "Finishing")
        emailed, email_err = send_email(job, out["stl"])
    api("POST", f"/api/worker/jobs/{jid}/finish",
        json={"worker_id": WORKER_ID, "ok": True, "emailed": emailed, "email_error": email_err, "info": getattr(engine, "last_info", None)})
    print(f"[{jid[:8]}] done; emailed={emailed} {email_err or ''}", flush=True)


def main():
    print(f"worker {WORKER_ID} loading model…", flush=True)
    engine = Engine()
    print(f"worker {WORKER_ID} ready, polling {API}", flush=True)
    while True:
        try:
            r = api("POST", "/api/worker/claim", params={"worker_id": WORKER_ID})
            if r.status_code == 204:
                time.sleep(POLL)
                continue
            job = r.json()
        except requests.RequestException as e:
            print(f"claim failed: {e}", flush=True)
            time.sleep(POLL * 2)
            continue
        try:
            process(engine, job)
        except Lost:
            print(f"[{job['id'][:8]}] lost job, abandoning", flush=True)
        except Exception as e:
            traceback.print_exc()
            try:
                api("POST", f"/api/worker/jobs/{job['id']}/finish",
                    json={"worker_id": WORKER_ID, "ok": False, "error": f"{type(e).__name__}: {e}"[:400]})
            except Exception:
                pass


if __name__ == "__main__":
    main()
