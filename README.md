# face.oram.ca

Webcam → guided head turns (center / left / right, plus up / down) → 3D face model (STL) via
[Hunyuan3D-2mv](https://github.com/Tencent-Hunyuan/Hunyuan3D-2) multi-view, shape only (fits an 8 GB GPU).

```
browser ──► face-web (nginx, static UI, proxies /api) ──► face-api (FastAPI) ──► Postgres
                                                              ▲
                          laptop: face-worker (GPU) ──────────┘  claims jobs with a shared API key,
                                                                 reports progress, uploads results, emails the user
```

* **Sessions** are a random id in an HttpOnly cookie; an optional email is attached to the session.
* **Jobs** belong to a session. Files live in `DATA_DIR/<job id>[_<email>]/` (`photos/`, `result.stl|glb|obj`).
  A job's folder is renamed to include the email if it is attached before the worker starts it.
* **Worker API** (`/api/worker/*`) requires `X-API-Key: $WORKER_API_KEY`. The worker polls `claim`
  (`FOR UPDATE SKIP LOCKED`), posts progress (also a heartbeat; stale jobs are requeued, max 3 attempts),
  uploads `stl`/`glb`/`obj`, sends the email (SMTP env vars) and calls `finish`.
* The emailed link carries a per-job token that can read the **results** only, never the photos.
* up/down photos are stored but unused: the model only has front/left/right/back views.
  Turning your head to *your* left gives the model's `right` view (handled in the worker).

## Dev
`make venv dev-db`, then `make dev-api`, `make dev-smtp`, `make dev-worker` (separate terminals) → http://127.0.0.1:8001

## Publish / deploy
`make publish` builds and pushes `joram87/face-web`, `face-api`, `face-worker`. `deploy/nas-compose.snippet.yml`
goes into the NAS compose file; `make deploy` pulls and restarts web+api there. Run the worker on the laptop with
`deploy/worker.compose.yml`.

## Attribution
The optional eye prior uses the FLAME 2023 Open head model (CC-BY-4.0), Li et al., "Learning a model of facial shape and expression from 4D scans", SIGGRAPH Asia 2017 — https://flame.is.tue.mpg.de. The model file is not distributed with this repo.
