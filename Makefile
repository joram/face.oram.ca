.DEFAULT_GOAL := build
REGISTRY ?= joram87
TAG      ?= latest
SHA      := $(shell git rev-parse --short HEAD 2>/dev/null || echo dev)
NAS      ?= 192.168.1.123
NAS_DIR  ?= /home/john/projects/nas
IMAGES   := face-web face-api face-worker

web-vendor: ; scripts/fetch_web_vendor.sh

# --- publish: build and push face-web, face-api, face-worker (tags: $(TAG) and git sha) ---
.PHONY: web-vendor publish build $(addprefix build-,$(IMAGES)) $(addprefix push-,$(IMAGES))
build: $(addprefix build-,$(IMAGES))
publish: $(addprefix push-,$(IMAGES))

build-face-web: web-vendor
	docker build -f Dockerfile.web    -t $(REGISTRY)/face-web:$(TAG)    -t $(REGISTRY)/face-web:$(SHA)    .
build-face-api:    ; docker build -f Dockerfile.api    -t $(REGISTRY)/face-api:$(TAG)    -t $(REGISTRY)/face-api:$(SHA)    .
build-face-worker: ; docker build -f Dockerfile.worker -t $(REGISTRY)/face-worker:$(TAG) -t $(REGISTRY)/face-worker:$(SHA) .
$(addprefix push-,$(IMAGES)): push-%: build-%
	docker push $(REGISTRY)/$*:$(TAG)
	docker push $(REGISTRY)/$*:$(SHA)

# --- deploy web+api on saintNectaire (service definitions live in $(NAS_DIR)/docker-compose.yml; see deploy/) ---
.PHONY: deploy deploy-logs
deploy: push-face-web push-face-api
	ssh $(NAS) "cd $(NAS_DIR); docker compose pull face-web face-api && docker compose up -d face-postgres face-api face-web"
deploy-logs:
	ssh $(NAS) "cd $(NAS_DIR); docker compose logs -f --tail 50 face-api face-web"

# --- local development (no Docker for the app itself; Postgres via docker) ---
PY      ?= .venv/bin/python
ENVFILE ?= .env.local
.PHONY: venv dev-db dev-smtp dev-api dev-worker
venv:
	uv venv --python 3.12 .venv
	uv pip install --python $(PY) torch torchvision --index-url https://download.pytorch.org/whl/cu128
	uv pip install --python $(PY) -r worker/requirements.txt -r api/requirements.txt aiosmtpd
	test -d vendor/Hunyuan3D-2 || git clone https://github.com/Tencent-Hunyuan/Hunyuan3D-2.git vendor/Hunyuan3D-2
dev-db:
	docker start face-postgres 2>/dev/null || docker run -d --name face-postgres -e POSTGRES_USER=face -e POSTGRES_PASSWORD=face -e POSTGRES_DB=face -p 127.0.0.1:5433:5432 -v face-pgdata:/var/lib/postgresql/data postgres:17-alpine
dev-smtp:   # prints/stores mail sent by the worker under data/mail
	$(PY) scripts/smtp_sink.py data/mail
dev-api:
	@test -f $(ENVFILE) || echo "WORKER_API_KEY=$$(python3 -c 'import secrets;print(secrets.token_urlsafe(24))')" > $(ENVFILE)
	set -a; . ./$(ENVFILE); set +a; $(PY) -m uvicorn api.app:app --port 8001 --reload
dev-worker:
	set -a; . ./$(ENVFILE); set +a; API_URL=http://127.0.0.1:8001 SMTP_HOST=127.0.0.1 SMTP_PORT=1025 $(PY) worker/worker.py
