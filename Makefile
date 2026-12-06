# One command: `make run` (local Python 3.12, no dependencies) or `make docker`.
PY ?= python3
VENV ?= .venv
export PYTHONPATH := src

.PHONY: run quick test setup bench serve watch docker docker-test lock clean

run:            ## full end-to-end run -> out/report.html (about 2 min on 8 cores)
	$(PY) -m voiceaudit demo --out out

quick:          ## smoke run on small corpora (about 15 s)
	$(PY) -m voiceaudit demo --quick --out out-quick

setup:          ## dev venv from the hashed lockfile
	$(PY) -m venv $(VENV)
	$(VENV)/bin/python -m pip install --require-hashes -r requirements-dev.txt

test:           ## unit, scenario, property and invariant tests
	$(VENV)/bin/python -m pytest

bench:          ## 100k-call latency / throughput benchmark
	$(PY) -m voiceaudit bench --n 100000 --n-single 10000 --out out/bench.json

serve:          ## HTTP API on :8080
	$(PY) -m voiceaudit serve --port 8080

watch:          ## audit every *.jsonl dropped into ./inbox, exactly once
	$(PY) -m voiceaudit watch --inbox inbox --outbox outbox

docker:         ## build and run the full demo in the pinned container
	docker build -t voiceaudit .
	docker run --rm -v "$(CURDIR)/out:/app/out" --user "$$(id -u):$$(id -g)" voiceaudit

docker-test:    ## run the test suite inside the container build
	docker build --target test -t voiceaudit-test .

lock:           ## re-pin dev dependencies with hashes
	pip-compile --generate-hashes --strip-extras --no-emit-index-url -o requirements-dev.txt requirements-dev.in

clean:
	rm -rf out out-quick outbox .hypothesis
