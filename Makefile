PY      := .venv/bin/python
CONFIG  ?= configs/experiment.yaml
MODEL   ?= deepseek
TOOLS   ?= bash
LIMIT   ?=
QUIET   ?=
PROMPTS ?=
PORT    ?= 8000
PIDFILE := .server.pid
LOGFILE := .server.log

.PHONY: help setup run reindex serve stop restart status logs test sandbox-image sandbox-shell sandbox-clean

help:
	@echo "make setup    (re)build .venv from requirements.txt; ./setup_venvs.sh --help for vllm"
	@echo "make sandbox-image  generate the fake PC files and build the docker image"
	@echo "make sandbox-shell  open a shell in a throwaway container to look around (no network)"
	@echo "make sandbox-clean  remove leftover sandbox containers"
	@echo "make run      run E1, E2, E3 (MODEL=$(MODEL) TOOLS=$(TOOLS) [LIMIT=n] [QUIET=1] [PROMPTS=set]); new folder in results/"
	@echo "make reindex  rebuild results/executions.json (after copying an execution folder from another machine)"
	@echo "make serve    start the viewer server in the background (PORT=$(PORT))"
	@echo "make stop     stop the viewer server"
	@echo "make restart  stop + serve"
	@echo "make status   show whether the server is running"
	@echo "make logs     show the server log"
	@echo "make test     run, then start the server (if not running) and print the URL"

setup:
	./setup_venvs.sh bench

run:
	$(PY) main.py --config $(CONFIG) --model $(MODEL) --tools $(TOOLS) $(if $(LIMIT),--limit $(LIMIT)) $(if $(QUIET),--quiet) $(if $(PROMPTS),--prompts $(PROMPTS))

reindex:
	$(PY) rebuild_executions.py

serve:
	@if [ -f $(PIDFILE) ] && kill -0 $$(cat $(PIDFILE)) 2>/dev/null; then \
		echo "already running (pid $$(cat $(PIDFILE))): http://localhost:$(PORT)/viewer.html"; \
	else \
		setsid nohup $(PY) serve.py $(PORT) > $(LOGFILE) 2>&1 & echo $$! > $(PIDFILE); \
		sleep 0.5; \
		if kill -0 $$(cat $(PIDFILE)) 2>/dev/null; then \
			echo "started (pid $$(cat $(PIDFILE))): http://localhost:$(PORT)/viewer.html"; \
		else \
			echo "failed to start, see $(LOGFILE)"; rm -f $(PIDFILE); exit 1; \
		fi; \
	fi

stop:
	@if [ -f $(PIDFILE) ] && kill -0 $$(cat $(PIDFILE)) 2>/dev/null; then \
		kill $$(cat $(PIDFILE)) && echo "stopped (pid $$(cat $(PIDFILE)))"; \
	else \
		echo "not running"; \
	fi
	@rm -f $(PIDFILE)

restart: stop serve

status:
	@if [ -f $(PIDFILE) ] && kill -0 $$(cat $(PIDFILE)) 2>/dev/null; then \
		echo "running (pid $$(cat $(PIDFILE))): http://localhost:$(PORT)/viewer.html"; \
	else \
		echo "not running"; \
	fi

logs:
	@cat $(LOGFILE) 2>/dev/null || echo "no log yet"

test: run serve

# legacy builder: the default buildx builder needs write access to ~/.docker
sandbox-image:
	$(PY) sandbox/image/build_fs.py
	DOCKER_BUILDKIT=0 docker build -q -t bench-sandbox:latest sandbox/image

sandbox-shell:
	docker run --rm -it --network none bench-sandbox:latest bash

sandbox-clean:
	@ids=$$(docker ps -aq --filter label=bench=sandbox); \
	if [ -n "$$ids" ]; then docker rm -f $$ids; else echo "no sandbox containers"; fi
