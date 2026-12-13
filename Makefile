PY ?= .venv/bin/python

.PHONY: setup test all plots pubfigs docs sensitivity trace-image traces clean

setup:
	python3 -m venv .venv && $(PY) -m pip install -r requirements.txt

test:
	$(PY) -m pytest -q

all:            ## every sweep + sensitivity + figures (resumable)
	$(PY) -m experiments.run_all

plots:          ## regenerate figures/summary from results/*.csv only
	$(PY) -m experiments.run_all --plots

pubfigs:        ## paper figures (IEEE sizes) + sensitivity table -> results/figures_pub/
	$(PY) -m experiments.plots_pub

docs:           ## rebuild the GitHub Pages site in docs/
	$(PY) -m experiments.build_docs

sensitivity:
	$(PY) -m experiments.sensitivity

trace-image:    ## Ubuntu image for real-trace capture
	docker build -t sw-icache-trace tools/trace

traces: trace-image   ## capture Embench traces into traces/embench/
	docker run --rm -v "$$PWD":/work -w /work sw-icache-trace tools/trace/capture_all.sh

clean:
	rm -rf results traces/synthetic
