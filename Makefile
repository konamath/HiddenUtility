# Atlas of the Preference Space - reproduction pipeline.
#
# The headline claim is reproduced from scratch by `make all`, which fetches
# the automatable data, verifies it against the committed manifest, runs the
# vol-targeted CPT map under familywise error control, and emits the figures
# and every prose number (numbers.tex). `make demo` runs the same code path
# on synthetic data with no network, for a fast smoke test and for CI.
#
# Raw data never enters the repository; the manifest (data/manifest.json)
# does. Manual sources (AQR, CBOE) are folded in via their own parse+validate
# after you place the licensed files in data/raw (see `make fetch` output).

PY       ?= python3
RAW_DIR  ?= data/raw
MANIFEST ?= data/manifest.json
OUT_DIR  ?= out
SEED     ?= 0
NBOOT    ?= 1000

.PHONY: all demo fetch verify map robustness test clean paper help

help:
	@echo "targets:"
	@echo "  make fetch    - download automatable sources, write manifest, print manual steps"
	@echo "  make verify   - re-hash data/raw against the committed manifest"
	@echo "  make all      - fetch + verify + full map + figures + numbers.tex"
	@echo "  make map      - build the map from already-fetched data (no re-download)"
	@echo "  make robustness - reference-point and frequency robustness tables"
	@echo "  make demo     - offline synthetic end-to-end run (fast, for CI)"
	@echo "  make test     - run the whole test suite"
	@echo "  make paper    - compile atlas.tex (two passes) after numbers.tex exists"
	@echo "  make clean    - remove generated artifacts (keeps raw data and manifest)"

# Full reproduction: fetch, verify, then the map. `run_pipeline` verifies
# against the manifest itself, so `all` is fetch + pipeline.
all: fetch map

fetch:
	$(PY) -m data.collect fetch --raw-dir $(RAW_DIR) --manifest $(MANIFEST)

verify:
	$(PY) -m data.collect verify --raw-dir $(RAW_DIR) --manifest $(MANIFEST)

# Build the map from data already in RAW_DIR (verifies against manifest).
map:
	$(PY) -c "from pipeline import run_pipeline; \
	          run_pipeline('$(RAW_DIR)', '$(MANIFEST)', '$(OUT_DIR)', \
	                       n_boot=$(NBOOT), seed=$(SEED))"
	@echo "artifacts in $(OUT_DIR)/: numbers.tex, moments.tex, map.pdf"

robustness:
	$(PY) -c "import numpy as np, pandas as pd; \
	          from pipeline import run_pipeline; \
	          from robustness import reference_point_robustness, frequency_robustness, robustness_table; \
	          r = run_pipeline('$(RAW_DIR)', '$(MANIFEST)', '$(OUT_DIR)', n_boot=$(NBOOT), seed=$(SEED)); \
	          p = r.panel_scaled; \
	          print(robustness_table(reference_point_robustness(p, n_boot=$(NBOOT), seed=$(SEED))).to_string(index=False)); \
	          print(robustness_table(frequency_robustness(p, n_boot=$(NBOOT), seed=$(SEED))).to_string(index=False))"

demo:
	$(PY) -c "from pipeline import run_demo; \
	          r = run_demo('$(OUT_DIR)_demo', n_boot=200, seed=$(SEED)); \
	          print('delta_dagger =', round(r.delta_dagger, 3), \
	                '| gray =', round(r.inference.undecided_share, 3), \
	                '| pair =', r.headline_pair)"

test:
	$(PY) -m pytest -q

# Compile the paper. Requires numbers.tex (from `make map` or `make demo`)
# to be discoverable by atlas.tex via \input{numbers}.
paper:
	pdflatex -interaction=nonstopmode atlas.tex
	bibtex atlas || true
	pdflatex -interaction=nonstopmode atlas.tex
	pdflatex -interaction=nonstopmode atlas.tex

clean:
	rm -rf $(OUT_DIR) $(OUT_DIR)_demo _demo_out
	rm -f atlas.aux atlas.log atlas.bbl atlas.blg atlas.out atlas.toc
	find . -name "__pycache__" -type d -prune -exec rm -rf {} +
	find . -name ".pytest_cache" -type d -prune -exec rm -rf {} +
