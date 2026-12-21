export OMP_NUM_THREADS := 1
export LOKY_MAX_CPU_COUNT := 1
export MPLBACKEND := Agg
PY := uv run --frozen --extra national python -m
RAW := uv run --frozen --extra national --extra rebuild python -m

.PHONY: reproduce pilot national verify fit score raw test paper

reproduce: national pilot

pilot:
	$(PY) drydown.evaluate
	$(PY) drydown.figure
	$(PY) national.attribution

verify:
	$(PY) national.snapshot

national: verify score paper

score:
	$(PY) national.evaluate
	$(PY) national.transfer
	$(PY) national.followup
	$(PY) national.decisions
	$(PY) national.external

paper:
	$(PY) national.figure
	$(PY) national.paper

fit:
	$(PY) national.train

# Rebuild the pilot cache first. See data/README.md for the source commands.
raw:
	$(RAW) national.noaa
	$(RAW) national.pack noaa
	$(RAW) national.external --pack
	$(RAW) national.weather hres
	$(RAW) national.pack hres
	$(RAW) national.weather graphcast
	$(RAW) national.pack graphcast
	$(RAW) national.weather wn2
	$(RAW) national.pack wn2
	$(RAW) national.weather gencast
	$(RAW) national.pack gencast
	$(RAW) national.american
	$(RAW) national.pack usa

test:
	uv run --frozen --extra national pytest -q
	uv run --frozen --extra national ruff check drydown national tests
	uv run --frozen --extra national ruff format --check drydown national tests
