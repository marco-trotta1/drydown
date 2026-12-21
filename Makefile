export OMP_NUM_THREADS := 1
export LOKY_MAX_CPU_COUNT := 1
export MPLBACKEND := Agg

.PHONY: reproduce test

reproduce:
	uv run --frozen python -m drydown.evaluate
	uv run --frozen python -m drydown.figure

test:
	uv run --frozen pytest -q
	uv run --frozen ruff check drydown tests
	uv run --frozen ruff format --check drydown tests
