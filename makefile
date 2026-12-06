.PHONY: nb2py py2nb examples2md test test-all test-round check lint lint-fatal typecheck format ci test-record

nb2py:
	$(MAKE) -C dev nb2py

py2nb:
	$(MAKE) -C dev py2nb

examples2md:
	@jupytext --to ../examples/markdown//md examples/*.ipynb

BASE ?= $(shell git merge-base HEAD develop)

test:
	scripts/full_suite.sh --wait --affected-base $(BASE)

test-all:
	uv run pytest

test-round:
	uv run python -m scripts.test_round

check:
	uv run --no-sync python scripts/affected_gate.py --base $(BASE)

lint:
	uv run ruff check feedbax tests scripts

lint-fatal:
	uv run ruff check feedbax tests scripts --select E9,F63,F7,F82 --ignore F722,F821

typecheck:
	scripts/pyright.sh

format:
	uv run ruff format feedbax tests scripts

ci:
	uv lock --check
	scripts/full_suite.sh --no-memo
	$(MAKE) lint-fatal

test-record:
	uv run python -m scripts.suite_record $(ARGS)
