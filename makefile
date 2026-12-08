.PHONY: nb2py py2nb examples2md test test-release check lint lint-fatal typecheck format test-record compile-profile

nb2py:
	$(MAKE) -C dev nb2py

py2nb:
	$(MAKE) -C dev py2nb

examples2md:
	@jupytext --to ../examples/markdown//md examples/*.ipynb

BASE ?= $(shell git merge-base HEAD develop)

test:
	scripts/full_suite.sh $(if $(T),--affected-tests $(T),--affected-base $(BASE))

test-release:
	uv lock --check
	$(MAKE) lint-fatal
	uv run --no-sync python scripts/affected_gate.py --reference $(ARGS)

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

test-record:
	uv run python -m scripts.suite_record $(ARGS)

compile-profile:
	uv run --no-sync python scripts/compile_profile.py $(PROJECT) $(if $(STEP),--step $(STEP))
