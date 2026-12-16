.PHONY: test test-all test-release lint lint-fatal typecheck format test-record compile-profile first-read-profile edit-profile window-reads

BASE ?= $(shell git merge-base HEAD develop)

export T

test: lint-fatal
	$(if $(FAILED),scripts/full_suite.sh --failed,$(if $(T),scripts/full_suite.sh --affected-tests "$$T",uv run --no-sync python scripts/affected_gate.py --base $(BASE)))

test-all:
	scripts/full_suite.sh --whole --affected-base $(BASE)

test-release:
	uv lock --check
	$(MAKE) lint-fatal
	uv run --no-sync python scripts/affected_gate.py --reference $(ARGS)

lint:
	uv run ruff check feedbax tests scripts

lint-fatal:
	uv run --no-sync ruff check feedbax tests scripts --select E9,F63,F7,F82,B023 --ignore F722,F821

typecheck:
	scripts/pyright.sh

format:
	uv run ruff format feedbax tests scripts

test-record:
	uv run python -m scripts.suite_record $(ARGS)

compile-profile:
	uv run --no-sync python scripts/compile_profile.py $(PROJECT) $(if $(STEP),--step $(STEP))

first-read-profile:
	uv run --no-sync python scripts/first_read_profile.py $(FOLDER) $(ARGS)

edit-profile:
	uv run --no-sync python -m scripts.edit_profile $(PROJECT) $(EDITS) $(ARGS)

window-reads:
	uv run --no-sync python -m scripts.window_reads $(PROJECT) $(ARGS)
