all: install

install:
	@if [ ! -f pyproject.toml ]; then \
		echo "Initialization of uv..."; \
		uv init; \
	fi
	uv sync
	uv pip install torch --index-url https://download.pytorch.org/whl/cpu
	ollama pull qwen3:0.6b

run: install
	uv run python3 -m student index

debug: install
	uv run python3 -m pdb student/__main__.py

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} +
	find . -type d -name ".mypy_cache" -exec rm -rf {} +
	rm -rf .mypy_cache .pytest_cache dist .venv uv.lock .cache/

lint: install
	uv run flake8 student/
	uv run mypy student/ --warn-return-any --warn-unused-ignores --ignore-missing-imports --disallow-untyped-defs --check-untyped-defs

lint-strict: install
	uv run flake8 student/
	uv run mypy student/ --strict --warn-return-any --warn-unused-ignores --ignore-missing-imports --disallow-untyped-defs --check-untyped-defs


.PHONY: all install run debug clean lint lint-strict