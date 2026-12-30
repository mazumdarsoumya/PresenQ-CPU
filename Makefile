.PHONY: install lint test reproduce check package

install:
	python -m pip install -e ".[dev]"

lint:
	ruff check src tests scripts

test:
	pytest -q

reproduce:
	presenq reproduce

check: lint test reproduce

package:
	python -m pip wheel --no-deps -w build/dist .
