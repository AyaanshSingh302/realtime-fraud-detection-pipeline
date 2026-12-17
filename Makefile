PYTHON ?= .venv/bin/python
UVICORN ?= .venv/bin/uvicorn
PYTEST ?= .venv/bin/pytest

.PHONY: venv install train dev test demo producer docker-up docker-down clean

venv:
	python3 -m venv .venv

install: venv
	.venv/bin/pip install -r requirements.txt

train:
	$(PYTHON) scripts/train_model.py

dev:
	$(UVICORN) app.main:app --reload --host 0.0.0.0 --port 8000

test:
	$(PYTEST) -v

demo:
	$(PYTHON) scripts/demo_e2e.py

producer:
	$(PYTHON) scripts/producer.py --mode http --tps 5 --fraud-rate 0.2 --count 50

docker-up:
	docker compose up --build -d

docker-down:
	docker compose down

clean:
	rm -rf .pytest_cache __pycache__ data/ models/*.joblib models/*.json
