# Credit Risk Scoring - Makefile

.PHONY: install test run clean lint format

install:
	pip install -r requirements.txt

install-dev:
	pip install -r requirements.txt
	pip install pytest black flake8

test:
	pytest tests/ -v

run:
	python main.py --mode full --use-sample

run-custom:
	python main.py --mode full --data_path $(DATA)

clean:
	find . -type d -name __pycache__ -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete
	find . -type f -name "*.pkl" -delete
	find . -type f -name "*.log" -delete
	rm -rf reports/figures/*.png
	rm -rf models/*.pkl
	rm -rf logs/

lint:
	flake8 src/ tests/ main.py

format:
	black src/ tests/ main.py

notebook:
	jupyter notebook notebooks/
