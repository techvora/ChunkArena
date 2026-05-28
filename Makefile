.PHONY: install test benchmark clean help

CORPUS ?= Central_banks
DEVICE ?= auto

help:
	@echo "ChunkArena — Benchmarking Chunking Strategies for RAG"
	@echo ""
	@echo "Targets:"
	@echo "  make install          Install dependencies from requirements.txt"
	@echo "  make index            Load chunks from JSON into Qdrant"
	@echo "  make benchmark        Run full benchmark on $(CORPUS) corpus"
	@echo "  make test             Run unit tests"
	@echo "  make clean            Remove Qdrant DB, cache files, outputs"
	@echo ""
	@echo "Variables (override with CORPUS=MyCorpus DEVICE=cuda):"
	@echo "  CORPUS                Golden dataset to benchmark (default: Central_banks)"
	@echo "  DEVICE                GPU device (default: auto, tries cuda else cpu)"
	@echo ""
	@echo "Examples:"
	@echo "  make benchmark                           # Central_banks on auto GPU"
	@echo "  make benchmark CORPUS=Banking_system     # Different corpus"
	@echo "  make benchmark DEVICE=cpu                # Force CPU"
	@echo "  make test                                # Run tests"

install:
	pip install -e .
	pip install -r requirements.txt
	@echo "✓ Dependencies installed"

index:
	@echo "Indexing chunks for $(CORPUS) into Qdrant..."
	@export CHUNKARENA_CORPUS=$(CORPUS) && \
		python -m chunkarena.indexing.qdrant_store
	@echo "✓ Indexing complete"

benchmark:
	@echo "Starting benchmark on $(CORPUS)..."
	@export CHUNKARENA_DEVICE=$(DEVICE) CHUNKARENA_GOLDEN_DATASET=$(CORPUS).xlsx && \
		python -m chunkarena.evaluation
	@echo "✓ Done. Output: data/results/current/benchmark_report_*.xlsx"

test:
	python -m pytest tests/unit/ -v
	@echo "✓ All tests passed"

# Internal targets (for CI/CD)
.PHONY: lint format

lint:
	python -m black --check src/ tests/

format:
	python -m black src/ tests/

clean:
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete
	rm -rf .pytest_cache build dist *.egg-info
	@echo "✓ Cache cleaned"

# Docker targets (future)
.PHONY: docker-build docker-run

docker-build:
	docker build -t chunkarena:latest .

docker-run:
	docker run -p 6333:6333 chunkarena:latest make benchmark
