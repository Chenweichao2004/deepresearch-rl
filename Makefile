PYTHONPATH := src

.PHONY: test smoke-index smoke-eval serve-retrieval day2-prepare day2-preflight day2-bench day2-diag day2-all clean

test:
	PYTHONPATH=$(PYTHONPATH) python3 -m unittest discover -s tests -v

smoke-index:
	PYTHONPATH=$(PYTHONPATH) python3 scripts/build_bm25_index.py \
		--corpus data/smoke/corpus.jsonl \
		--output data/indexes/smoke.db \
		--overwrite

smoke-eval: smoke-index
	PYTHONPATH=$(PYTHONPATH) python3 scripts/run_smoke_eval.py \
		--index data/indexes/smoke.db \
		--output-dir outputs/smoke_eval

serve-retrieval: smoke-index
	PYTHONPATH=$(PYTHONPATH) python3 scripts/start_retrieval_server.py \
		--index data/indexes/smoke.db \
		--host 127.0.0.1 \
		--port 8080

day2-prepare:
	PYTHONPATH=$(PYTHONPATH) python3 scripts/prepare_datasets.py \
		--mode smoke \
		--output-dir data/processed

day2-preflight: smoke-index day2-prepare
	PYTHONPATH=$(PYTHONPATH) python3 scripts/cloud/preflight_check.py \
		--train-file data/processed/train_hotpot_musique.jsonl \
		--val-file data/processed/val_all_4benchmarks.jsonl \
		--index data/indexes/smoke.db

day2-bench: smoke-index
	PYTHONPATH=$(PYTHONPATH) python3 scripts/benchmark_retrieval.py \
		--index data/indexes/smoke.db \
		--threads 8 \
		--requests 200

day2-diag:
	PYTHONPATH=$(PYTHONPATH) python3 scripts/run_day2_diagnostics_dryrun.py \
		--output-dir outputs/day2_diagnostics

day2-all: day2-preflight day2-bench day2-diag

clean:
	rm -rf data/indexes/*.db data/indexes/*.db-* data/processed outputs/smoke_eval outputs/day2_diagnostics .pytest_cache
	find . -type d -name "__pycache__" -exec rm -rf {} +
