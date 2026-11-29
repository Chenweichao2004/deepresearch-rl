PYTHONPATH := src

.PHONY: test smoke-index smoke-eval serve-retrieval clean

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

clean:
	rm -rf data/indexes/*.db data/indexes/*.db-* outputs/smoke_eval .pytest_cache
	find . -type d -name "__pycache__" -exec rm -rf {} +
