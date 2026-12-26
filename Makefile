PYTHON := .venv/bin/python
PYTEST := .venv/bin/pytest

.PHONY: setup lock test ingest inspect eval demo

setup:
	python3 -m venv .venv
	.venv/bin/pip install --upgrade pip
	.venv/bin/pip install --require-hashes -r requirements.lock
	.venv/bin/pip install --no-deps -e .

# Refresh requirements.lock after changing dependencies in pyproject.toml (needs uv)
lock:
	uv pip compile pyproject.toml --extra dev --universal --python-version 3.11 --generate-hashes --upgrade -o requirements.lock

test:
	$(PYTEST) -v

ingest:
	$(PYTHON) -m langchain_rag ingest

inspect:
	$(PYTHON) -m langchain_rag inspect-chunks --file data/docs/incident_runbook.md

eval:
	$(PYTHON) -m langchain_rag eval --k 3

demo: ingest inspect
	@echo ""
	@echo "--- 1) Retrieve exact error code with Hybrid RRF ---"
	$(PYTHON) -m langchain_rag retrieve "ERR-4021" --mode hybrid --k 3
	@echo ""
	@echo "--- 2) Ask answerable technical question ---"
	$(PYTHON) -m langchain_rag ask "Lỗi ERR-4021 xử lý như thế nào?" --mode hybrid --k 3
	@echo ""
	@echo "--- 3) Ask out-of-scope question (verify refusal) ---"
	$(PYTHON) -m langchain_rag ask "VelaCloud có trung tâm dữ liệu trên sao Hỏa không?" --mode hybrid --k 3
	@echo ""
	@echo "--- 4) Benchmark Vector vs BM25 vs Hybrid ---"
	$(PYTHON) -m langchain_rag eval --k 3
