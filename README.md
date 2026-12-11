# RAG Evaluation Suite

**Measure embedding quality, vector search performance and LLM answer quality on a controlled retrieval-augmented generation workload.**

`Python 3.11–3.13` · `Local-first` · `TOML configuration` · `CSV + JSON reports`

[Quick start](#-quick-start) · [Configuration](#-configuration) · [Metrics](#-metrics) · [Output](#-output) · [Migration](#-migration)

## 🎯 What this project evaluates

| Mode | Question it answers | What remains fixed | Main results |
| --- | --- | --- | --- |
| `embeddings` | Which model retrieves the labeled documents most effectively? | Corpus, chunking, queries, exact cosine search, and K | Hit rate, Precision, Recall, MRR, nDCG, MAP, timing, vector-array size |
| `vector-db` | How closely does a backend reproduce exact search, and how fast is it? | Corpus vectors, query vectors, cosine metric, K, and workload settings | Exact-neighbor recall, labeled relevance, QPS, latency percentiles, ingestion and readiness times |
| `llm` | Which model gives the best answers with the same retrieved evidence? | Encoder, index, retrieved evidence, prompt, cases, and generation options | ROUGE-L, BLEU, optional judge scores, generated answers, and timing |
| `all` | What does performance look like across all three layers? | Shared corpus and explicit case file | One output folder per suite and a run manifest |

```mermaid
flowchart LR
    A["Corpus + cases"] --> B["Extract and chunk text"]
    B --> C["Encode with Sentence Transformers"]
    C --> D["Exact retrieval and embedding metrics"]
    C --> E["Vector DB search vs. exact neighbors"]
    D --> F["Fixed evidence for Ollama models"]
    D --> G["CSV + JSON reports"]
    E --> G
    F --> G
```

The suite combines the original Ollama answer evaluation, Sentence Transformers embedding comparison, and Qdrant, Milvus, and Elasticsearch benchmarks. It uses one loader, one case schema, and one output format. The bundled corpus and questions are synthetic.

## 🚀 Quick start

### 1. Create an isolated environment

Run the commands from the folder containing this README.

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -e .
```

Using the environment's executable directly avoids changing PowerShell's execution policy.

**Linux / macOS**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
```

### 2. Verify the workflow without models or servers

```powershell
.\.venv\Scripts\python.exe -m rag_eval embeddings -c examples/demo.toml
.\.venv\Scripts\python.exe -m rag_eval vector-db -c examples/demo.toml
```

On Linux and macOS, use `rag-eval` after activation in place of the Windows Python invocation. The demo uses deterministic token-count vectors and a NumPy exact baseline. Use a real model and a representative corpus for decisions about quality or performance.

### 3. Install the extras you need

| Extra | Installs | When to use it |
| --- | --- | --- |
| `embeddings` | Sentence Transformers and FAISS | Real encoders and the default exact index |
| `llm` | FAISS, rouge-score, and SacreBLEU | Ollama answer evaluation with reference metrics |
| `pdf` | pdfplumber | PDF text extraction |
| `ocr` | pdfplumber and EasyOCR | Scanned PDF pages; first use can download recognition weights |
| `qdrant`, `milvus`, `elasticsearch` | The corresponding Python client | Benchmarking the corresponding database |
| `dev` | pytest and Ruff | Tests, linting, and formatting |

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[embeddings,llm,pdf,qdrant]"
```

Python 3.12 is a practical choice on Windows, where native wheels depend on the Python version and architecture. Sentence Transformers and EasyOCR use PyTorch. For GPU use, select a compatible PyTorch build for your driver and environment. Model weights may need to be downloaded on first use. Gated models require Hugging Face authentication and access to the model.

### 4. Run a real evaluation

To try a small real encoder with FAISS and the bundled data, run:

```powershell
.\.venv\Scripts\python.exe -m rag_eval embeddings -c examples/minilm.toml
```

For a full comparison, copy `examples/benchmark.toml` to `examples/local.toml` and adapt it. Keep only the encoders you want to evaluate. BGE-M3 and E5-Large require more resources than MiniLM.

```powershell
Copy-Item examples/benchmark.toml examples/local.toml
.\.venv\Scripts\python.exe -m rag_eval embeddings -c examples/local.toml
.\.venv\Scripts\python.exe -m rag_eval vector-db -c examples/local.toml
.\.venv\Scripts\python.exe -m rag_eval llm -c examples/local.toml
.\.venv\Scripts\python.exe -m rag_eval all -c examples/local.toml
```

Use `--output path/to/results` to choose the parent folder. Use `--verbose` to see a traceback after a failure.

## ⚙️ Configuration

TOML paths are relative to the config file. CLI output overrides are relative to the working directory.

| Section | Common settings | What they control |
| --- | --- | --- |
| `[data]` | `corpus`, `queries`, `chunk_words`, `overlap_words` | Source directory, evaluation cases, and word-based passages |
| `[data]` | `cache_dir`, `ocr_languages`, `ocr_dpi`, `ocr_gpu`, `csv_max_rows` | PDF extraction cache, optional OCR and CSV limits |
| `[retrieval]` | `top_k`, `exact_index`, `device`, `batch_size`, `query_batch_size` | Retrieval budget, exact engine, model device, and passage/query batch sizes |
| `[[embedding_models]]` | `name`, `model`, `revision`, `query_prefix`, `passage_prefix` | Model alias, Hugging Face ID or local model directory, optional revision and asymmetric prefixes |
| `[vector_db]` | `embedding`, `workload`, `holdout_fraction`, `query_limit`, `seed` | One encoder and either explicit cases or seeded document holdout |
| `[vector_db]` | `workers`, `warmup`, `repetitions`, `batch_size` | Search concurrency, warmup, number of passes, and ingestion batch size |
| `[[backends]]` | `kind`, `name`, `url`, `index`, `build_params`, `search_params` | Client endpoint and backend-specific algorithm parameters |
| `[llm]` | `models`, `embedding`, `base_url`, `judge`, `temperature`, `seed`, `language` | Ollama candidates, exact retriever, optional judge, and answer controls |
| `[llm]` | `num_ctx`, `max_tokens`, `max_context_chars`, `timeout_s`, `save_context` | Context and response budgets, request timeout, and optional context export |

### Corpus and cases

- Put `.pdf`, `.csv`, `.tsv`, `.html`, `.htm`, `.txt`, or `.md` files under the corpus directory. Supported files in nested folders are included. Empty documents are skipped with a warning.
- CSV and TSV files should have a header. Data rows become field-name/value text. CSV delimiters are detected when possible. `csv_max_rows = 0` reads all rows.
- Set `ocr_languages = ["pt", "en"]` and install the `ocr` extra for scanned pages. PDF pages that already have text bypass OCR. The PDF text cache hashes file content and extraction settings, and stores extracted text.
- Passage length is measured in words. Choose a conservative size for models with small input limits. The tokenizer can truncate long passages independently of the CLI word limit.

```json
[
  {
    "id": "q1",
    "type": "qa",
    "question": "How often are backups tested?",
    "expected_answer": "Once per quarter.",
    "relevant_documents": ["operations/backups.md"]
  }
]
```

Use corpus-relative paths for `relevant_documents`. The legacy names `expected_doc` and `relevant_doc` are supported, as are unique basenames. Unresolvable nonempty labels fail validation. Empty legacy labels count as unlabeled cases. `type` is included in detailed reports so you can split results by category. Embedding evaluation requires source labels. LLM evaluation needs reference answers, a judge, or both, and can also use source labels. Vector search can run without labels in holdout mode.

### Ollama

1. Install and start [Ollama](https://docs.ollama.com/). If the service is inactive, run `ollama serve` in another terminal.
2. Download and confirm each candidate tag, for example `ollama pull gemma2:2b`, then `ollama list`. Configure the installed tags in `llm.models`.
3. For qualitative evaluation, install a separate model and set `llm.judge`. The judge receives the question, generated answer, and retrieved evidence. Invalid output is recorded with an error and blank scores.

Generation uses [Ollama's non-streaming generate endpoint](https://docs.ollama.com/api/generate). Every candidate receives the same evidence. The context is bounded in characters before the request. Set `num_ctx` high enough for the tokenized prompt and response. Oversized prompts can still be truncated by the server.

### Vector databases

Start each configured service before running the CLI. Each backend receives the same normalized vectors and positional IDs. The suite creates a uniquely named temporary index or collection, then attempts to remove it. Use credentials with create, write, search, and delete access to that benchmark namespace. If cleanup fails, the CLI reports the resource name for manual cleanup.

| Backend | Example target | Supported configurations |
| --- | --- | --- |
| [Qdrant](https://qdrant.tech/documentation/quickstart/) | `http://127.0.0.1:6333` | `HNSW`, exact `FLAT`, or `url = ":memory:"` for an exact local smoke test |
| [Milvus Standalone](https://milvus.io/docs/install_standalone-docker-compose.md) | `http://127.0.0.1:19530` | `FLAT`, `HNSW`, `IVF_FLAT`, `IVF_PQ` |
| [Elasticsearch 8.x](https://www.elastic.co/guide/en/elasticsearch/reference/8.19/docker.html) | `https://localhost:9200` | `hnsw`, `int8_hnsw`, or exact script scoring via `flat` |

Use the linked setup instructions or an existing test endpoint. Set `token_env` to the **name** of an authentication variable such as `ELASTIC_API_KEY`. Elasticsearch with a local CA also needs `ca_certs` pointing to the matching CA file. Supply a Milvus token in the format expected by its server. Omit `token_env` for a local service without authentication.

When benchmarking Qdrant HNSW, check `reported_indexed_vectors`. A small dataset may still use a scan. For Milvus IVF, choose parameters and a corpus large enough to train the index. IVF-PQ also requires the vector dimension to be divisible by `m`. Elasticsearch builds HNSW during ingestion. Its readiness time measures the subsequent refresh.

Use `workload = "queries"` to measure labeled retrieval and exact-neighbor fidelity together. With `workload = "holdout"`, whole documents are withheld by a seeded split and their passages are encoded as queries. With no configured backends, the command reports the exact baseline alone.

## 📊 Metrics

### Document retrieval quality

The first K **chunks** are scored. A relevant source receives credit at its first occurrence only, and duplicate chunks still consume rank positions. The database suite caps K at the number of indexed chunks.

| Metric | Interpretation |
| --- | --- |
| `hit_at_k` | Whether at least one labeled source was found |
| `precision_at_k` | Unique relevant sources found divided by the retrieval budget K |
| `recall_at_k` | Unique relevant sources found divided by all labeled relevant sources |
| `reciprocal_rank_at_k` / `mrr_at_k` | Inverse rank of the first relevant source, or its mean across cases |
| `ndcg_at_k` | Binary relevance discounted at lower ranks and normalized by the ideal ranking |
| `average_precision_at_k` / `map_at_k` | Sum of precision at relevant ranks divided by the number of relevant items that can fit in K, then averaged across cases for MAP |

### Vector search

`neighbor_recall_at_k` measures overlap with the **exact top-K chunk IDs**. It is separate from ground-truth document recall. Equal or near-equal scores can produce different valid tie orders between libraries. The report keeps exact and observed chunk IDs for inspection. QPS is measured calls divided by wall-clock time after warmup. p50, p95, and p99 include transport overhead; query encoding is excluded.

### Answers and timing

- **ROUGE-L F1** measures longest-common-subsequence overlap on Unicode word tokens. **Sentence BLEU** measures n-gram overlap. Both are normalized to 0–1.
- **Faithfulness, relevance, fluency, and coherence** are optional judge scores. The judge uses a 1–10 rubric, exported divided by 10. Interpret them alongside manual review and the selected judge.
- **Retrieval estimates** add exact search and encoding time. `query_batch_size = 1` measures each query individually. With larger batches, the batch time is allocated evenly to its queries. The pipeline estimate adds generation and excludes judge and setup costs.
- **Embedding footprint** is the normalized float32 array size in MiB. Model memory and indexing overhead are outside that measurement.

## 📦 Output

```text
artifacts/
└── run-YYYYMMDDTHHMMSSZ-xxxxxxxx/
    ├── run.json
    ├── embeddings/
    │   ├── details.csv
    │   ├── summary.csv
    │   └── summary.json
    ├── vector-db/  # same three report files
    └── llm/        # same three report files
```

- **`run.json`** contains resolved settings, normalized input fingerprints, counts, completion status, and installed dependency versions. A failure in a later suite leaves completed earlier reports available.
- **`details.csv`** has one row per case/model or case/backend/repetition. List cells contain JSON arrays. LLM output includes generated and reference answers. Full evidence export is optional.
- **`summary.csv` and `summary.json`** contain one aggregate row per model or backend. A missing score is represented as an empty CSV cell or a JSON null when the field is present.

Reports can include questions, answers, filenames, and optional evidence. Keep private corpora, caches, and reports outside version control. A remote Ollama endpoint receives the prompts and retrieved evidence. A remote vector database receives the generated vector data and IDs.

## 🔁 Migration

| Original inputs | New configuration |
| --- | --- |
| `embedding-evaluation 1/data/pdfs` and `data/queries.json` | Set `data.corpus` and `data.queries` in a dedicated config and run `embeddings`. |
| `llm_eval_rag_ollama/docs` and `test_cases/test_cases_25.json` | Point an LLM config to these paths. Set `llm.language = "Brazilian Portuguese"` if needed and run `llm`. |
| Original vector DB scripts | Configure one encoder and the needed backend entries. Use `holdout` for unlabeled corpora and `queries` for explicitly labeled searches. |

Absolute paths are supported. For Windows paths, use TOML literal strings, for example `corpus = 'C:\data\documents'`. The suite rebuilds exact indices in memory and does not load legacy pickle files. Within `all`, modes reuse exact query indices for matching aliases. Historical CSV scores can differ because duplicate documents are credited once, document recall and exact-neighbor agreement are distinct, and holdout is document-disjoint.

## 🧪 Development and troubleshooting

```bash
python -m pip install -e ".[dev,llm]"
python -m pytest
python -m ruff check .
python -m ruff format --check .
```

| Symptom | Check |
| --- | --- |
| No usable documents or a label is missing | Directory, extension, OCR for scanned PDFs, and relative paths or unambiguous basenames. |
| An embedding model cannot load | Model ID, cache, network access, device, and PyTorch/Transformers compatibility. |
| Ollama fails or responses are too short | Server URL, installed tag, RAM/VRAM, timeout, `num_ctx`, and `max_tokens`. |
| Database authentication or TLS errors | Endpoint, token variable, server/client version, and CA file. |
| ANN results look identical to the baseline | Corpus size, algorithm, indexing status, ties, and fallback search strategy. |

`src/rag_eval/` separates corpus extraction, metrics, exact retrieval, vector adapters, Ollama, suite orchestration, and reporting. `examples/` holds configurations and a synthetic demo corpus.
