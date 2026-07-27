# Cost-Efficient RAG & LLM-as-Judge Evaluation Suite

An end-to-end implementation and evaluation suite for local serverless RAG architectures, built in the requested structured format.

---

## 1. Directory Structure

```
|-- .env.example
|-- config.py
|-- docs
    |-- sample_docs
        |-- architecture.md
        |-- vector_db_comparison.html
|-- eval
    |-- benchmark_dataset.json
    |-- cost_benchmark.py
    |-- cost_comparison.json
    |-- run_eval.py
|-- README.md
|-- requirements.txt
|-- src
    |-- api.py
    |-- cli.py
    |-- generator.py
    |-- ingestion.py
    |-- metrics.py
    |-- retrieval.py
    |-- vector_store.py
    |-- __init__.py
```

---

## 2. Command Execution Guide

To run the application, navigate to the project directory and use the `src/cli.py` entrypoint.

### Setup and Ingestion
1. Initialize the dataset (sample documents, questions, and adversarial templates):
   ```bash
   python src/cli.py setup-dataset
   ```
2. Ingest documents into the databases:
   ```bash
   python src/cli.py ingest --db lancedb
   python src/cli.py ingest --db qdrant
   python src/cli.py ingest --db faiss
   ```

### Running Evaluations and Benchmarks
3. Run the 20-question RAG comparative harness:
   ```bash
   python src/cli.py run-eval --k 3
   ```
4. Validate the judge and test for biases:
   ```bash
   python src/cli.py test-judge
   ```
5. Calculate database scale costs:
   ```bash
   python src/cli.py cost --queries 10000
   ```

### Starting the Server
6. Boot the FastAPI HTTP service:
   ```bash
   python src/cli.py serve --port 8000
   ```
   Query the service:
   ```bash
   curl -X POST http://127.0.0.1:8000/query -H "Content-Type: application/json" -d "{\"query\": \"What is the default port for SecOps?\", \"k\": 3}"
   ```
