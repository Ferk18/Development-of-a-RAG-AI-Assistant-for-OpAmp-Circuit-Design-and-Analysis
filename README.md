# Circuit Doctor: OpAmp RAG Assistant

Local educational assistant for OpAmp design and troubleshooting. It uses Ollama for chat and embeddings, ChromaDB for local vector search, PyMuPDF for PDF extraction, and Streamlit for the interface.

<img width="1917" height="1078" alt="image" src="https://github.com/user-attachments/assets/fd7dfd0a-6102-40f1-b739-9cc498faddaa" />

<img width="1575" height="727" alt="image" src="https://github.com/user-attachments/assets/483f7a3d-e07d-4da6-89bb-0aea6c62d85b" />

## Updates

- PDF text is chunked near paragraph/sentence boundaries with overlap and page/category metadata.
- Chroma access is lazy, so the app can open before a collection is built.
- Indexing embeds all source material before replacing the existing collection and uses stable IDs to make rebuilds repeatable.
- Retrieval supports a cosine-distance relevance cutoff and reports source, page, category, and distance.
- The prompt separates retrieved reference data from instructions, asks the model to disclose missing evidence, and requires source/page citations.
- The app offers **RAG** and **Baseline (no retrieval)** using the same selected model. Conversation history is isolated by mode for a fairer comparison.
- `evaluate_retrieval.py` measures source hit rate/Recall@5 and MRR against eight questions with expected source documents.

## Setup

1. Install and start [Ollama](https://ollama.com/), then download a chat model and the embedding model:

   ```powershell
   ollama pull llama3.2:3b
   ollama pull nomic-embed-text
   ```

2. Create and activate a Python environment, then install requirements:

   ```powershell
   py -m venv .venv
   .\.venv\Scripts\Activate.ps1
   python -m pip install -r requirements.txt
   ```

3. Rebuild the Chroma index whenever PDFs in `knowledge_base/raw_docs/` change:

   ```powershell
   python -m rag.vector_database
   ```

4. Start the final app:

   ```powershell
   python -m streamlit run app_v2.py
   ```

`app_v1.py` is retained as the first baseline prototype. In `app_v2.py`, choose Baseline or RAG for each prompt. Compare answers for the same question and model; the baseline has no retrieved references by design.

## Evaluation

Run retrieval evaluation after indexing:

```powershell
python evaluate_retrieval.py
```

The script writes `evaluation_results.json`, with per-question expected/retrieved sources, Success@5 (whether at least one expected source appears in the top five) and MRR. Baseline retrieval hit rate is 0 by definition because it retrieves nothing. This measures retrieval only; it does **not** establish that generated claims are correct or that citations support each claim. For the report, compare paired baseline/RAG answers with the same model and ask reviewers to score factual correctness, evidence support, completeness, and usefulness (for example, 1–5), while recording unsupported claims and latency.

## Known limitations and next steps

- PDF extraction may lose table layout, equations, and diagrams. Verify datasheet values on the cited page.
- The embedding and chat models are local dependencies; they must be installed in Ollama. The similarity cutoff is configurable in `rag/retriever.py` and should be calibrated against the evaluation queries.
- Current retrieval is dense vector search only. A larger evaluation set, table-aware extraction, hybrid keyword/vector search, and human review of citation entailment would improve reliability.
- This is an educational prototype, not a substitute for datasheets, circuit simulation, or laboratory safety procedures.
