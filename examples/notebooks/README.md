# Notebooks

| Notebook | What it covers | Needs |
|---|---|---|
| `knowledge_tutorial.ipynb` | Part 1: the Qdrant, Chroma and FAISS stores on their own (collections, records, filters, BM25 and which stores have it, strict mode, errors). Part 2: the `KnowledgeBase`, from loading and splitting to hybrid search, tenants, budgets, events and agent tools. Part 4: our stores checked against the official `qdrant-client` and `chromadb` with the same data. | `pip install "orqestra[qdrant,chroma,faiss,pdf]"`, Qdrant and Chroma servers, optionally `OPENAI_API_KEY` |
| `chains_tutorial.ipynb` | Chains and prompt templates from the first template to production behaviour (events, budgets, errors), then a RAG over a PDF (*Mixed Precision Training*, arXiv:1710.03740) answered by Llama 3.2 1B in Ollama, GPT-4o mini and Gemini 3.5 Flash-Lite side by side, and a fully offline version. | `pip install "orqestra[pdf]"`; any of `OPENAI_API_KEY`, `GEMINI_API_KEY`, Ollama with `llama3.2:1b` (missing ones are skipped); `RAG_PDF` for a local copy of the paper, else it is downloaded |
| `chains_vs_langchain.ipynb` | The same PDF RAG built with LangChain and compared with Orqestra: PDF text, retrieval, answers, cost reporting, structured output, streaming, errors, budgets and overhead. | the packages listed at its top, the same keys |
| `knowledge_vs_langchain.ipynb` | Part 3: the same pipeline built with LangChain and compared: answers, scores, keyword and hybrid search, filters, re-imports, tools, speed and code size. Nothing else depends on it. | the packages listed at its top (pin `langchain-qdrant==1.1.0`), the same servers |

The two knowledge notebooks use `shop_corpus.py`, the help centre of a fictional Lagos shop, written to a temporary folder as real files
(Markdown in English, Yoruba and Hausa, CSV, JSON, JSON Lines, HTML, PDF), with the questions they ask.

Servers, as used when the notebooks were run:

```bash
docker run -d --name qdrant -p 6333:6333 -p 6334:6334 qdrant/qdrant
docker run -d --name chroma -p 8000:8000 chromadb/chroma
```

Set `QDRANT_URL`, `CHROMA_HOST` and `CHROMA_PORT` to use other servers. Without `OPENAI_API_KEY` the notebooks use the
offline `HashingEmbedder` (word matching, no model): everything runs, but answers to reworded questions get worse, and
the agent example in section 2.13 is skipped. Each notebook removes the collections it made when it finishes.
