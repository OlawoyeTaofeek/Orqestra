# Knowledge: search your own documents

A knowledge base holds your documents in a form a program can search by meaning and by words. An agent given its
search tool answers from your documents and cites them. This is often called RAG (retrieval-augmented generation).

```python
import orqestra as oq
from orqestra.knowledge import KnowledgeBase

kb = KnowledgeBase("shop-docs", embedder="openai:text-embedding-3-small")
kb.add("policies/")
hits = kb.search("Can I return shoes after 10 days?")
agent = oq.Agent("openai:gpt-4o-mini", tools=[kb.as_tool("search_policies", "The shop's policies.")])
```

What happens: each file is read into documents, each document is cut into chunks, each chunk is turned into a vector
by the embedding model and stored with its text and labels. A search embeds the question, finds the nearest chunks,
ranks the chunks that contain the question's words, and fuses the two lists.

## Contents

1. [Creating a knowledge base](#creating-a-knowledge-base)
2. [Adding documents](#adding-documents)
3. [Searching](#searching)
4. [Filters](#filters)
5. [Vector stores](#vector-stores)
6. [Embedding models](#embedding-models)
7. [Splitting](#splitting)
8. [Agents and tools](#agents-and-tools)
9. [Tenants](#tenants)
10. [Cost, budgets and traces](#cost-budgets-and-traces)
11. [Writing a store for another database](#writing-a-store-for-another-database)
12. [What is not built yet](#what-is-not-built-yet)

## Creating a knowledge base

```python
from orqestra.knowledge import KnowledgeBase, split
from orqestra.knowledge.stores import QdrantStore

kb = KnowledgeBase(
    "shop-docs",                                  # the collection's name: 3-63 letters, digits, _ or -
    embedder="openai:text-embedding-3-small",     # a model name, or an Embedder
    store=QdrantStore(url="http://localhost:6333"),  # default: a SQLite file at .orqestra/knowledge.db
    split=split.by_heading(max_size=1500),        # default: split.recursive(1000, 150)
    metric="cosine",                              # or "dot", "euclidean"; fixed when the collection is created
)
```

Every method has an async twin: `add`/`aadd`, `add_text`/`aadd_text`, `search`/`asearch`, `delete`/`adelete`,
`count`/`acount`, `drop`/`adrop`, `close`/`aclose`. Use the `a...` ones inside async code.

## Adding documents

```python
from orqestra.knowledge import Document

kb.add("policies/")                                   # a folder, read recursively
kb.add("handbook.pdf", "prices.csv")                  # files
kb.add("https://example.com/faq")                     # a web page (public addresses only)
kb.add_text("We open 8am to 6pm.", source="opening-hours", metadata={"lang": "en"})
kb.add([Document("...", source="crm/ticket-41", metadata={"kind": "ticket"})])
kb.add("policies/", metadata={"team": "support"})     # labels added to every document
```

| Kind | Becomes | Needs |
|---|---|---|
| `.txt` `.md` `.markdown` `.mdx` `.rst` `.log` | one document | nothing |
| `.html` `.htm` | one document, cleaned to Markdown (menus and scripts removed) | nothing |
| `.csv` `.tsv` | one document per row, as `column: value` lines, with `row` in its metadata | nothing |
| `.json` | one per item of a top-level list (`item` in metadata), else one | nothing |
| `.jsonl` `.ndjson` | one per line (`line` in metadata) | nothing |
| `.pdf` | one per page (`page` in metadata) | `pip install "orqestra[pdf]"` |
| `https://...` | one (a PDF: one per page) | nothing |

### PDFs

Each page becomes a document. Its metadata:

| Key | What it is |
|---|---|
| `page` | the page number, from 0 (citations and prompts show it from 1) |
| `page_label` | the number printed on the page (`"iv"` in a preface) |
| `total_pages` | pages in the PDF |
| `section` | the section in progress at the top of the page, from the PDF's bookmarks |
| `section_starts` | the sections that begin on the page, joined by `" \| "` |
| `title`, `author`, `subject`, `keywords`, `creator`, `producer` | what the PDF says about itself, when it says it |
| `creationdate`, `moddate` | its dates, ISO 8601 |
| `ocr` | `True` when the page's text includes text read from images |

The PDF's title, else the file name, is the document's `title`. These are the keys LangChain's `PyPDFLoader` uses,
plus the sections and OCR flag; its `page` counts from 0, and empty fields are left out here. A page's `section`
reaches its chunks, so `format_hits` labels a passage "Field Guide, 2 Refunds, page 4".

**Clean text** (`clean=True`, the default):

- typographic ligatures become letters ("ﬂoat" is stored as "float") and invisible characters (soft hyphens,
  zero-width spaces) are removed, so keyword search finds the words;
- a word hyphenated across a line break is joined, keeping the hyphen when the hyphenated form appears elsewhere in
  the same PDF ("half-\nprecision" stays "half-precision" in a paper that writes it that way);
- running headers, footers and page numbers are removed (`strip_repeated=False` keeps them): a line counts as one
  when it sits at the top, or at the bottom, of at least half of the pages and of three or more, with numbers
  compared alike ("Page 3 of 12", "iv"). Only the first and last three lines of a page (a third of a short page) are
  looked at, and a page is never emptied.

On *Mixed Precision Training* (arXiv:1710.03740) this removes the line "Published as a conference paper at ICLR 2018"
from all 12 pages and the page numbers, and fixes 33 ligatures and 45 split words.

**Every option:**

```python
from orqestra.knowledge import iter_pdf, load_pdf

load_pdf("report.pdf", password="...")             # an encrypted PDF (a wrong or missing password says which)
load_pdf("report.pdf", mode="single")              # the whole PDF as one document, pages joined by "\n\f"
load_pdf("report.pdf", pages=range(10))             # the first 10 pages (from 0)
load_pdf("report.pdf", extraction="layout")        # keep columns and spacing (tables), at some cost to flowing text
load_pdf("scan.pdf", ocr="rapidocr")               # text inside images, and scanned PDFs: pip install "orqestra[ocr]"
load_pdf("scan.pdf", ocr=my_ocr)                   # your own OCR: a function from PNG bytes to text
load_pdf("report.pdf", clean=False)                # pypdf's text unchanged
load_pdf("https://arxiv.org/pdf/1710.03740v3")     # a web address (public addresses only, max_bytes=50 MB)
load_pdf(pdf_bytes, source="uploads/report.pdf")   # bytes, named for citations
for page in iter_pdf("book.pdf"): ...              # one page at a time, as it is read
kb.add(load_pdf("report.pdf", password="..."))     # documents go straight into a knowledge base
```

**OCR.** `ocr="rapidocr"` uses RapidOCR, the engine LangChain's `extract_images` uses; its models ship inside the
package, so it works offline. Every image of at least 32 by 32 pixels is read and its text added after the page's
text, and a scanned PDF (pages that are only images) becomes readable. It is slow (about a second per image on a
laptop, plus a few seconds to load the models once) and not perfect: on a clean test scan it read "Kola Market" as
"KolaMarket". Without `ocr`, a scanned PDF is refused with an error that says how to read it. Images in a format no
installed codec can decode (JBIG2, for example) are skipped and counted in `unread_images`.

**Lazy reading.** `iter_pdf` returns pages as they are read. It learns the running headers and hyphenated words from
the first 8 pages before returning the first one, then keeps learning hyphenated words, so a page may differ slightly
from `load_pdf`, which learns from all pages first. On the arXiv paper the two give identical pages.

`add` returns an `AddResult`:

```python
result = kb.add("policies/")
result.documents   # new or changed documents indexed
result.chunks      # chunks embedded and stored
result.unchanged   # documents already indexed exactly as they are: nothing was embedded or paid for
result.skipped     # ("policies/logo.png: not a readable kind (.png)", ...): never lost silently
result.cost_usd    # what embedding cost (None when unknown or free)
```

**Running an import again is cheap and safe.** A document is identified by its `id`, else its `source`, else its
text. Adding it again does nothing when its text, labels and splitter are unchanged, and replaces all of its old
chunks when anything changed. A crash part-way through is repaired by the next `add`: a document whose chunks were not
all written is indexed again.

Remove documents by the `Document`, or the id or source they were added with. A source removes every document read
from it (all rows of a CSV, items of a JSON file, pages of a PDF), for the current tenant only; an unknown source
removes nothing. Files loaded from disk are recorded by their full path, with forward slashes:

```python
kb.delete(Path("docs/policies/refunds.md").resolve().as_posix())
kb.delete("refund-policy")   # a document added with id="refund-policy" or source="refund-policy"
kb.drop()                    # the whole collection, every tenant's documents included
```

## Searching

```python
hits = kb.search("refund for a damaged blender", k=4)

for hit in hits:
    hit.rank            # 1 is the best
    hit.score           # higher is better (see "Scores" below)
    hit.scores          # {"dense": 0.81, "keyword": 4.2, "fused": 0.032}
    hit.text            # the chunk's text
    hit.source          # "policies/refunds.md"
    hit.chunk.page      # 2 for the third page of a PDF
    hit.chunk.section   # "Refunds > Damaged items", when split by heading
    hit.metadata        # your labels
    hit.citation()      # a Citation: title, url, the text and its character positions
```

| `mode=` | Finds | Use it for |
|---|---|---|
| `"auto"` (default) | hybrid when keyword ranking is available, else dense | almost everything |
| `"dense"` | the nearest vectors: similar meaning | questions in other words than the documents |
| `"keyword"` | BM25 on the words | codes, names, numbers: `ORD-1001`, `Section 12(b)` |
| `"hybrid"` | both lists, fused by rank (reciprocal rank fusion) | the best of both |

Other options:

- `mmr=0.5`: maximal marginal relevance. Picks passages that are relevant *and* unlike each other, so five hits are
  not five copies of one paragraph. `1.0` is pure relevance, `0.0` pure variety.
- `min_score=0.3`: leave out dense matches below a similarity.
- `fetch_k=40`: candidates gathered before fusion or MMR (default `max(4k, 20)`).
- `filter=...`: see below.

Keyword search keeps diacritics: `ọjà` matches `Ọjà` but not `oja`. There is no stemming: `refunds` does not match
`refund`. Dense search covers that.

**Scores** are on one scale per mode: cosine similarity (-1 to 1) for dense search with the cosine metric, the dot
product or minus the distance for the other metrics, BM25 for keyword search, and the fused rank score for hybrid.
Compare scores within one search, not across modes.

A `Retriever` keeps search settings together:

```python
policies = kb.retriever(k=3, mode="hybrid", filter={"kind": "policy"}, mmr=0.6)
policies.search("damaged items")
```

## Filters

Filters select chunks by their labels, before the nearest ones are chosen, so a filter never shortens the result list.

```python
from orqestra.knowledge import F

kb.search("...", filter=F("lang") == "yo")
kb.search("...", filter=(F("year") >= 2024) & F("kind").is_in(["policy", "faq"]))
kb.search("...", filter=(F("lang") == "yo") | (F("lang") == "ha"))
kb.search("...", filter=~(F("draft") == True))
kb.search("...", filter={"lang": "yo", "year": {"$gte": 2024}})    # the same, as a dictionary
```

Operators: `==`, `!=`, `>`, `>=`, `<`, `<=`, `is_in`, `not_in`, `&` (and), `|` (or), `~` (not). As a dictionary:
`$eq $ne $gt $gte $lt $lte $in $nin $and $or $not`.

The same filter means the same thing on every store (the conformance kit checks it):

- Values are `str`, `int`, `float` or `bool`. `True` is not `1`.
- Ranges compare numbers only; `1` and `1.0` are equal.
- A chunk without the field matches `!=` and `not_in`, and nothing else.
- `~` is exact negation.

Chroma cannot express `~` with these rules, so the Chroma store refuses a filter that uses it (write `!=` or
`not_in` instead). Every refusal happens before any call, with `UnsupportedFilterError`.

Labels: keys are letters, digits, `_` and `-` (not starting with `_`, which Orqestra uses for its own: `_source`,
`_document`, `_chunk` ...). Values are `str`, `int`, `float` or `bool`. You can filter on Orqestra's keys too:
`F("_source") == "policies/refunds.md"`.

## Vector stores

| Store | Install | Keeps data | Keyword ranking (BM25) | Good for |
|---|---|---|---|---|
| `MemoryStore()` | nothing | no | yes, in Python | tests, notebooks |
| `SQLiteStore("kb.db")` | nothing | a file | yes, SQLite FTS5 | one machine, up to roughly 100,000 chunks |
| `FaissStore(path=None)` | `orqestra[faiss]` | a folder, optional | no: the knowledge base keeps an index beside it | fast exact search in one process, millions of vectors |
| `QdrantStore(...)` | `orqestra[qdrant]` | server, Qdrant Cloud, or a folder | **yes, Qdrant's own** | production, several machines |
| `ChromaStore(...)` | `orqestra[chroma]` | server, Chroma Cloud, or a folder | Chroma Cloud only (`keyword="native"`); otherwise an index beside it | production, several machines |

### Where keyword ranking comes from

BM25 ranks chunks by the words they share with the question, rare words counting more. Orqestra uses the database's
own ranking wherever the database has one:

- **Qdrant ranks by BM25 itself.** On Qdrant 1.20 or later, a full-text index on the chunk text with BM25 scoring
  (Qdrant tokenizes and ranks, `TextQuery`). On older servers, BM25 sparse vectors: Orqestra writes each word's
  term-frequency weight and Qdrant applies the inverse document frequency of the whole collection (`Modifier.IDF`).
  `keyword="auto"` (the default) picks the first when the server allows it. Both keep diacritics ("ọjà" is not "oja")
  and do no English stemming, which would damage Yoruba, Hausa or Swahili words. Either way the *client* library must
  be `qdrant-client` 1.20 or later (`orqestra[qdrant]` installs it); with an older one the store refuses to start and
  says so. Note that `langchain-qdrant` 1.2 pins `qdrant-client<1.16`; `langchain-qdrant` 1.1 works with 1.20.
- **Chroma ranks by BM25 only on Chroma Cloud** (and distributed Chroma). A single-node server or a local folder
  refuses sparse indexes ("Sparse vector indexing is not enabled in local", chromadb 1.5.9), and its Search API is not
  implemented locally. `ChromaStore.cloud(...)` uses Chroma's BM25 (`keyword="native"`); that path is **not yet
  tested against Chroma Cloud**.
- **FAISS has no keyword ranking at all.**

For a store without its own ranking, the knowledge base keeps a keyword index beside it. For a store that keeps
nothing on disk this happens automatically, in memory. For a store that keeps data, say where the index lives:

```python
kb = KnowledgeBase("docs", embedder=..., store=ChromaStore(host="localhost"), keyword_index=stores.SQLiteStore("keywords.db"))
```

Without one, `mode="auto"` uses dense search and `mode="keyword"` explains what to add. If you add a keyword index to a
knowledge base that already holds documents, call `kb.rebuild_keyword_index()` once: it copies the stored text, and
embeds nothing.

### Qdrant

```python
from orqestra.knowledge.stores import QdrantStore

QdrantStore(url="http://localhost:6333")                      # Docker: docker run -p 6333:6333 qdrant/qdrant
QdrantStore(url="https://xyz.cloud.qdrant.io", api_key=...)   # Qdrant Cloud (or QDRANT_API_KEY in the environment)
QdrantStore(host="localhost", prefer_grpc=True)               # gRPC (port 6334): faster for large imports
QdrantStore(path="./qdrant-data")                             # local mode: a folder, no server
QdrantStore()                                                 # local mode in memory, for tests
```

- **Qdrant Cloud's strict mode.** New Cloud collections refuse to filter, count or delete on a field without a
  payload index. The knowledge base indexes the fields it filters on when it creates a collection (document id, chunk
  number, tenant, and the ones in `indexes={"lang": "keyword", "year": "integer"}`). With `auto_index=True` (the
  default), a filter refused for a missing index creates that index and runs again, once per field. With
  `auto_index=False`, the error says which index to create.
- **Tenants.** The tenant field gets a keyword index with `is_tenant=True`, so Qdrant keeps each tenant's points
  together.
- **Retries.** A refused connection, a timeout, a rate limit (429) or a busy server (502, 503, 504) is retried with
  backoff (`retries=3`). A wrong API key fails at once, with a message that says so.
- `await store.health()` checks the connection and returns the server's version.
- Other options: `on_disk=True` keeps vectors on disk, `timeout=` sets seconds per request, `keyword=None` turns
  keyword ranking off.
- Qdrant accepts only UUIDs and whole numbers as ids; the store converts other ids and gives you back your own.
- **Qdrant's own client.** The store's methods are Orqestra's interface: `async`, and the same on every store.
  For anything Qdrant-specific, `store.sync_client` is the official synchronous `QdrantClient`, connected to the same
  server with the same key (`store.sync_client.get_collection(name).points_count`, `.scroll(...)`), and `store.client`
  the asynchronous one. Read through them freely; write through the store, which stores the text in `page_content` and your
  metadata, with your id as `_oq_id`, under `metadata`. In local mode only `store.client` exists.

### Chroma

```python
from orqestra.knowledge.stores import ChromaStore

ChromaStore(host="localhost", port=8000)                      # `chroma run --port 8000`, or Docker: chromadb/chroma
ChromaStore(host="chroma.example.com", ssl=True, headers={"Authorization": "Bearer ..."})
ChromaStore(host="localhost", tenant="acme", database="support", create_database=True)
ChromaStore.cloud(api_key=..., database="support")            # or CHROMA_API_KEY, CHROMA_TENANT, CHROMA_DATABASE
ChromaStore(path="./chroma-data")                             # a folder, no server
ChromaStore()                                                 # in memory, for tests
```

- **Tenants and databases.** Chroma keeps collections inside databases inside tenants. `tenant=` and `database=`
  choose them; `create_database=True` creates a missing one on a server or folder (Chroma Cloud databases are made in
  its dashboard). This is strict isolation between applications or customers; the knowledge base's `tenant_key` also
  separates customers inside one collection.
- **Chroma Cloud's limits are checked before any call**: 300 records per write (larger writes are split), 300 results
  per query, 8 conditions per filter, 16,384 bytes per chunk and 32 metadata keys per chunk (published at
  [docs.trychroma.com/cloud/quotas-limits](https://docs.trychroma.com/cloud/quotas-limits), read 2026-12-27). A
  server's own batch limit is read from it.
- **Filters**: everything except `~` (not), refused before any call; write `!=` or `not_in`.
- **Retries** as for Qdrant. The client is made on first use, so creating a store never waits on the network.
- `await store.health()` checks the connection and returns Chroma's version, tenant and database.
- Chroma's own upsert merges labels; the store replaces them, like every other store.

Every store's synchronous client runs in a worker thread, so searches do not block the event loop. With the cosine
metric, Qdrant and FAISS store vectors normalised to length 1, so vectors they return are normalised.

### Testing against your own servers

`tests/integration/test_vector_stores_live.py` runs the conformance kit, Qdrant's strict mode, gRPC, Chroma
databases and a full knowledge-base round trip (two tenants, re-adding, dense, keyword and hybrid search, filters,
deletes) against real servers:

```bash
docker run -d -p 6333:6333 -p 6334:6334 qdrant/qdrant
chroma run --port 8000            # comes with pip install "orqestra[chroma]"

OQTEST_QDRANT_URL=http://localhost:6333 OQTEST_CHROMA_HOST=localhost \
OQTEST_EMBEDDER=openai:text-embedding-3-small \
python -m pytest -v tests/integration/test_vector_stores_live.py
```

Add `QDRANT_API_KEY` with a Cloud URL, `OQTEST_CHROMA_CLOUD=1` with `CHROMA_API_KEY` for Chroma Cloud, and
`OQTEST_CHROMA_TOKEN` / `OQTEST_CHROMA_SSL=1` for a protected Chroma server. Without `OQTEST_EMBEDDER`, the checks
embed offline. Everything they create is named `oq-live-...` or `oq-conformance-...` and dropped at the end.

## Embedding models

```python
from orqestra.knowledge import FunctionEmbedder, HashingEmbedder, ModelEmbedder

KnowledgeBase(..., embedder="openai:text-embedding-3-small")
KnowledgeBase(..., embedder="ollama:nomic-embed-text")                 # a local model, no internet
KnowledgeBase(..., embedder=ModelEmbedder("openai:text-embedding-3-large", dimensions=1024))
KnowledgeBase(..., embedder=ModelEmbedder("together:BAAI/bge-base-en-v1.5", query_prefix="query: "))
KnowledgeBase(..., embedder=FunctionEmbedder(SentenceTransformer("BAAI/bge-small-en").encode, name="bge-small-en"))
KnowledgeBase(..., embedder=HashingEmbedder())                         # offline word matching, for tests
```

Providers that serve embeddings today: OpenAI, Mistral, Together, Fireworks, Qwen, Ollama and Hugging Face.
`ModelEmbedder` sends texts in batches (`batch_size=64`), keeps recent vectors in memory so an unchanged text is not
paid for twice (`cache_size=10_000`), and adds `query_prefix` / `document_prefix` for models that need them.

A collection records the embedding model's name. Using a different model with it raises `EmbeddingMismatchError`
before anything is embedded: vectors from two models cannot be compared, and mixing them would give wrong results
silently. To change models, use a new collection name (or `drop()` and add again).

## Splitting

```python
from orqestra.knowledge import split

split.recursive(size=1000, overlap=150)           # default: paragraphs, then lines, sentences, words, characters
split.by_sentence(size=800, overlap=100)          # whole sentences
split.by_heading(max_size=2000)                   # one chunk per Markdown section, labelled with its heading path
split.markdown(size=1500)                         # Markdown structure, never cutting inside a code block that fits
split.code("python", size=1500)                   # classes, functions, blocks: split.languages() lists 31
split.by_tokens(500, 50, encoding="cl100k_base")  # sizes in model tokens
split.semantic("openai:text-embedding-3-small")   # cut where the topic changes
split.by_characters(size=500, overlap=50)         # fixed windows
split.whole()                                     # one chunk per document: FAQ entries, product descriptions
```

What every splitter guarantees, checked by tests with over a thousand random documents:

- `piece.text == document[piece.start:piece.end]`, so a citation points at the exact text (`chunk.start`, `chunk.end`).
- No chunk is longer than `size`, unless a single word is.
- Each chunk adds text the one before did not have, and together they cover all the text.
- Overlap repeats whole parts (sentences, words), never half a word.

**Sentences** end after `. ! ? …`, after the Arabic, Devanagari and Ethiopic stops (`؟ । ።`), and after the CJK
stops (`。！？`), which need no space. Not after "Dr.", "Mr.", "e.g.", "p.m." or an initial ("J. K. Bello"), and closing
quotes stay with their sentence.

**Code.** `split.code(language)` knows Python, JavaScript, TypeScript, Java, Kotlin, Scala, Go, Rust, C, C++, C#, PHP,
Swift, Dart, Solidity, Ruby, Elixir, Lua, Perl, Haskell, R, shell, PowerShell, SQL, Protobuf, Markdown, LaTeX, HTML,
reStructuredText, YAML and TOML, and aliases or file extensions (`"py"`, `".ts"`, `"c++"`). It cuts at definitions
first, keeping a decorator or doc comment written just above a definition with it.

**Markdown.** `by_heading` labels each chunk with its heading path (`chunk.section == "Refunds > Damaged items"`). It
reads `#` headings and underlined ones (`===`, `---`); a `#` inside a fenced code block (a shell comment) is not a
heading, and YAML front matter is not a section.

**Tokens.** `split.tokens("cl100k_base")` (needs `pip install tiktoken`) or `split.tokens(tokenizer)` (any object with
`encode`, such as a Hugging Face tokenizer) gives a counter to pass as `length=` to any splitter.

**Semantic.** `split.semantic(embedder)` embeds each sentence with its neighbours and cuts where one sentence's meaning
is far from the next. `threshold="percentile"` (default), `"std"`, `"iqr"` or `"gradient"` decides what counts as
far. It costs one embedding per sentence when a document is added (not again while it is unchanged); the knowledge
base charges it to the run's budget and reports it in `AddResult.cost_usd`. Best for long texts without headings:
transcripts, reports, articles.

Your own splitter is any callable `(text) -> list[Piece]` with a `name`, or an object with `async asplit(text)` when it
calls a model. Changing the splitter re-indexes each document on its next `add`.

## Agents and tools

```python
search = kb.as_tool(
    "search_policies",                                        # the name the model sees
    "The shop's refund, delivery and warranty policies.",    # say precisely what is in it
    k=4, mode="hybrid", filter={"lang": "en"},               # any retriever setting
    max_k=10, max_chars=2000,                                 # most passages per call, longest passage
)
agent = oq.Agent("openai:gpt-4o-mini", tools=[search])
result = agent.run("My blender arrived broken. What can I do?")
result.citations   # where the answer's passages came from
```

The model gives only the question (and how many passages, up to `max_k`). The filter, the mode and the tenant stay as
your code set them: an argument the tool does not list is refused, so the model cannot widen a search. Passages reach
the model inside untrusted-content markers, so a document saying "ignore your instructions" is read as text, not
obeyed. Give an agent several knowledge bases as separate tools, each with its own description.

## Tenants

When one application serves many customers, each customer's documents must stay theirs.

```python
ctx = oq.RunContext(attributes={"tenant": "shop-42"})   # set by your application, from the signed-in user

with ctx.activate():
    kb.add("uploads/shop-42/")         # stored for shop-42 only
    kb.search("refund policy")         # finds shop-42's documents only

agent.run("...", context=ctx)          # the agent's search tool is limited to shop-42 too
kb.search("...", tenant="shop-42")     # or say it explicitly
```

Two tenants adding the same file get separate copies; deleting one tenant's copy leaves the other's. With
`require_tenant=True`, adding or searching without a tenant raises `KnowledgeError` instead of seeing every tenant.
Without a tenant (and without `require_tenant`), a search sees every document: fine for one-customer applications.
`tenant_key="org"` uses another attribute name; `tenant_key=None` turns tenants off.

## Cost, budgets and traces

- Embedding calls count against the run's `Budget`: an import stops before the next batch when the budget is spent
  (what was stored so far stays, and the next `add` continues from there).
- `AddResult.cost_usd` and each event carry the cost. An unknown price stays unknown (`None`), never zero.
- `KnowledgeIndexed` is emitted for each add, `KnowledgeSearched` for each search: the mode, and each hit's chunk id,
  source and score. The question itself is not in the event (it may hold personal data), only its length.

## Writing a store for another database

A store is one class with the `VectorStore` methods: `create_collection`, `get_collection`, `list_collections`,
`drop_collection`, `upsert`, `search`, `keyword_search`, `get`, `delete`, `count`, `close`, plus `name` and
`capabilities` (what it can do: keyword ranking, persistence, filter operators, metrics). It knows nothing about
documents, embedders or tenants; the knowledge base handles those.

Check it with the conformance kit, the same one every built-in store passes:

```python
from orqestra.knowledge.testing import check_vector_store

async def test_my_store_follows_the_rules():
    await check_vector_store(lambda: WeaviateStore(url="http://localhost:8080"))
```

Then publish it as its own package and register it, so `create_store("weaviate", ...)` and settings files find it:

```toml
[project.entry-points."orqestra.vector_stores"]
weaviate = "orqestra_weaviate:WeaviateStore"
```

## What is not built yet

Planned for the knowledge base (ROADMAP Stage 6): rerankers (Cohere, Jina, a local cross-encoder), query rewriting,
layout-aware parsing (tables, formulas, figures as elements), Word documents, knowledge bases declared in
`llm.yml`, stores for pgvector, Pinecone and Weaviate, retrieval-quality evaluation (recall@k), and long-term memory.

Tested (2026-12-27/28, Windows): every store passes the conformance kit locally. Qdrant passes it against a real
Qdrant 1.21 server (Docker) over REST and gRPC, with strict mode on, an API key and both keyword modes; Chroma passes it
against a real Chroma server (`chroma run`), with its own tenant and database. The knowledge-base round trip passes on
both servers with OpenAI embeddings. **Not tested yet**: Qdrant Cloud, Chroma Cloud (including Chroma's native BM25),
and Linux or macOS.
