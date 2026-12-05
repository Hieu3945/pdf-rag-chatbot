---
title: PDF Q&A Chatbot
emoji: 📄
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 6.33.0
python_version: "3.10"
app_file: app.py
pinned: false
short_description: Chat with your PDFs, answers cite the page
---

# PDF Q&A Chatbot (RAG)

Ask questions about your PDFs and get answers grounded in the documents, with page citations
like `[manual.pdf, page 12]`. Works with English and Vietnamese documents.

> **Status:** work in progress. The live demo, evaluation results and full setup guide are
> coming soon.

**Live demo:** _Hugging Face Space coming soon_

## The problem

Teams waste time searching long manuals, policies and reports. This chatbot answers questions
from your own documents and shows exactly where each answer came from, so every answer can be
checked against the source page.

## Results

| Metric (test questions in `eval/`) | Score |
| --- | --- |
| Correct page retrieved (top-4) | _coming soon_ |
| Correct answer | _coming soon_ |

Measured with `python -m eval.eval` on a fixed set of test questions with known answers and
pages (see [Evaluate](#evaluate)).

## How it works

1. **Ingest** - read each PDF page by page (`pypdf`) and split the text into overlapping
   chunks of about 800 characters, keeping the file name and page number of every chunk
2. **Store** - embed the chunks with a multilingual `sentence-transformers` model
   (`paraphrase-multilingual-MiniLM-L12-v2`, runs on a CPU) and save them in a local ChromaDB
   database. Search returns the chunks closest in meaning to the question (cosine similarity),
   so an English question can find a Vietnamese passage and the other way round
3. **Answer** - find the 4 chunks closest to the question and ask Gemini to answer only from
   them, in the language of the question, citing `[file, page X]` after every fact. If the
   chunks do not contain the answer, the model says so instead of guessing. Citations that
   point to a page the model was not given are dropped
4. **UI** - a Gradio web app: upload several PDFs, chat, and see the retrieved chunks under
   every answer (page, similarity score, and whether the answer cited it). You can search all
   documents or just one, remove a document, or clear everything

## Project structure

```text
pdf-rag-chatbot/
├── app.py              # Gradio web UI: upload PDFs, chat, show sources
├── src/
│   ├── llm.py          # ask_llm(): the only place that talks to Gemini
│   ├── ingest.py       # read PDF pages + split them into chunks
│   ├── store.py        # embeddings + ChromaDB: add, search, delete documents
│   └── rag.py          # retrieve + build prompt + call the LLM + check citations
├── eval/
│   ├── questions.csv   # test questions with the expected page and answer
│   └── eval.py         # measures retrieval hit rate and answer correctness
├── tests/              # pytest tests, no network or API key needed
├── requirements.txt
└── .env.example
```

## Tech stack

Python 3.10+, pypdf, sentence-transformers, ChromaDB, Gemini API (`google-genai`), Gradio,
pytest, ruff

## Run locally

```bash
git clone https://github.com/Hieu3945/pdf-rag-chatbot.git
cd pdf-rag-chatbot
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
cp .env.example .env             # Windows: copy .env.example .env, then add your key
python -m pytest -q
```

Start the web app, then open http://127.0.0.1:7860 in your browser. Add your
`GEMINI_API_KEY` to `.env` first; the first upload downloads the embedding model
(about 470 MB):

```bash
python app.py
```

Upload one or more PDFs, wait for the "chunks added" message, then ask a question. Use
**Search in** to limit the search to one document, **Remove selected** to delete it, and
**Clear all documents** to start again. Uploaded documents are kept in `chroma_db/`, so they
are still there after a restart.

The same steps also work from the command line. Split a PDF into chunks and preview the
result:

```bash
python -m src.ingest tests/data/sample.pdf
python -m src.ingest path/to/your.pdf --chunk-size 500 --overlap 100
```

Add PDFs to the local vector database (saved in `chroma_db/`) and search it. The first run
downloads the embedding model (about 470 MB) from Hugging Face:

```bash
python -m src.store add tests/data/sample.pdf     # re-adding a file replaces its old chunks
python -m src.store search "How long is the warranty?" -k 3
python -m src.store list                          # files and their number of chunks
python -m src.store delete sample.pdf
```

Ask a question about the stored PDFs. This calls Gemini, so add your `GEMINI_API_KEY` to
`.env` first:

```bash
python -m src.rag "How long is the warranty?"
python -m src.rag "Có nên để máy gần nước không?"        # answers in Vietnamese
python -m src.rag "How do I clean it?" --show-prompt    # also print the prompt sent to Gemini
```

The answer is followed by the retrieved chunks; a `*` marks the ones cited in the answer.

Set `EMBED_MODEL` in `.env` to try another sentence-transformers model. If you change it,
delete the `chroma_db/` folder and add your PDFs again, because vectors from different
models cannot be compared.

## Evaluate

A RAG system can fail in two places: the search can miss the right page, or the LLM can
answer badly from the right page. `eval/eval.py` measures both on the questions in
`eval/questions.csv`:

- **Correct page retrieved (top-k)** - share of questions where one of the k retrieved chunks
  comes from the page that holds the answer. **MRR** also rewards finding it first
  (rank 1 = 1.0, rank 2 = 0.5, ...).
- **Correct answer** - checked with keywords (free), or with `--judge`, where the LLM compares
  the answer with the expected one (handles answers in another language or other words).
- **Answer cites the right page** - the answer contains a `[file, page X]` citation to an
  expected page.

Questions whose answer is not in the documents (empty `source` and `pages`) check that the
bot says it could not find the answer instead of inventing one.

Each row of `questions.csv` has:

| Column | Example | Meaning |
| --- | --- | --- |
| `question` | `How often should I descale it?` | asked exactly like a user would |
| `source` | `manual.pdf` | file that holds the answer (empty = not in the documents) |
| `pages` | `12` or `12;13` | page(s) that hold the answer |
| `answer_keywords` | `3 months\|three months;vinegar` | `;` = all groups needed, `\|` = any of these |
| `expected_answer` | `Every 3 months, with vinegar.` | reference answer for `--judge` |

The file in the repo has a few example questions about `tests/data/sample.pdf`. Try it:

```bash
python -m eval.eval --docs tests/data --retrieval-only   # search only, no API key needed
python -m eval.eval --docs tests/data                    # full RAG, needs GEMINI_API_KEY
python -m eval.eval --docs tests/data --judge            # grade answers with the LLM
```

For real numbers, put your PDFs in `data/` and replace the examples with 15-20 questions
about them (in Excel, save as "CSV UTF-8" so Vietnamese letters survive), then run
`python -m eval.eval`. The PDFs are added to a fresh temporary database on every run, so
your `chroma_db/` is not touched. The script prints a Markdown table to paste into
[Results](#results) and saves the details of every question to `eval/results.csv`.

To compare chunking settings, run the retrieval check once per setting:

```bash
python -m eval.eval --retrieval-only --chunk-size 500 --overlap 100
python -m eval.eval --retrieval-only --chunk-size 800 --overlap 150
```

The script waits 4 seconds between questions to stay under the Gemini free-tier rate
limit (`--sleep 0` to turn it off). A question that fails, for example because of the rate
limit, is reported and skipped; the others still run.

## Limitations and next steps

- Each question is answered on its own: follow-up questions such as "and what about the
  second one?" do not see the previous messages.
- Documents are identified by file name: two different files called `report.pdf` replace
  each other in the database.

_More to come._
