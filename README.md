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
like `[manual.pdf, page 12]`. Works with English and Vietnamese documents, even when the
question and the document are in different languages.

**Live demo:** _coming soon (Hugging Face Spaces)_

<!-- Add a 10-20 second screen recording here: ![demo](assets/demo.gif) -->

## The problem

Teams waste time searching long manuals, policies and reports, and generic chatbots make up
answers that sound right. This chatbot answers only from your own documents and shows exactly
where each answer came from, so every answer can be checked against the source page.

## Features

- **Answers with page citations** - every fact ends with `[file, page X]`; citations to pages
  the model was not given are removed, so a citation always points to a real retrieved page
- **Says "I don't know"** - if the documents do not contain the answer, the bot says so
  instead of guessing
- **Multilingual** - asks and answers in English or Vietnamese (the answer uses the language
  of the question); an English question can find a Vietnamese passage and the other way round
- **Several PDFs at once** - upload many files, search all of them or just one, remove a file
  or clear everything
- **Transparent sources** - under every answer, the retrieved passages with page, similarity
  score and whether the answer cited them
- **Measured, not guessed** - an evaluation script scores retrieval and answers on a set of
  test questions with known answers
- **Tested and deployable** - pytest suite that runs without network or API key, CI on
  Python 3.10 and 3.12, one-command deploy to Hugging Face Spaces

## Results

| Metric (test questions in `eval/`) | Score |
| --- | --- |
| Correct page retrieved (top-4) | _coming soon_ |
| Correct answer | _coming soon_ |

Measured with `python -m eval.eval` on a fixed set of test questions with known answers and
pages (see [Evaluate](#evaluate)).

## How it works

```mermaid
flowchart LR
    subgraph index["Once per PDF"]
        A[PDF] --> B["Read page by page<br/>(pypdf)"]
        B --> C["Chunks of ~800 characters<br/>+ file name and page"]
        C --> D["Embeddings<br/>(multilingual model)"]
        D --> E[(ChromaDB)]
    end
    subgraph ask["Every question"]
        Q[Question] --> F[Embed the question]
        F --> G[4 closest chunks]
        G --> H["Gemini answers only<br/>from these chunks"]
        H --> I["Answer + [file, page X]"]
    end
    E --> G
```

1. **Ingest** - read each PDF page by page (`pypdf`) and split the text into overlapping
   chunks of about 800 characters (150 characters of overlap, so a sentence cut at the end of
   one chunk is complete in the next), keeping the file name and page number of every chunk
2. **Store** - embed the chunks with a multilingual `sentence-transformers` model
   (`paraphrase-multilingual-MiniLM-L12-v2`, runs on a CPU) and save them in a local ChromaDB
   database. Search returns the chunks closest in meaning to the question (cosine similarity)
3. **Answer** - send the 4 closest chunks to Gemini with strict rules: answer only from these
   chunks, in the language of the question, citing `[file, page X]` after every fact, and say
   so when the answer is not there. Citations are then checked against the retrieved pages
4. **UI** - a Gradio web app to upload PDFs, chat and inspect the sources

## Project structure

```text
pdf-rag-chatbot/
├── app.py                  # Gradio web UI: upload PDFs, chat, show sources
├── src/
│   ├── llm.py              # ask_llm(): the only place that talks to Gemini
│   ├── ingest.py           # read PDF pages + split them into chunks
│   ├── store.py            # embeddings + ChromaDB: add, search, delete documents
│   └── rag.py              # retrieve + build prompt + call the LLM + check citations
├── eval/
│   ├── questions.csv       # test questions with the expected page and answer
│   └── eval.py             # measures retrieval hit rate and answer correctness
├── scripts/
│   └── deploy_space.py     # uploads the app to a Hugging Face Space
├── tests/                  # pytest tests, no network or API key needed
├── .github/workflows/      # CI (ruff + pytest) and optional auto-deploy
├── requirements.txt        # app dependencies
├── requirements-dev.txt    # + pytest and ruff
└── .env.example            # settings to copy into .env
```

## Tech stack

Python 3.10+, pypdf, sentence-transformers, ChromaDB, Gemini API (`google-genai`), Gradio,
Hugging Face Spaces, pytest, ruff, GitHub Actions

## Run locally

You need Python 3.10 or newer and a free Gemini API key from
[Google AI Studio](https://aistudio.google.com).

**Windows (Command Prompt):**

```bat
git clone https://github.com/Hieu3945/pdf-rag-chatbot.git
cd pdf-rag-chatbot
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements-dev.txt
copy .env.example .env
notepad .env
python app.py
```

**macOS / Linux:**

```bash
git clone https://github.com/Hieu3945/pdf-rag-chatbot.git
cd pdf-rag-chatbot
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
cp .env.example .env              # then add your GEMINI_API_KEY
python app.py
```

Open http://127.0.0.1:7860, upload one or more PDFs, wait for the "chunks added" message,
then ask a question. The first upload downloads the embedding model (about 470 MB). Use
**Search in** to limit the search to one document, **Remove selected** to delete it, and
**Clear all documents** to start again. Documents are kept in `chroma_db/`, so they are still
there after a restart.

### Configuration

All settings are environment variables, read from `.env`:

| Variable | Default | Meaning |
| --- | --- | --- |
| `GEMINI_API_KEY` | - | required to answer questions |
| `GEMINI_MODEL` | `gemini-3.1-flash-lite` | Gemini model name (names change, check AI Studio) |
| `EMBED_MODEL` | `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` | embedding model |
| `HF_TOKEN`, `HF_SPACE` | - | only for [deploying](#deploy-to-hugging-face-spaces) |

If you change `EMBED_MODEL`, delete the `chroma_db/` folder and add your PDFs again, because
vectors from different models cannot be compared.

### Command line

Every step also works without the web UI, which is handy for debugging:

```bash
python -m src.ingest tests/data/sample.pdf                 # preview the chunks of a PDF
python -m src.ingest your.pdf --chunk-size 500 --overlap 100

python -m src.store add tests/data/sample.pdf              # re-adding a file replaces it
python -m src.store search "How long is the warranty?" -k 3
python -m src.store list                                   # files and number of chunks
python -m src.store delete sample.pdf

python -m src.rag "How long is the warranty?"              # needs GEMINI_API_KEY
python -m src.rag "Có nên để máy gần nước không?"          # answers in Vietnamese
python -m src.rag "How do I clean it?" --show-prompt       # also print the prompt
```

`src.rag` prints the answer followed by the retrieved chunks; a `*` marks the cited ones.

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

## Deploy to Hugging Face Spaces

[Hugging Face Spaces](https://huggingface.co/spaces) hosts Gradio apps for free on a CPU. The
Space settings are in the YAML block at the top of this README (Gradio SDK, Python 3.10,
`app.py`), so no extra config file is needed.

`scripts/deploy_space.py` uploads only the files the app needs (`app.py`, `src/`,
`requirements.txt`, `README.md`). Your `.env`, PDFs, `chroma_db/` and the tests are never
uploaded. Check the list first:

```bash
python -m scripts.deploy_space --dry-run
```

**First deploy:**

1. Create a free account on [huggingface.co](https://huggingface.co) and a token with
   **Write** access in *Settings → Access Tokens*.
2. Add it to `.env` as `HF_TOKEN=...` (or run `hf auth login`), and set
   `HF_SPACE=<your-hf-username>/pdf-rag-chatbot`.
3. Create the Space, copy your Gemini key into its secrets and upload the app:

   ```bash
   python -m scripts.deploy_space --set-secrets
   ```

4. Open `https://huggingface.co/spaces/<your-hf-username>/pdf-rag-chatbot`. The first build
   takes several minutes (PyTorch and the embedding model are large); the *Logs* tab shows
   progress. Then put the link in **Live demo** at the top of this README.

**Later updates:** run `python -m scripts.deploy_space` again (without `--set-secrets`,
unless the key changed). Files deleted from `src/` are also deleted on the Space.

**Automatic deploys (optional):** `.github/workflows/deploy-space.yml` runs the same script
every time the tests pass on `main`. In the GitHub repo, open *Settings → Secrets and
variables → Actions*, add the secret `HF_TOKEN` and the variable `HF_SPACE`. Until `HF_SPACE`
is set, the workflow is skipped.

Things to know about the free Space:

- The disk is temporary: uploaded documents disappear when the Space restarts or goes to
  sleep (after about 48 hours without visitors).
- Everyone who opens the public demo shares the same documents, so the app shows a privacy
  note there. Use public documents for the demo.
- The Gemini free tier may use the requests to improve Google's products. Do not send
  confidential documents through a free-tier key.

## Tests

```bash
python -m pytest -q        # no network, API key or model download needed
ruff check .               # lint
```

The tests use a real ChromaDB database in a temporary folder, a small fake embedder and a
fake LLM, so they run in a few seconds. GitHub Actions runs ruff and pytest on Python 3.10
and 3.12 on every push.

## Limitations

- **Scanned PDFs** have no text layer and are skipped (no OCR).
- **Tables and multi-column layouts** may come out of `pypdf` in a jumbled order, which hurts
  answers about them.
- **No chat memory:** each question is answered on its own, so a follow-up such as "and the
  second one?" does not see the previous messages.
- **Documents are identified by file name:** two different files called `report.pdf` replace
  each other.
- **One shared store:** there are no user accounts, so everyone using the same app sees the
  same documents.

## What I would add for production

- User accounts with a separate document store per user or team
- OCR for scanned PDFs and better table extraction
- Hybrid search (keywords + vectors) and a re-ranking model for better retrieval
- Follow-up questions that use the chat history
- A hosted vector database and background indexing for large document sets
- Monitoring of answer quality with the evaluation set on every change

## Author

Built by [Phạm Trung Hiếu](https://github.com/Hieu3945) - Python and AI developer
(LLM apps, RAG, computer vision, automation). Open to freelance projects.
