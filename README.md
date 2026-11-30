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

## How it works

1. **Ingest** - read each PDF page by page (`pypdf`) and split the text into overlapping
   chunks of about 800 characters, keeping the file name and page number of every chunk
2. **Store** - embed the chunks with a multilingual `sentence-transformers` model and save
   them in a local ChromaDB database (coming soon)
3. **Answer** - find the 4 chunks closest to the question and ask Gemini to answer only from
   them, citing `[file, page X]` (coming soon)
4. **UI** - a Gradio app to upload PDFs and chat (coming soon)

## Project structure

```text
pdf-rag-chatbot/
├── app.py              # Gradio UI (coming soon)
├── src/
│   ├── llm.py          # ask_llm(): the only place that talks to Gemini
│   ├── ingest.py       # read PDF pages + split them into chunks
│   ├── store.py        # embeddings + ChromaDB (coming soon)
│   └── rag.py          # retrieve + build prompt + call the LLM (coming soon)
├── eval/               # test questions + evaluation script (coming soon)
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

Split a PDF into chunks and preview the result:

```bash
python -m src.ingest tests/data/sample.pdf
python -m src.ingest path/to/your.pdf --chunk-size 500 --overlap 100
```

## Limitations and next steps

_To be completed._
