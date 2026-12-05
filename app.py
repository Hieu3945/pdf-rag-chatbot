"""Gradio web app: upload PDFs, chat with them, and see where every answer comes from.

The page has two columns:
- Left: upload one or more PDFs, see the stored documents, pick which document to search,
  remove one document or clear everything.
- Right: the chat, and under it the chunks that were retrieved for the last answer
  (with their page number, similarity score and whether the answer cited them).

All the real work happens in `src/` (ingest -> store -> rag). This file only connects
those functions to buttons and text boxes, so it stays short and easy to change.

Run it (needs GEMINI_API_KEY in .env; the first upload downloads the embedding model):
    python app.py
then open http://127.0.0.1:7860 in your browser.

The same file runs on Hugging Face Spaces (see scripts/deploy_space.py). There, every visitor
shares one document store, so the page shows a short privacy note.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path

import gradio as gr

from src import llm
from src.ingest import ingest_pdf
from src.rag import DEFAULT_TOP_K, RagAnswer, answer_question
from src.store import DEFAULT_DB_PATH, VectorStore

ALL_DOCUMENTS = "All documents"  # first choice of the "Search in" dropdown
SNIPPET_LENGTH = 300  # characters of each retrieved chunk shown under the chat

INTRO = (
    "# 📄 PDF Q&A Chatbot\n"
    "Upload PDFs, then ask questions in English or Vietnamese. Answers use only "
    "your documents and cite the page, like `[manual.pdf, page 12]`."
)
# Shown only on Hugging Face Spaces, where every visitor shares the same app and disk.
PUBLIC_DEMO_NOTE = (
    "> **Public demo:** documents uploaded here are visible to every visitor and are deleted "
    "when the Space restarts. Please upload only public documents."
)

NO_API_KEY_MESSAGE = (
    "The Gemini API key is missing. Copy `.env.example` to `.env`, add your "
    "`GEMINI_API_KEY`, then restart the app."
)


# --- Plain functions: no Gradio inside, so they are easy to test -----------------------


def running_on_spaces() -> bool:
    """True when the app runs on Hugging Face Spaces (Spaces sets the SPACE_ID variable)."""
    return bool(os.getenv("SPACE_ID"))


def intro_markdown(public_demo: bool) -> str:
    """Text at the top of the page, with a privacy note when the app is a public demo."""
    return f"{INTRO}\n\n{PUBLIC_DEMO_NOTE}" if public_demo else INTRO


def add_pdfs(paths: list[str], store: VectorStore) -> str:
    """Add each PDF to the store and return one status line per file (Markdown).

    A broken or scanned file does not stop the others from being added.
    """
    lines: list[str] = []
    for path in paths:
        name = Path(path).name
        if Path(path).suffix.lower() != ".pdf":
            lines.append(f"❌ **{name}**: not a PDF file")
            continue
        try:
            chunks = ingest_pdf(path)
        except Exception as error:  # e.g. a damaged or password-protected PDF
            lines.append(f"❌ **{name}**: could not read the file ({error})")
            continue
        if not chunks:
            lines.append(f"⚠️ **{name}**: no text found (scanned PDFs need OCR, not supported)")
            continue
        store.add_chunks(chunks)  # re-uploading a file replaces its old chunks
        lines.append(f"✅ **{name}**: {len(chunks)} chunks added")
    return "\n\n".join(lines) or "No files received."


def documents_markdown(store: VectorStore) -> str:
    """List the stored documents with their number of chunks (Markdown)."""
    sources = store.list_sources()
    if not sources:
        return "_No documents yet. Upload a PDF to start._"
    return "\n".join(f"- **{name}** ({count} chunks)" for name, count in sources.items())


def document_choices(store: VectorStore) -> list[str]:
    """Choices for the "Search in" dropdown: all documents, then each file name."""
    return [ALL_DOCUMENTS, *store.list_sources()]


def shorten(text: str, limit: int = SNIPPET_LENGTH) -> str:
    """Cut `text` to about `limit` characters at a word boundary."""
    if len(text) <= limit:
        return text
    return text[:limit].rsplit(" ", 1)[0] + " ..."


def format_sources(result: RagAnswer) -> str:
    """Show the retrieved chunks, best first, and mark the ones the answer cited."""
    if not result["hits"]:
        return "_No sources for this answer._"
    cited = {(c.source, c.page) for c in result["citations"]}
    blocks = []
    for rank, hit in enumerate(result["hits"], start=1):
        mark = " · ✅ cited" if (hit["source"], hit["page"]) in cited else ""
        blocks.append(
            f"**{rank}. [{hit['source']}, page {hit['page']}]** "
            f"score {hit['score']:.2f}{mark}\n\n> {shorten(hit['text'])}"
        )
    return "\n\n".join(blocks)


def ask_question(
    question: str,
    search_in: str | None,
    store: VectorStore,
    ask: Callable[[str], str] | None = None,
) -> tuple[str, str]:
    """Answer one question. Returns (answer, sources as Markdown).

    Errors (missing API key, network problem, quota exceeded) become a readable message
    in the chat instead of crashing the app.
    """
    source = None if search_in in (None, "", ALL_DOCUMENTS) else search_in
    try:
        result = answer_question(question, store, k=DEFAULT_TOP_K, source=source, ask=ask)
    except llm.MissingApiKeyError:
        return NO_API_KEY_MESSAGE, ""
    except Exception as error:  # the LLM call can fail for many reasons outside our code
        return f"Sorry, something went wrong while answering: {error}", ""
    return result["answer"], format_sources(result)


# --- Gradio UI --------------------------------------------------------------------------


def build_demo(store: VectorStore | None = None) -> gr.Blocks:
    """Create the Gradio app. Tests pass a store with a fake embedder."""
    store = store or VectorStore(DEFAULT_DB_PATH)

    def refreshed_dropdown() -> gr.Dropdown:
        return gr.Dropdown(choices=document_choices(store), value=ALL_DOCUMENTS)

    def on_upload(files: list[str] | None):
        status = add_pdfs(files or [], store)
        # Return None for the file box to empty it, ready for the next upload.
        return status, documents_markdown(store), refreshed_dropdown(), None

    def on_remove(search_in: str | None):
        if search_in in (None, "", ALL_DOCUMENTS):
            status = "Pick a document in **Search in** first, then click Remove."
        else:
            removed = store.delete_source(search_in)
            status = f"🗑️ Removed **{search_in}** ({removed} chunks)."
        return status, documents_markdown(store), refreshed_dropdown()

    def on_clear_all():
        removed = store.clear()
        status = f"🗑️ Removed all documents ({removed} chunks)."
        return status, documents_markdown(store), refreshed_dropdown(), [], ""

    def on_message(message: str, history: list[dict], search_in: str | None):
        message = message.strip()
        if not message:  # ignore empty messages, keep everything as it is
            return history, "", gr.skip()
        answer, sources = ask_question(message, search_in, store)
        history = [
            *history,
            {"role": "user", "content": message},
            {"role": "assistant", "content": answer},
        ]
        return history, "", sources

    with gr.Blocks(title="PDF Q&A Chatbot") as demo:
        gr.Markdown(intro_markdown(public_demo=running_on_spaces()))
        with gr.Row():
            with gr.Column(scale=1):
                files = gr.File(
                    label="Upload PDFs",
                    file_count="multiple",
                    file_types=[".pdf"],
                    type="filepath",
                )
                status = gr.Markdown()
                gr.Markdown("### Documents")
                documents = gr.Markdown(documents_markdown(store))
                search_in = gr.Dropdown(
                    label="Search in",
                    choices=document_choices(store),
                    value=ALL_DOCUMENTS,
                )
                with gr.Row():
                    remove_button = gr.Button("Remove selected", variant="secondary")
                    clear_all_button = gr.Button("Clear all documents", variant="stop")

            with gr.Column(scale=2):
                chatbot = gr.Chatbot(label="Chat", height=420)
                question = gr.Textbox(
                    placeholder="Ask a question about your PDFs and press Enter",
                    show_label=False,
                )
                with gr.Row():
                    send_button = gr.Button("Send", variant="primary")
                    clear_chat_button = gr.Button("Clear chat")
                with gr.Accordion("Sources used for the last answer", open=True):
                    sources = gr.Markdown("_Ask a question to see the retrieved chunks._")

        files.upload(on_upload, inputs=files, outputs=[status, documents, search_in, files])
        remove_button.click(on_remove, inputs=search_in, outputs=[status, documents, search_in])
        clear_all_button.click(
            on_clear_all, outputs=[status, documents, search_in, chatbot, sources]
        )
        for event in (question.submit, send_button.click):
            event(
                on_message,
                inputs=[question, chatbot, search_in],
                outputs=[chatbot, question, sources],
            )
        clear_chat_button.click(lambda: ([], ""), outputs=[chatbot, sources])

    return demo


if __name__ == "__main__":
    build_demo().launch()
