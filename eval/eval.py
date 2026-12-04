"""Measure how well the chatbot works on a fixed set of test questions.

Two things are measured, because a RAG system can fail in two places:

1. Retrieval - did the search find a chunk from the page that holds the answer?
   "Hit rate @ k" = share of questions where the right page is in the top k chunks.
   "MRR" (mean reciprocal rank) also rewards finding it early: rank 1 -> 1.0, rank 2 -> 0.5...
2. Answer - is the final answer correct? Checked with keywords (free, no extra LLM call)
   or, with `--judge`, by asking the LLM to compare the answer with the expected one.

Questions whose answer is NOT in the documents (empty `pages`) test the opposite: the bot
must say it could not find the answer instead of inventing one.

The PDFs are added to a fresh temporary database every run, so results do not depend on
what is in your `chroma_db/` and you can compare chunk sizes fairly.

Try it on the sample PDF (the first run downloads the embedding model):
    python -m eval.eval --docs tests/data --retrieval-only     # no API key needed
    python -m eval.eval --docs tests/data                       # needs GEMINI_API_KEY
"""

from __future__ import annotations

import argparse
import csv
import json
import tempfile
import time
import unicodedata
from collections.abc import Callable
from pathlib import Path
from typing import TypedDict

from src import llm
from src.ingest import DEFAULT_CHUNK_SIZE, DEFAULT_OVERLAP, ingest_pdf
from src.rag import DEFAULT_TOP_K, MESSAGES, answer_question
from src.store import Hit, VectorStore

DEFAULT_QUESTIONS = "eval/questions.csv"
DEFAULT_DOCS = "data"
DEFAULT_OUT = "eval/results.csv"
DEFAULT_SLEEP = 4.0  # seconds between questions, to stay under the free-tier rate limit
REQUIRED_COLUMNS = ["question", "source", "pages", "answer_keywords", "expected_answer"]

JUDGE_PROMPT = """You are grading the answer of a question-answering system.

Question: {question}
Reference answer: {reference}
System answer: {answer}

The system answer is correct if it states the same key facts as the reference answer.
Wording and language may differ, extra correct details are fine, and citations such as
[file, page N] should be ignored. It is wrong if it misses or contradicts the key facts.
If the reference says the documents do not contain the answer, the system answer is
correct only if it says it could not find the answer and does not invent one.

Return only JSON: {{"correct": true or false, "reason": "<one short sentence>"}}"""

NOT_IN_DOCUMENTS = "The documents do not contain the answer."


class EvalQuestion(TypedDict):
    """One row of questions.csv."""

    question: str
    source: str  # file that holds the answer, "" if the answer is not in the documents
    pages: list[int]  # pages that hold the answer, [] if the answer is not in the documents
    keywords: list[list[str]]  # every group must match; a group matches if any word is found
    expected_answer: str


class EvalResult(TypedDict):
    """The outcome for one question. None = not measured for this question."""

    question: str
    expected: str  # e.g. "manual.pdf p.3" or "(not in documents)"
    retrieved: str  # e.g. "manual.pdf p.3; manual.pdf p.4"
    rank: int | None  # 1-based position of the first chunk from an expected page
    answer: str
    correct: bool | None
    cited_expected_page: bool | None
    note: str  # judge reason or error message


# --- Reading the questions -------------------------------------------------------------


def parse_keywords(text: str) -> list[list[str]]:
    """Parse "2 years|two years; vinegar" into [["2 years", "two years"], ["vinegar"]].

    `;` separates groups that must ALL appear, `|` separates alternatives in a group.
    """
    groups = []
    for group in text.split(";"):
        words = [word.strip() for word in group.split("|") if word.strip()]
        if words:
            groups.append(words)
    return groups


def parse_pages(text: str) -> list[int]:
    """Parse "12" or "12;13" into [12] or [12, 13]."""
    pages = [int(part) for part in text.replace(",", ";").split(";") if part.strip()]
    if any(page < 1 for page in pages):
        raise ValueError("page numbers start at 1")
    return pages


def load_questions(path: str | Path) -> list[EvalQuestion]:
    """Read and check questions.csv. Raises ValueError that names the bad line.

    "utf-8-sig" also accepts files saved by Excel ("CSV UTF-8"), which start with a BOM.
    """
    with open(path, encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        missing = [col for col in REQUIRED_COLUMNS if col not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"{path}: missing column(s): {', '.join(missing)}")

        questions: list[EvalQuestion] = []
        for line, row in enumerate(reader, start=2):  # line 1 is the header
            question = (row["question"] or "").strip()
            if not question:
                continue  # allow empty lines
            source = (row["source"] or "").strip()
            try:
                pages = parse_pages(row["pages"] or "")
            except ValueError:
                raise ValueError(f"{path}, line {line}: bad pages value {row['pages']!r}") from None
            keywords = parse_keywords(row["answer_keywords"] or "")

            if bool(source) != bool(pages):
                raise ValueError(
                    f"{path}, line {line}: fill both source and pages, or leave both empty "
                    "for a question whose answer is not in the documents"
                )
            if pages and not keywords:
                raise ValueError(f"{path}, line {line}: answer_keywords is empty")
            questions.append(
                {
                    "question": question,
                    "source": source,
                    "pages": pages,
                    "keywords": keywords,
                    "expected_answer": (row["expected_answer"] or "").strip(),
                }
            )
    if not questions:
        raise ValueError(f"{path}: no questions found")
    return questions


# --- Scoring one question --------------------------------------------------------------


def normalize(text: str) -> str:
    """Lower-case, NFC-normalised text with single spaces, so comparisons ignore formatting."""
    return " ".join(unicodedata.normalize("NFC", text).casefold().split())


def retrieval_rank(hits: list[Hit], question: EvalQuestion) -> int | None:
    """Return the 1-based rank of the first hit from an expected page, or None if missed."""
    for rank, hit in enumerate(hits, start=1):
        if hit["source"] == question["source"] and hit["page"] in question["pages"]:
            return rank
    return None


def keywords_match(answer: str, keywords: list[list[str]]) -> bool:
    """True if every keyword group has at least one of its words in the answer."""
    text = normalize(answer)
    return all(any(normalize(word) in text for word in group) for group in keywords)


def says_not_found(answer: str) -> bool:
    """True if the answer contains the bot's "I could not find the answer" sentence."""
    text = normalize(answer)
    return any(normalize(m["not_found"]).rstrip(".") in text for m in MESSAGES.values())


def judge_answer(
    question: EvalQuestion, answer: str, judge: Callable[[str], str]
) -> tuple[bool, str]:
    """Ask the LLM whether `answer` matches the expected answer. Returns (correct, reason).

    A reply that is not valid JSON counts as wrong, with the reason saying so.
    """
    if question["pages"]:
        reference = question["expected_answer"] or "Must mention: " + "; ".join(
            " or ".join(group) for group in question["keywords"]
        )
    else:
        reference = NOT_IN_DOCUMENTS
    prompt = JUDGE_PROMPT.format(question=question["question"], reference=reference, answer=answer)
    try:
        verdict = json.loads(judge(prompt))
        return verdict["correct"] is True, str(verdict.get("reason", ""))
    except (json.JSONDecodeError, KeyError, TypeError):
        return False, "judge reply was not valid JSON"


def check_answer(
    question: EvalQuestion, answer: str, judge: Callable[[str], str] | None
) -> tuple[bool, str]:
    """Decide if an answer is correct, with the LLM judge if given, otherwise with keywords."""
    if judge is not None:
        return judge_answer(question, answer, judge)
    if not question["pages"]:  # the right behaviour is to say "not found"
        return says_not_found(answer), ""
    return keywords_match(answer, question["keywords"]) and not says_not_found(answer), ""


# --- Running the whole evaluation ------------------------------------------------------


def add_documents(
    store: VectorStore, docs_dir: str | Path, chunk_size: int, overlap: int
) -> list[str]:
    """Add every PDF in `docs_dir` to the store and return their file names."""
    pdfs = sorted(p for p in Path(docs_dir).glob("*") if p.suffix.lower() == ".pdf")
    for pdf in pdfs:
        store.add_chunks(ingest_pdf(pdf, chunk_size, overlap))
    return [pdf.name for pdf in pdfs]


def describe_pages(source: str, pages: list[int]) -> str:
    return f"{source} p.{';'.join(map(str, pages))}" if pages else "(not in documents)"


def evaluate(
    questions: list[EvalQuestion],
    store: VectorStore,
    k: int = DEFAULT_TOP_K,
    ask: Callable[[str], str] | None = None,
    judge: Callable[[str], str] | None = None,
    sleep_seconds: float = 0.0,
) -> list[EvalResult]:
    """Run every question through retrieval and, if `ask` is given, through the full RAG.

    Args:
        ask: Sends the RAG prompt to the LLM. None = measure retrieval only (no API calls).
        judge: Grades answers with the LLM. None = grade with keywords.
        sleep_seconds: Pause after each question that called the LLM (rate limits).

    An LLM error on one question is written in its `note` and the run goes on, except a
    missing API key, which would make every question fail.
    """
    results: list[EvalResult] = []
    for number, question in enumerate(questions, start=1):
        hits = store.search(question["question"], k=k)
        answerable = bool(question["pages"])
        result: EvalResult = {
            "question": question["question"],
            "expected": describe_pages(question["source"], question["pages"]),
            "retrieved": "; ".join(f"{h['source']} p.{h['page']}" for h in hits),
            "rank": retrieval_rank(hits, question) if answerable else None,
            "answer": "",
            "correct": None,
            "cited_expected_page": None,
            "note": "",
        }

        if ask is not None:
            try:
                rag = answer_question(question["question"], store, k=k, ask=ask)
                result["answer"] = rag["answer"]
                result["correct"], result["note"] = check_answer(question, rag["answer"], judge)
                if answerable:
                    result["cited_expected_page"] = any(
                        c.source == question["source"] and c.page in question["pages"]
                        for c in rag["citations"]
                    )
            except llm.MissingApiKeyError:
                raise
            except Exception as error:  # e.g. rate limit or network error: skip this one
                result["note"] = f"error: {error}"
            if sleep_seconds and number < len(questions):
                time.sleep(sleep_seconds)
        results.append(result)
    return results


class Summary(TypedDict):
    questions: int
    answerable: int
    retrieval_hits: int
    mrr: float
    answers_checked: int
    answers_correct: int
    citations_checked: int
    citations_correct: int
    errors: int


def summarize(results: list[EvalResult], questions: list[EvalQuestion]) -> Summary:
    """Add up the per-question results."""
    answerable = [r for r, q in zip(results, questions, strict=True) if q["pages"]]
    ranks = [r["rank"] for r in answerable]
    checked = [r["correct"] for r in results if r["correct"] is not None]
    cited = [r["cited_expected_page"] for r in answerable if r["cited_expected_page"] is not None]
    return {
        "questions": len(results),
        "answerable": len(answerable),
        "retrieval_hits": sum(rank is not None for rank in ranks),
        "mrr": sum(1 / rank for rank in ranks if rank) / len(ranks) if ranks else 0.0,
        "answers_checked": len(checked),
        "answers_correct": sum(checked),
        "citations_checked": len(cited),
        "citations_correct": sum(cited),
        "errors": sum(r["note"].startswith("error:") for r in results),
    }


def score(part: int, total: int) -> str:
    return f"{part}/{total} ({part / total:.0%})" if total else "n/a"


def summary_table(summary: Summary, k: int) -> str:
    """A Markdown table that can be pasted into the README."""
    rows = [
        (
            f"Correct page retrieved (top-{k})",
            score(summary["retrieval_hits"], summary["answerable"]),
        ),
        ("MRR (1.0 = right page always ranked first)", f"{summary['mrr']:.2f}"),
    ]
    if summary["answers_checked"]:
        rows += [
            ("Correct answer", score(summary["answers_correct"], summary["answers_checked"])),
            (
                "Answer cites the right page",
                score(summary["citations_correct"], summary["citations_checked"]),
            ),
        ]
    lines = [f"| Metric ({summary['questions']} test questions) | Score |", "| --- | --- |"]
    lines += [f"| {name} | {value} |" for name, value in rows]
    return "\n".join(lines)


def write_results(results: list[EvalResult], path: str | Path) -> None:
    """Save one row per question. "utf-8-sig" makes Excel show Vietnamese letters correctly."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(EvalResult.__annotations__))
        writer.writeheader()
        writer.writerows(results)


def mark(value: bool | None) -> str:
    return {True: "yes", False: "NO", None: "-"}[value]


def rank_label(result: EvalResult) -> str:
    """Return "#2" (right page found at rank 2), "MISS" (not found) or "n/a" (no answer)."""
    if result["expected"] == describe_pages("", []):
        return "n/a"
    return "MISS" if result["rank"] is None else f"#{result['rank']}"


def main(argv: list[str] | None = None) -> int:
    """Command line entry point."""
    parser = argparse.ArgumentParser(
        description="Evaluate retrieval and answers on test questions."
    )
    parser.add_argument("--questions", default=DEFAULT_QUESTIONS, help="default: %(default)s")
    parser.add_argument(
        "--docs", default=DEFAULT_DOCS, help="folder with the PDFs (default: %(default)s)"
    )
    parser.add_argument("-k", type=int, default=DEFAULT_TOP_K, help="chunks to retrieve")
    parser.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE)
    parser.add_argument("--overlap", type=int, default=DEFAULT_OVERLAP)
    parser.add_argument(
        "--retrieval-only", action="store_true", help="skip the LLM (no API key needed)"
    )
    parser.add_argument(
        "--judge", action="store_true", help="grade answers with the LLM instead of keywords"
    )
    parser.add_argument(
        "--sleep", type=float, default=DEFAULT_SLEEP, help="seconds between LLM questions"
    )
    parser.add_argument(
        "--out", default=DEFAULT_OUT, help="per-question results CSV (default: %(default)s)"
    )
    args = parser.parse_args(argv)
    if args.k < 1:
        parser.error("-k must be at least 1")
    if not 0 <= args.overlap < args.chunk_size:
        parser.error("--overlap must be >= 0 and smaller than --chunk-size")
    if args.retrieval_only and args.judge:
        parser.error("--judge needs answers, so it cannot be used with --retrieval-only")

    try:
        questions = load_questions(args.questions)
    except (OSError, ValueError) as error:
        print(f"Error: {error}")
        return 1

    # ignore_cleanup_errors: on Windows ChromaDB may still hold its files open at the end.
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as db_dir:
        store = VectorStore(db_dir)
        names = add_documents(store, args.docs, args.chunk_size, args.overlap)
        if not names:
            print(f"Error: no PDF files found in {args.docs}/")
            return 1
        missing = sorted({q["source"] for q in questions if q["source"]} - set(names))
        if missing:
            print(f"Error: {', '.join(missing)} not found in {args.docs}/ (found: {names})")
            return 1

        print(f"Documents: {', '.join(names)} ({store.count()} chunks)")
        print(f"Chunk size {args.chunk_size}, overlap {args.overlap}, top-{args.k}")
        print(f"Embedding model: {getattr(store.embedder, 'model_name', 'custom')}")
        if not args.retrieval_only:
            grader = "LLM judge" if args.judge else "keywords"
            print(f"LLM: {llm.get_model()}, answers graded with {grader}")
        print()

        ask = None if args.retrieval_only else llm.ask_llm
        judge = (lambda prompt: llm.ask_llm(prompt, json_mode=True)) if args.judge else None
        try:
            results = evaluate(questions, store, args.k, ask, judge, args.sleep)
        except llm.MissingApiKeyError as error:
            print(f"Error: {error}\nOr run with --retrieval-only to skip the LLM.")
            return 1

    for number, result in enumerate(results, start=1):
        correct = mark(result["correct"])
        print(f"{number:>2}. page {rank_label(result):<4} answer {correct:<3} {result['question']}")
        if result["note"]:
            print(f"    {result['note']}")

    summary = summarize(results, questions)
    print("\n" + summary_table(summary, args.k))
    if summary["errors"]:
        print(f"\n{summary['errors']} question(s) failed with an error and were not graded.")
    write_results(results, args.out)
    print(f"\nPer-question results saved to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
