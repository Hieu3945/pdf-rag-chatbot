"""Tests for eval/eval.py.

The store uses the fake bag-of-words embedder from test_store.py and the LLM is replaced by
fakes, so no model download, network or API key is needed.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from eval import eval as ev
from src import llm, rag
from src.store import VectorStore
from tests.test_rag import FakeLLM
from tests.test_store import MANUAL, SAMPLE_PDF, FakeEmbedder

QUESTIONS_CSV = Path(__file__).parent.parent / "eval" / "questions.csv"
HEADER = "question,source,pages,answer_keywords,expected_answer\n"


def write_csv(tmp_path: Path, rows: str, header: str = HEADER, bom: bool = False) -> Path:
    path = tmp_path / "questions.csv"
    path.write_text(header + rows, encoding="utf-8-sig" if bom else "utf-8")
    return path


def make_question(
    question: str = "How long is the warranty period?",
    source: str = "manual.pdf",
    pages: list[int] | None = None,
    keywords: str = "two years|2 years",
    expected_answer: str = "Two years.",
) -> ev.EvalQuestion:
    return {
        "question": question,
        "source": source,
        "pages": [1] if pages is None else pages,
        "keywords": ev.parse_keywords(keywords),
        "expected_answer": expected_answer,
    }


NOT_ANSWERABLE = make_question("What is the price?", source="", pages=[], keywords="")


@pytest.fixture
def db(tmp_path: Path) -> VectorStore:
    store = VectorStore(tmp_path / "db", embedder=FakeEmbedder())
    store.add_chunks(MANUAL)
    return store


# --- Reading questions.csv -------------------------------------------------------------


def test_parse_keywords_groups_and_alternatives() -> None:
    assert ev.parse_keywords("2 years | two years ; vinegar;") == [
        ["2 years", "two years"],
        ["vinegar"],
    ]
    assert ev.parse_keywords("") == []


def test_parse_pages() -> None:
    assert ev.parse_pages("12") == [12]
    assert ev.parse_pages("3;4") == [3, 4]
    assert ev.parse_pages("") == []
    with pytest.raises(ValueError):
        ev.parse_pages("0")


def test_load_questions_reads_answerable_and_unanswerable_rows(tmp_path: Path) -> None:
    path = write_csv(
        tmp_path,
        'How long?,manual.pdf,3;4,2 years|two years;limited,"Two years, limited."\n'
        ",,,,\n"  # empty line is skipped
        "Giá bao nhiêu?,,,,\n",
        bom=True,  # files saved by Excel start with a BOM
    )

    questions = ev.load_questions(path)

    assert questions == [
        {
            "question": "How long?",
            "source": "manual.pdf",
            "pages": [3, 4],
            "keywords": [["2 years", "two years"], ["limited"]],
            "expected_answer": "Two years, limited.",
        },
        {
            "question": "Giá bao nhiêu?",
            "source": "",
            "pages": [],
            "keywords": [],
            "expected_answer": "",
        },
    ]


@pytest.mark.parametrize(
    ("rows", "message"),
    [
        ("Q?,manual.pdf,x,word,\n", "line 2: bad pages"),
        ("Q?,manual.pdf,,word,\n", "line 2: fill both source and pages"),
        ("Q?,,3,word,\n", "line 2: fill both source and pages"),
        ("Q?,manual.pdf,3,,answer\n", "line 2: answer_keywords is empty"),
        ("", "no questions found"),
    ],
)
def test_load_questions_rejects_bad_rows(tmp_path: Path, rows: str, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        ev.load_questions(write_csv(tmp_path, rows))


def test_load_questions_rejects_missing_column(tmp_path: Path) -> None:
    path = write_csv(tmp_path, "Q?,manual.pdf,1\n", header="question,source,pages\n")
    with pytest.raises(ValueError, match="answer_keywords, expected_answer"):
        ev.load_questions(path)


def test_template_questions_file_is_valid_and_matches_the_sample_pdf() -> None:
    questions = ev.load_questions(QUESTIONS_CSV)

    assert len(questions) >= 5
    assert {q["source"] for q in questions} == {"sample.pdf", ""}
    assert any(not q["pages"] for q in questions)  # at least one "not in the documents" case


# --- Scoring ---------------------------------------------------------------------------


def test_keywords_match_ignores_case_and_accent_encoding() -> None:
    keywords = ev.parse_keywords("2-year|two years;WARRANTY")
    assert ev.keywords_match("It has a 2-Year warranty [a.pdf, page 1].", keywords)
    assert not ev.keywords_match("It has a 2-year guarantee.", keywords)
    # "ẩm ướt" typed with combining accents still matches the NFC keyword.
    decomposed = "Tránh nơi a\u0302\u0309m u\u031bo\u031b\u0301t."
    assert ev.keywords_match(decomposed, ev.parse_keywords("ẩm ướt"))


def test_says_not_found_in_both_languages() -> None:
    assert ev.says_not_found(rag.MESSAGES["en"]["not_found"])
    assert ev.says_not_found("Xin lỗi. " + rag.MESSAGES["vi"]["not_found"])
    assert not ev.says_not_found("The warranty is two years.")


def test_retrieval_rank(db: VectorStore) -> None:
    hits = db.search("Unplug the device before cleaning", k=3)

    assert ev.retrieval_rank(hits, make_question(pages=[3])) == 1
    assert ev.retrieval_rank(hits, make_question(pages=[2, 3])) == 1
    assert ev.retrieval_rank(hits, make_question(source="other.pdf", pages=[3])) is None
    assert ev.retrieval_rank(hits[:1], make_question(pages=[1])) is None


def test_check_answer_with_keywords() -> None:
    question = make_question()
    assert ev.check_answer(question, "Two years [manual.pdf, page 1].", None) == (True, "")
    assert ev.check_answer(question, "Five years.", None) == (False, "")
    # Saying "not found" is wrong when the answer IS in the documents ...
    not_found = rag.MESSAGES["en"]["not_found"]
    assert ev.check_answer(question, not_found, None) == (False, "")
    # ... and right when it is not.
    assert ev.check_answer(NOT_ANSWERABLE, not_found, None) == (True, "")
    assert ev.check_answer(NOT_ANSWERABLE, "It costs $99.", None) == (False, "")


def test_judge_answer_sends_reference_and_reads_json_verdict() -> None:
    judge = FakeLLM(json.dumps({"correct": True, "reason": "Same fact."}))

    assert ev.check_answer(make_question(), "2 years.", judge) == (True, "Same fact.")
    assert "Reference answer: Two years." in judge.prompts[0]
    assert "System answer: 2 years." in judge.prompts[0]


def test_judge_answer_uses_keywords_or_not_found_as_reference() -> None:
    judge = FakeLLM('{"correct": false, "reason": "Invented a price."}')

    ev.judge_answer(make_question(expected_answer=""), "x", judge)
    ev.judge_answer(NOT_ANSWERABLE, "It costs $99.", judge)

    assert "Reference answer: Must mention: two years or 2 years" in judge.prompts[0]
    assert f"Reference answer: {ev.NOT_IN_DOCUMENTS}" in judge.prompts[1]


@pytest.mark.parametrize("reply", ["not json", '{"reason": "no verdict"}', "[true]"])
def test_judge_answer_treats_bad_reply_as_wrong(reply: str) -> None:
    assert ev.judge_answer(make_question(), "2 years.", FakeLLM(reply)) == (
        False,
        "judge reply was not valid JSON",
    )


# --- Whole run -------------------------------------------------------------------------


def test_evaluate_retrieval_only_does_not_need_an_llm(db: VectorStore) -> None:
    questions = [make_question(pages=[1]), make_question(pages=[3]), NOT_ANSWERABLE]

    results = ev.evaluate(questions, db, k=1)

    assert [r["rank"] for r in results] == [1, None, None]
    assert all(r["answer"] == "" and r["correct"] is None for r in results)
    assert results[2]["expected"] == "(not in documents)"
    assert results[0]["retrieved"] == "manual.pdf p.1"

    summary = ev.summarize(results, questions)
    assert summary["answerable"] == 2
    assert summary["retrieval_hits"] == 1
    assert summary["mrr"] == 0.5
    assert summary["answers_checked"] == 0
    assert "| Correct page retrieved (top-1) | 1/2 (50%) |" in ev.summary_table(summary, k=1)
    assert "Correct answer" not in ev.summary_table(summary, k=1)


def test_evaluate_with_llm_grades_answers_and_citations(db: VectorStore) -> None:
    questions = [make_question(), NOT_ANSWERABLE]
    replies = iter(["Two years [manual.pdf, page 1].", rag.MESSAGES["en"]["not_found"]])

    results = ev.evaluate(questions, db, k=2, ask=lambda prompt: next(replies))

    assert [r["correct"] for r in results] == [True, True]
    assert [r["cited_expected_page"] for r in results] == [True, None]
    summary = ev.summarize(results, questions)
    table = ev.summary_table(summary, k=2)
    assert "| Correct answer | 2/2 (100%) |" in table
    assert "| Answer cites the right page | 1/1 (100%) |" in table


def test_evaluate_records_llm_errors_and_continues(db: VectorStore) -> None:
    def flaky(prompt: str) -> str:
        if "warranty" in prompt.lower().split("question:")[-1]:
            raise RuntimeError("429 rate limit")
        return rag.MESSAGES["en"]["not_found"]

    results = ev.evaluate([make_question(), NOT_ANSWERABLE], db, ask=flaky)

    assert results[0]["note"] == "error: 429 rate limit"
    assert results[0]["correct"] is None
    assert results[0]["rank"] == 1  # retrieval is still measured
    assert results[1]["correct"] is True
    assert ev.summarize(results, [make_question(), NOT_ANSWERABLE])["errors"] == 1


def test_evaluate_stops_when_api_key_is_missing(db: VectorStore) -> None:
    def no_key(prompt: str) -> str:
        raise llm.MissingApiKeyError("GEMINI_API_KEY is not set")

    with pytest.raises(llm.MissingApiKeyError):
        ev.evaluate([make_question()], db, ask=no_key)


def test_write_results_saves_one_row_per_question(db: VectorStore, tmp_path: Path) -> None:
    results = ev.evaluate([make_question(), NOT_ANSWERABLE], db, k=1)
    out = tmp_path / "out" / "results.csv"

    ev.write_results(results, out)

    with open(out, encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    assert [row["question"] for row in rows] == [q["question"] for q in results]
    assert rows[0]["rank"] == "1"


# --- Command line ----------------------------------------------------------------------


@pytest.fixture
def fake_cli(monkeypatch: pytest.MonkeyPatch) -> FakeLLM:
    """Make the CLI use the fake embedder and a fake LLM."""
    monkeypatch.setattr(ev, "VectorStore", lambda path: VectorStore(path, FakeEmbedder()))
    fake = FakeLLM("It has a 2-year limited warranty [sample.pdf, page 1].")
    monkeypatch.setattr(llm, "ask_llm", lambda prompt, json_mode=False: fake(prompt))
    return fake


def test_cli_retrieval_only_on_sample_pdf(
    fake_cli: FakeLLM, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "results.csv"
    args = ["--docs", str(SAMPLE_PDF.parent), "--retrieval-only", "--out", str(out)]

    assert ev.main(args) == 0

    printed = capsys.readouterr().out
    assert "Documents: sample.pdf (2 chunks)" in printed
    assert "| Metric (6 test questions) | Score |" in printed
    assert "| Correct page retrieved (top-4) | 5/5 (100%) |" in printed
    assert fake_cli.prompts == []
    assert out.exists()


def test_cli_with_llm(
    fake_cli: FakeLLM, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "results.csv"
    args = ["--docs", str(SAMPLE_PDF.parent), "--sleep", "0", "--out", str(out)]

    assert ev.main(args) == 0

    printed = capsys.readouterr().out
    assert len(fake_cli.prompts) == 6
    # The fake always talks about the warranty, so only the first question is right.
    assert "| Correct answer | 1/6 (17%) |" in printed


def test_cli_reports_missing_pdf(
    fake_cli: FakeLLM, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "other.pdf").write_bytes(SAMPLE_PDF.read_bytes())

    assert ev.main(["--docs", str(tmp_path), "--retrieval-only"]) == 1
    assert "sample.pdf not found" in capsys.readouterr().out


def test_cli_reports_empty_docs_folder(
    fake_cli: FakeLLM, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert ev.main(["--docs", str(tmp_path), "--retrieval-only"]) == 1
    assert "no PDF files found" in capsys.readouterr().out


def test_cli_reports_missing_api_key(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(ev, "VectorStore", lambda path: VectorStore(path, FakeEmbedder()))
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    llm.get_client.cache_clear()

    args = ["--docs", str(SAMPLE_PDF.parent), "--out", str(tmp_path / "r.csv")]
    assert ev.main(args) == 1
    assert "--retrieval-only" in capsys.readouterr().out


def test_cli_rejects_judge_with_retrieval_only(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        ev.main(["--retrieval-only", "--judge"])
    assert exc.value.code == 2
