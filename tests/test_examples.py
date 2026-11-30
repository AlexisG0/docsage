from pathlib import Path

from docsage.eval import load_dataset

ROOT = Path(__file__).resolve().parent.parent


def test_typer_example_dataset_is_valid() -> None:
    examples = load_dataset(ROOT / "examples" / "typer" / "questions.jsonl")
    assert len(examples) >= 10
    assert all(e.relevant for e in examples)
