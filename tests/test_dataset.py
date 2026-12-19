import json
from pathlib import Path

import pytest

from rag_eval.dataset import DatasetError, item_schema, load_dataset


def write(tmp_path: Path, rows: list[object], name: str = "d.jsonl") -> Path:
    p = tmp_path / name
    p.write_text("\n".join(r if isinstance(r, str) else json.dumps(r) for r in rows))
    return p


ANSWERABLE = {"id": "a1", "question": "What is x?", "relevant_passages": ["x is 1"]}
ABSTAIN = {"id": "b1", "question": "What is y?", "should_abstain": True}


def test_loads_valid(tmp_path):
    items = load_dataset(write(tmp_path, [ANSWERABLE, ABSTAIN]))
    assert [i.id for i in items] == ["a1", "b1"] and items[1].should_abstain


@pytest.mark.parametrize(
    ("row", "fragment"),
    [
        ({"id": "a", "question": "What is x?"}, "relevant_passages"),
        ({**ABSTAIN, "relevant_passages": ["z is here"]}, "relevant_passages"),
        ({**ANSWERABLE, "extra": 1}, "extra"),
        ({**ANSWERABLE, "id": "bad id!"}, "id"),
        ({**ANSWERABLE, "relevant_passages": []}, "relevant_passages"),
        ("{not json", "invalid JSON"),
    ],
)
def test_rejects_bad_rows(tmp_path, row, fragment):
    with pytest.raises(DatasetError, match=fragment):
        load_dataset(write(tmp_path, [row]))


def test_rejects_duplicates_wrong_suffix_empty_and_size(tmp_path):
    with pytest.raises(DatasetError, match="duplicate"):
        load_dataset(write(tmp_path, [ANSWERABLE, ANSWERABLE]))
    with pytest.raises(DatasetError, match=r"\.jsonl"):
        load_dataset(write(tmp_path, [ANSWERABLE], "d.json"))
    with pytest.raises(DatasetError, match="empty"):
        load_dataset(write(tmp_path, [""]))
    with pytest.raises(DatasetError, match="exceeds"):
        load_dataset(write(tmp_path, [ANSWERABLE]), max_bytes=5)
    with pytest.raises(DatasetError, match="more than"):
        load_dataset(write(tmp_path, [ANSWERABLE, ABSTAIN]), max_items=1)
    with pytest.raises(DatasetError, match="not a file"):
        load_dataset(tmp_path / "missing.jsonl")


def test_schema_is_valid_json_schema():
    assert item_schema()["required"] == ["id", "question"]


def test_mini_dataset_is_valid_and_gold_is_verbatim_in_corpus(mini_dataset):
    items = load_dataset(mini_dataset)
    assert len(items) == 30 and sum(i.should_abstain for i in items) == 10
    corpus = "\n".join(p.read_text() for p in Path("examples/toy_rag/corpus").glob("*.txt"))
    for it in items:
        for passage in it.relevant_passages:
            assert passage in corpus, (it.id, passage)
