"""Turn the raw RAGTruth files into one cleaned JSONL for the QA task.

Raw files (downloaded to eval/data/ by --download):
  response.jsonl     id, source_id, model, labels[], split, quality, response
  source_info.jsonl  source_id, task_type, source_info{question, passages}, ...
Hallucination labels are character spans into `response`:
  {start, end, text, label_type, implicit_true}.

Output, one JSON object per response:
  id, source_id, model, split (train | dev | test), quality, question, passages[], answer,
  hallucinated (any span), spans[], sentences[{index, text, start, end, hallucinated}]

Rules (CLAUDE.md):
  - QA task only; keep the official train/test split.
  - A sentence is hallucinated if it overlaps ANY labelled span.
  - An answer is hallucinated if it has any span.
  - About 15% of TRAIN becomes dev, chosen by source_id: every source is answered by six
    models, and the same passages must not sit in both train and dev.
"""

import argparse
import json
import random
import re
import urllib.request
from pathlib import Path

from app.pipeline.claims import split_claims

DATA = Path(__file__).parent / "data"
RAW_URL = "https://raw.githubusercontent.com/ParticleMedia/RAGTruth/main/dataset/{}.jsonl"
DEV_FRACTION = 0.15
_PASSAGE_MARK = re.compile(r"(?:^|\n\n)passage \d+:")


def download() -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    for name in ("response", "source_info"):
        urllib.request.urlretrieve(RAW_URL.format(name), DATA / f"{name}.jsonl")


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def split_passages(text: str) -> list[str]:
    """Split 'passage 1:...' blocks into a list. Each passage later becomes one 'page'."""
    parts = [p.strip() for p in _PASSAGE_MARK.split(text)]
    parts = [p for p in parts if p]
    return parts or [text.strip()]


def overlaps(start: int, end: int, spans: list[dict]) -> bool:
    return any(start < s["end"] and s["start"] < end for s in spans)


def label_sentences(answer: str, spans: list[dict]) -> list[dict]:
    return [
        {
            "index": c.index,
            "text": c.text,
            "start": c.start_char,
            "end": c.end_char,
            "hallucinated": overlaps(c.start_char, c.end_char, spans),
        }
        for c in split_claims(answer)
    ]


def assign_dev(source_ids: list[str], seed: int = 0) -> set[str]:
    ids = sorted(set(source_ids))
    random.Random(seed).shuffle(ids)
    return set(ids[: round(len(ids) * DEV_FRACTION)])


def prepare(responses: list[dict], sources: dict[str, dict]) -> list[dict]:
    qa = [r for r in responses if sources[r["source_id"]]["task_type"] == "QA"]
    dev = assign_dev([r["source_id"] for r in qa if r["split"] == "train"])
    rows = []
    for r in qa:
        info = sources[r["source_id"]]["source_info"]
        spans = r["labels"]
        split = "dev" if r["split"] == "train" and r["source_id"] in dev else r["split"]
        rows.append(
            {
                "id": r["id"],
                "source_id": r["source_id"],
                "model": r["model"],
                "split": split,
                "quality": r["quality"],
                "question": info["question"],
                "passages": split_passages(info["passages"]),
                "answer": r["response"],
                "hallucinated": bool(spans),
                "spans": [
                    {
                        "start": s["start"],
                        "end": s["end"],
                        "type": s["label_type"],
                        "implicit_true": s["implicit_true"],
                    }
                    for s in spans
                ],
                "sentences": label_sentences(r["response"], spans),
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--download", action="store_true", help="fetch the raw files first")
    parser.add_argument("--out", type=Path, default=DATA / "ragtruth_qa.jsonl")
    args = parser.parse_args()
    if args.download:
        download()
    responses = read_jsonl(DATA / "response.jsonl")
    sources = {s["source_id"]: s for s in read_jsonl(DATA / "source_info.jsonl")}
    rows = prepare(responses, sources)
    with args.out.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    by_split = {k: sum(r["split"] == k for r in rows) for k in ("train", "dev", "test")}
    sent = sum(len(r["sentences"]) for r in rows)
    bad = sum(s["hallucinated"] for r in rows for s in r["sentences"])
    print(f"{len(rows)} answers {by_split}; {sent} sentences, {bad} hallucinated -> {args.out}")


if __name__ == "__main__":
    main()
