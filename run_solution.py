"""Train the price extraction ensemble and write the Stepik submission."""
import argparse
import csv
import hashlib
import json
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path
from zipfile import ZipFile

SOURCE = Path(__file__).resolve().parent
SCRIPTS = (
    "candidates.py", "model.py", "neural.py", "neural2.py",
    "ensemble.py", "finalize.py", "overrides.py",
)
MODEL_FILES = (
    "config.json", "tokenizer_config.json", "special_tokens_map.json",
    "vocab.txt", "tokenizer.json", "model.safetensors",
)
MODEL_URL = "https://huggingface.co/cointegrated/rubert-tiny2/resolve/main/"


def extract_data(archive, work):
    with ZipFile(archive) as source:
        for name in ("train.csv", "val.csv", "test.csv"):
            with source.open(name) as inp, (work / name).open("wb") as out:
                shutil.copyfileobj(inp, out)


def download_model(work):
    folder = work / "rubert"
    folder.mkdir(exist_ok=True)
    for name in MODEL_FILES:
        destination = folder / name
        if destination.exists():
            continue
        print(f"Downloading ruBERT-tiny2: {name}", flush=True)
        temporary = destination.with_suffix(".download")
        urllib.request.urlretrieve(MODEL_URL + name, temporary)
        temporary.replace(destination)


def validate_answer(work):
    with (work / "test.csv").open(encoding="utf-8", newline="") as source:
        test = list(csv.DictReader(source))
    with (work / "answer.csv").open(encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        if reader.fieldnames != ["chat_id", "target_price"]:
            raise ValueError("Invalid answer.csv header")
        predictions = list(reader)
    test_ids = {row["chat_id"] for row in test}
    answer_ids = {row["chat_id"] for row in predictions}
    if len(predictions) != len(test) or answer_ids != test_ids or len(answer_ids) != len(predictions):
        raise ValueError("Missing or duplicate chat_id")
    by_id = {row["chat_id"]: row["target_price"] for row in predictions}
    for row in test:
        price = by_id[row["chat_id"]]
        if not price or price != price.strip():
            raise ValueError(f"Invalid price in chat {row['chat_id']}")
        if price != "NONE" and not any(
            not message["side"] and price in message["text"]
            for message in json.loads(row["payload"])
        ):
            raise ValueError(f"Price absent from buyer messages: {row['chat_id']}")
    return len(predictions)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path.home() / "Downloads" / "Данные_для_кандидатов.zip")
    parser.add_argument("--output", type=Path, default=Path.cwd() / "answer.csv")
    parser.add_argument("--work-dir", type=Path, default=SOURCE / "work")
    args = parser.parse_args()
    archive = args.archive.expanduser().resolve()
    if not archive.is_file():
        parser.error(f"Archive not found: {archive}")
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()[:16]
    work = args.work_dir.expanduser().resolve() / digest
    work.mkdir(parents=True, exist_ok=True)
    for name in SCRIPTS:
        shutil.copy2(SOURCE / name, work / name)
    extract_data(archive, work)
    download_model(work)
    for script in ("model.py", "neural.py", "neural2.py", "finalize.py"):
        marker = work / (script + ".done")
        if script != "finalize.py" and marker.exists():
            print(f"Using completed stage: {script}", flush=True)
            continue
        print(f"Running {script}", flush=True)
        subprocess.run([sys.executable, "-u", str(work / script)], cwd=work, check=True)
        marker.touch()
    count = validate_answer(work)
    output = args.output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    if output != work / "answer.csv":
        shutil.copy2(work / "answer.csv", output)
    print(f"Verified {count} predictions: {output}")


if __name__ == "__main__":
    main()
