import csv
import os
import time
from pathlib import Path

import pandas as pd

ROOT = Path(os.environ.get("CVMULTI_ROOT", "work")).expanduser().resolve()
DATA_VERSION = "cv-corpus-27.0-2026-09-11"
LANGS = ["ja", "en", "de", "fr", "es"]
AGES = ["Teens", "20s", "30s", "40s", "50s"]
AGE_RANK = {age: rank for rank, age in enumerate(AGES)}
ANALYSIS = ROOT / "analysis"
MANIFESTS = ANALYSIS / "manifests"
CORPORA = ANALYSIS / "mfa" / "corpus"
ALIGNED = ANALYSIS / "mfa" / "aligned"
PRIVATE = ANALYSIS / "private"
TOKENS = PRIVATE / "tokens"
MATCHED = PRIVATE / "matched_clips"
RESULTS = ANALYSIS / "results"


def dataset_dir(lang: str) -> Path:
    return ROOT / lang / DATA_VERSION / lang


def manifest_path(lang: str) -> Path:
    return MANIFESTS / f"{lang}_sample.tsv"


def read_manifest(lang: str) -> dict:
    path = manifest_path(lang)
    if not path.is_file():
        raise FileNotFoundError(f"Run the sample stage first: {path}")
    with path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    result = {}
    for row in rows:
        result[(row["speaker_key"], row["clip_key"])] = row
    return result


def log(message: str) -> None:
    print(f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} {message}", flush=True)


def normalize_binary_gender(value: object) -> str | None:
    x = str(value or "").strip().lower()
    if "female" in x or "feminine" in x:
        return "female"
    if "male" in x or "masculine" in x:
        return "male"
    return None


def save_frame(path, frame):
    import tempfile

    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        temporary = Path(tmp.name)
    try:
        compression = "gzip" if path.suffix == ".gz" else None
        frame.to_csv(temporary, index=False, compression=compression)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def write_csv(path, rows):
    save_frame(path, pd.DataFrame(rows))


def load_tokens(lang, *, primary=False):
    suffix = "primary" if primary else "annotated"
    path = TOKENS / f"{lang}_{suffix}.csv.gz"
    return pd.read_csv(
        path,
        dtype={"speaker": str, "clip": str, "prompt": str, "phone": str},
        keep_default_na=False,
        na_values=[""],
        float_precision="round_trip",
    )
