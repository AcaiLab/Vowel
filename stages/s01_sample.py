import csv
import hashlib
import json
import math
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import wavfile

from .common import AGES as AGE_ORDER
from .common import (
    ANALYSIS,
    CORPORA,
    DATA_VERSION,
    LANGS,
    MANIFESTS,
    dataset_dir,
    manifest_path,
    read_manifest,
)

AGE_MAP = {
    "teens": "Teens",
    "twenties": "20s",
    "thirties": "30s",
    "fourties": "40s",
    "forties": "40s",
    "fifties": "50s",
}
SAMPLE_SEEDS = {"ja": "cv-ja-v27-voice-eda-2026-11-28-v1"}


def source_audio_path(lang: str, basename: str) -> Path:
    staged = ANALYSIS / "selected_source" / lang / "clips" / basename
    if staged.is_file():
        return staged
    return dataset_dir(lang) / "clips" / basename


def seed_for(lang: str) -> str:
    return SAMPLE_SEEDS.get(lang, f"cv-{lang}-v27-crossling-vowel-v1")


def h(value: str, length: int = 20) -> str:
    return hashlib.sha256(str(value).encode("utf-8")).hexdigest()[:length]


def age_label(value: object) -> str | None:
    return AGE_MAP.get(str(value).strip().lower())


def gender_group(values) -> str:
    labels = {str(v).strip().lower() for v in values if str(v).strip().lower() not in ("", "-")}
    if not labels:
        return "Not reported"
    if len(labels) > 1:
        return "Conflicting"
    label = next(iter(labels))
    if "female" in label:
        return "Female/feminine"
    if "male" in label:
        return "Male/masculine"
    return "Other self-report"


def read_source(lang: str) -> pd.DataFrame:
    path = dataset_dir(lang) / "validated.tsv"
    if not path.is_file():
        raise FileNotFoundError(f"Missing extracted metadata: {path}")
    return pd.read_csv(
        path, sep="\t", dtype=str, keep_default_na=False, na_filter=False, quoting=csv.QUOTE_NONE
    )


def speaker_metadata(frame: pd.DataFrame):
    d = frame.copy()
    d["age_group"] = d["age"].map(age_label)
    ages, genders = {}, {}
    for cid, group in d.groupby("client_id", sort=False):
        if not cid:
            continue
        labels = set(group["age_group"].dropna())
        ages[cid] = next(iter(labels)) if len(labels) == 1 else "Conflicting/unknown"
        genders[cid] = gender_group(group["gender"])
    return d, ages, genders


def sample_manifest(
    lang: str,
    max_speakers_per_age: int = 500,
    max_clips_per_speaker: int = 10,
    max_twenties_speakers: int = 1500,
    excluded_speaker_hashes: set[str] | None = None,
):
    excluded_speaker_hashes = excluded_speaker_hashes or set()
    frame = read_source(lang)
    d, speaker_ages, speaker_genders = speaker_metadata(frame)
    d = d[d["age_group"].isin(AGE_ORDER)].copy()
    d["consistent_age"] = d["client_id"].map(speaker_ages)
    d = d[
        (d["consistent_age"].isin(AGE_ORDER))
        & (d["age_group"] == d["consistent_age"])
        & (d["client_id"] != "")
    ].copy()

    eligible_speakers = {
        age: int(d.loc[d.consistent_age == age, "client_id"].nunique()) for age in AGE_ORDER
    }
    eligible_clips = {age: int((d.consistent_age == age).sum()) for age in AGE_ORDER}
    eligible_clients = set(d["client_id"].tolist())
    excluded_cross_language_speakers = sum(
        h(cid, 16) in excluded_speaker_hashes for cid in eligible_clients
    )
    selected_clients = set()
    seed = seed_for(lang)
    for age in AGE_ORDER:
        clients = d.loc[d.consistent_age == age, "client_id"].drop_duplicates().tolist()
        clients = sorted(clients, key=lambda cid: h(f"{seed}|speaker|{age}|{cid}", 64))
        clients = [cid for cid in clients if h(cid, 16) not in excluded_speaker_hashes]
        limit = max_twenties_speakers if age == "20s" else max_speakers_per_age
        if limit > 0:
            clients = clients[:limit]
        selected_clients.update(clients)
    d = d[d.client_id.isin(selected_clients)].copy()

    duration_map = {}
    duration_path = dataset_dir(lang) / "clip_durations.tsv"
    if duration_path.is_file():
        durations = pd.read_csv(
            duration_path, sep="\t", dtype=str, keep_default_na=False, na_filter=False
        )
        if {"clip", "duration[ms]"}.issubset(durations.columns):
            clips = durations["clip"].astype(str).str.rsplit("/", n=1).str[-1]
            secs = pd.to_numeric(durations["duration[ms]"], errors="coerce") / 1000.0
            duration_map = dict(zip(clips, secs))

    records = []
    for cid, group in d.groupby("client_id", sort=False):
        age = speaker_ages[cid]
        group = group.drop_duplicates("sentence_id").copy()
        group["_key"] = group["path"].map(lambda p: h(f"{seed}|{p}", 64))
        group = group.sort_values("_key", kind="stable").head(max_clips_per_speaker)
        speaker_key = f"{age}_" + h(cid, 16)
        for row in group.to_dict("records"):
            basename = Path(str(row["path"])).name
            sentence_id = str(row.get("sentence_id", ""))
            if not sentence_id:
                sentence_id = h(str(row.get("sentence", "")), 32)
            duration = duration_map.get(basename)
            try:
                duration = float(duration)
                if not math.isfinite(duration) or duration <= 0:
                    duration = None
            except (TypeError, ValueError):
                duration = None
            records.append(
                {
                    "language": lang,
                    "speaker_key": speaker_key,
                    "clip_key": h(basename),
                    "age_group": age,
                    "gender": speaker_genders.get(cid, "Not reported"),
                    "prompt_id": sentence_id,
                    "transcript": " ".join(str(row.get("sentence", "")).split()),
                    "source_basename": basename,
                    "duration_s": "" if duration is None else f"{duration:.6f}",
                }
            )
    if len({r["clip_key"] for r in records}) != len(records):
        raise RuntimeError(f"Duplicate clip keys in {lang} sample")
    summary = {
        "language": lang,
        "dataset": DATA_VERSION,
        "eligible_speakers_by_age": eligible_speakers,
        "eligible_clips_by_age": eligible_clips,
        "sample_speakers_by_age": {
            age: len({r["speaker_key"] for r in records if r["age_group"] == age})
            for age in AGE_ORDER
        },
        "sample_clips_by_age": dict(Counter(r["age_group"] for r in records)),
        "sample_max_speakers_per_age": max_speakers_per_age,
        "sample_max_twenties_speakers": max_twenties_speakers,
        "sample_max_clips_per_speaker": max_clips_per_speaker,
        "excluded_cross_language_speakers": int(excluded_cross_language_speakers),
        "sample_seed": seed,
        "conflicting_or_unknown_age_speakers": int(
            sum(1 for age in speaker_ages.values() if age == "Conflicting/unknown")
        ),
    }
    return records, summary


def write_manifest(lang: str, records: list[dict]):
    MANIFESTS.mkdir(mode=0o700, parents=True, exist_ok=True)
    path = manifest_path(lang)
    fields = [
        "language",
        "speaker_key",
        "clip_key",
        "age_group",
        "gender",
        "prompt_id",
        "transcript",
        "source_basename",
        "duration_s",
    ]
    if path.is_file():
        existing = list(read_manifest(lang).values())
        if existing == records:
            return path
        if (CORPORA / lang).exists():
            raise ValueError(
                f"The sample for {lang} has changed. Use a fresh data workspace for a different sample."
            )
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    path.chmod(0o600)
    return path


def profile(langs: list[str], max_speakers: int, max_clips: int, max_twenties: int):
    summaries = []
    selected_speaker_hashes = set()
    # preserve cross-language speaker disjointness when the pipeline is run in stages
    for other_lang in LANGS:
        if other_lang in langs or not manifest_path(other_lang).is_file():
            continue
        for speaker_key, _clip_key in read_manifest(other_lang):
            selected_speaker_hashes.add(speaker_key.split("_", 1)[1])
    for lang in langs:
        records, summary = sample_manifest(
            lang, max_speakers, max_clips, max_twenties, selected_speaker_hashes
        )
        write_manifest(lang, records)
        summaries.append(summary)
        selected_speaker_hashes.update(record["speaker_key"].split("_", 1)[1] for record in records)
        print(json.dumps({"stage": "profile", **summary}), flush=True)
    ANALYSIS.mkdir(mode=0o700, parents=True, exist_ok=True)
    (ANALYSIS / "profile.json").write_text(json.dumps(summaries, indent=2), encoding="utf-8")


def decode_to_wav(audio_path: Path, wav_path: Path):
    import av

    with av.open(str(audio_path), mode="r") as container:
        stream = container.streams.audio[0]
        resampler = av.AudioResampler(format="fltp", layout="mono", rate=16000)
        chunks = []
        for frame in container.decode(stream):
            out = resampler.resample(frame)
            if out is not None:
                if not isinstance(out, list):
                    out = [out]
                chunks.extend(x.to_ndarray().reshape(-1) for x in out)
        try:
            tail = resampler.resample(None)
            if tail is not None:
                if not isinstance(tail, list):
                    tail = [tail]
                chunks.extend(x.to_ndarray().reshape(-1) for x in tail)
        except Exception:
            pass
    if not chunks:
        raise ValueError("empty audio")
    samples = np.concatenate(chunks).astype(np.float32, copy=False)
    if not len(samples) or not np.all(np.isfinite(samples)):
        raise ValueError("invalid audio samples")
    samples = np.clip(samples, -1.0, 1.0)
    wavfile.write(str(wav_path), 16000, (samples * 32767.0).astype(np.int16))


def prepare(langs: list[str]):
    for lang in langs:
        records = list(read_manifest(lang).values())
        summary = {"language": lang, "selected_clips": len(records)}
        path = manifest_path(lang)
        corpus = CORPORA / lang
        corpus.mkdir(mode=0o700, parents=True, exist_ok=True)
        errors = Counter()
        decoded = 0
        started = time.time()
        for record in records:
            speaker_dir = corpus / record["speaker_key"]
            speaker_dir.mkdir(mode=0o700, exist_ok=True)
            wav_path = speaker_dir / f"{record['clip_key']}.wav"
            lab_path = speaker_dir / f"{record['clip_key']}.lab"
            if wav_path.is_file() and lab_path.is_file():
                decoded += 1
                continue
            audio_path = source_audio_path(lang, record["source_basename"])
            try:
                decode_to_wav(audio_path, wav_path)
                lab_path.write_text(record["transcript"], encoding="utf-8")
                lab_path.chmod(0o600)
                decoded += 1
            except Exception:
                errors[record["age_group"]] += 1
                if wav_path.exists():
                    wav_path.unlink()
                if lab_path.exists():
                    lab_path.unlink()
            if decoded and decoded % 1000 == 0:
                print(
                    json.dumps(
                        {
                            "stage": "prepare_progress",
                            "language": lang,
                            "decoded": decoded,
                            "selected": len(records),
                            "elapsed_min": round((time.time() - started) / 60, 1),
                        }
                    ),
                    flush=True,
                )
        prep_summary = {
            **summary,
            "decoded_clips": decoded,
            "decode_errors_by_age": dict(errors),
            "manifest": str(path),
            "corpus": str(corpus),
            "elapsed_min": round((time.time() - started) / 60, 2),
        }
        summary_path = ANALYSIS / "mfa" / lang / "prepare_summary.json"
        summary_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        summary_path.write_text(json.dumps(prep_summary, indent=2), encoding="utf-8")
        summary_path.chmod(0o600)
        print(
            json.dumps({"stage": "prepare_complete", "language": lang, **prep_summary}), flush=True
        )
        if decoded != len(records) or errors:
            raise RuntimeError(f"Audio preparation incomplete for {lang}; see {summary_path}")


def main(args):
    if not args.reuse_manifests:
        profile(
            args.langs,
            args.max_speakers_per_age,
            args.max_clips_per_speaker,
            args.max_twenties_speakers,
        )
    if not args.metadata_only:
        prepare(args.langs)
