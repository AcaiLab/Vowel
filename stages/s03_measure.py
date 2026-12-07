import math
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from praatio import textgrid

from .common import (
    AGES,
    ALIGNED,
    CORPORA,
    RESULTS,
    TOKENS,
    log,
    read_manifest,
    save_frame,
    write_csv,
)
from .common import AGES as AGE_ORDER

IPA_VOWELS = set("iɨʉɯuɪʏʊeøɘɵɤoəɛœɜɞʌɔæɐaɶɑɒɚɝ")
ARPA_MONOPHTHONGS = {"AA", "AE", "AH", "AO", "EH", "ER", "IH", "IY", "UH", "UW"}


def is_monophthong(phone: str) -> bool:
    raw = str(phone).strip()
    arpa = re.sub(r"[0-2]$", "", raw.upper())
    if arpa in ARPA_MONOPHTHONGS:
        return True
    label = unicodedata.normalize("NFD", raw.lower())
    nuclei = [char for char in label if char in IPA_VOWELS]
    return len(nuclei) == 1


def aligned_dir(lang: str) -> Path:
    return ALIGNED / lang


def primary_tokens(lang: str):
    from praatio import textgrid

    manifest = read_manifest(lang)
    tokens = []
    seen = set()
    seen_by_age = Counter()
    selected_by_age = Counter(row["age_group"] for row in manifest.values())
    no_phone_tier = parse_errors = 0
    phone_counts = Counter()
    for path in aligned_dir(lang).rglob("*.TextGrid"):
        key = (path.parent.name, path.stem)
        info = manifest.get(key)
        if info is None:
            continue
        seen.add(key)
        seen_by_age[info["age_group"]] += 1
        try:
            tg = textgrid.openTextgrid(str(path), includeEmptyIntervals=True)
            tier_name = next(
                (name for name in tg.tierNames if name.lower() in ("phones", "phone")), None
            )
            if tier_name is None:
                no_phone_tier += 1
                continue
            entries = tg.getTier(tier_name).entries
        except Exception:
            parse_errors += 1
            continue
        vowel_entries = []
        for start, end, label in entries:
            label = str(label).strip()
            phone_counts[label] += 1
            duration = float(end) - float(start)
            if duration > 0 and is_monophthong(label):
                vowel_entries.append((duration * 1000.0, label))
        if not vowel_entries:
            continue
        try:
            clip_duration = float(info.get("duration_s", ""))
        except (TypeError, ValueError):
            clip_duration = max((float(entry[1]) for entry in entries), default=0.0)
        if not math.isfinite(clip_duration) or clip_duration <= 0:
            clip_duration = max((float(entry[1]) for entry in entries), default=0.0)
        gross_vowel_rate = len(vowel_entries) / clip_duration if clip_duration > 0 else np.nan
        for duration_ms, phone in vowel_entries:
            tokens.append(
                {
                    "language": lang,
                    "speaker": info["speaker_key"],
                    "clip": info["clip_key"],
                    "age": info["age_group"],
                    "gender": info["gender"],
                    "prompt": info["prompt_id"],
                    "phone": phone,
                    "duration_ms": duration_ms,
                    "vowel_rate": gross_vowel_rate,
                }
            )
    metrics = {
        "language": lang,
        "sampled_clips": len(manifest),
        "matched_textgrids": len(seen),
        "alignment_coverage_pct": 100 * len(seen) / len(manifest) if manifest else 0.0,
        "alignment_coverage_by_age": {
            age: {
                "selected_clips": int(selected_by_age[age]),
                "matched_textgrids": int(seen_by_age[age]),
                "coverage_pct": 100 * seen_by_age[age] / selected_by_age[age]
                if selected_by_age[age]
                else 0.0,
            }
            for age in AGE_ORDER
        },
        "clips_without_phone_tier": no_phone_tier,
        "textgrid_parse_errors": parse_errors,
        "monophthong_vowel_tokens": len(tokens),
        "unique_phone_labels": sorted(phone_counts),
    }
    return tokens, metrics


def get_tier(tg, names: tuple[str, ...]):
    name = next((n for n in tg.tierNames if n.strip().lower() in names), None)
    return tg.getTier(name).entries if name else []


def is_length_marked(phone: str) -> bool:
    return "ː" in phone or "ˑ" in phone


def base_phone(phone: str) -> str:
    return phone.replace("ː", "").replace("ˑ", "")


def phone_word_positions(vowels: list[tuple[float, float, str]], word_entries):
    word_vowels: dict[int, list[int]] = defaultdict(list)
    mapped_word: dict[int, int] = {}
    word_spans = []
    for ix, (ws, we, label) in enumerate(word_entries):
        if str(label).strip():
            word_spans.append((ix, float(ws), float(we), str(label).strip()))
    for vi, (start, end, _phone) in enumerate(vowels):
        mid = (start + end) / 2
        matches = [
            (max(0.0, min(end, we) - max(start, ws)), ix)
            for ix, ws, we, _label in word_spans
            if ws <= mid <= we
        ]
        if matches:
            word_ix = max(matches)[1]
            mapped_word[vi] = word_ix
            word_vowels[word_ix].append(vi)
    last_word = word_spans[-1][0] if word_spans else None
    positions = ["unmapped"] * len(vowels)
    phrase_final = [False] * len(vowels)
    for word_ix, indices in word_vowels.items():
        for order, vi in enumerate(indices):
            if len(indices) == 1:
                positions[vi] = "single_vowel_word"
            elif order == len(indices) - 1:
                positions[vi] = "word_final"
            elif order == 0:
                positions[vi] = "word_initial"
            else:
                positions[vi] = "word_medial"
            phrase_final[vi] = word_ix == last_word and order == len(indices) - 1
    return positions, phrase_final


def annotated_tokens(lang: str):
    manifest = read_manifest(lang)
    records = []
    matched = set()
    clip_data = {}
    aligned_dir = ALIGNED / lang
    for n, path in enumerate(aligned_dir.rglob("*.TextGrid"), start=1):
        key = (path.parent.name, path.stem)
        info = manifest.get(key)
        if info is None:
            continue
        try:
            tg = textgrid.openTextgrid(str(path), includeEmptyIntervals=True)
            phone_entries = get_tier(tg, ("phones", "phone"))
            word_entries = get_tier(tg, ("words", "word"))
        except Exception:
            continue
        if not phone_entries:
            continue
        matched.add(key)
        wav_path = CORPORA / lang / key[0] / f"{key[1]}.wav"
        if not wav_path.is_file():
            continue
        vowels = [
            (float(s), float(e), str(label).strip())
            for s, e, label in phone_entries
            if float(e) > float(s) and is_monophthong(str(label).strip())
        ]
        if not vowels:
            continue
        duration = float(info.get("duration_s") or 0)
        if duration <= 0:
            duration = max(float(e) for _s, e, _lab in phone_entries)
        rate = len(vowels) / duration if duration else np.nan
        positions, phrase_final = phone_word_positions(vowels, word_entries)
        clip = key[1]
        clip_data[(key[0], clip)] = {
            "speaker": key[0],
            "clip": clip,
            "wav": wav_path,
            "age": info["age_group"],
            "gender": info.get("gender", "Not reported"),
            "prompt": info.get("prompt_id", ""),
            "vowel_rate": rate,
        }
        for i, (start, end, phone) in enumerate(vowels):
            records.append(
                {
                    "language": lang,
                    "speaker": key[0],
                    "clip": clip,
                    "age": info["age_group"],
                    "gender": info.get("gender", "Not reported"),
                    "prompt": info.get("prompt_id", ""),
                    "phone": phone,
                    "phone_base": base_phone(phone),
                    "length_marked": is_length_marked(phone),
                    "duration_ms": (end - start) * 1000,
                    "vowel_rate": rate,
                    "word_position": positions[i],
                    "phrase_final": phrase_final[i],
                    "start_s": start,
                    "end_s": end,
                }
            )
        if n % 5000 == 0:
            log(f"parse_progress language={lang} textgrids_seen={n} vowel_tokens={len(records)}")
    return pd.DataFrame(records), manifest, matched, clip_data


def make_alignment_balance(lang, manifest, matched):
    selected_counts = Counter()
    matched_counts = Counter()
    speakers = defaultdict(set)
    for (speaker, clip), info in manifest.items():
        group = (info["age_group"], info.get("gender", "Not reported"))
        selected_counts[group] += 1
        speakers[group].add(speaker)
        if (speaker, clip) in matched:
            matched_counts[group] += 1
    rows = []
    for group, selected in sorted(selected_counts.items()):
        age, gender = group
        aligned = matched_counts[group]
        rows.append(
            {
                "language": lang,
                "age_group": age,
                "gender": gender,
                "selected_clips": selected,
                "matched_textgrids": aligned,
                "alignment_coverage_pct": 100 * aligned / selected if selected else np.nan,
                "unique_speakers": len(speakers[group]),
            }
        )
    age_rates = {
        age: sum(matched_counts[(a, g)] for a, g in selected_counts if a == age)
        / max(1, sum(selected_counts[(a, g)] for a, g in selected_counts if a == age))
        for age in AGES
    }
    gender_rates = {
        (age, gender): matched_counts[(age, gender)] / n
        for (age, gender), n in selected_counts.items()
    }
    return rows, age_rates, gender_rates


def main(args):
    for lang in args.langs:
        records, coverage = primary_tokens(lang)
        if not records:
            raise ValueError(
                f"No matched vowel tokens for {lang}. Check the manifests and MFA TextGrids."
            )
        tokens = pd.DataFrame(records)
        save_frame(TOKENS / f"{lang}_primary.csv.gz", tokens)
        by_age = tokens.groupby("age").agg(
            speakers=("speaker", "nunique"),
            clips=("clip", "nunique"),
            monophthong_vowel_tokens=("phone", "size"),
        )
        by_age = by_age.reindex(AGES, fill_value=0).rename_axis("age_group").reset_index()
        folder = RESULTS / "coverage" / lang
        save_frame(folder / "sample_by_age.csv", by_age.assign(language=lang))
        write_csv(
            folder / "alignment_by_age.csv",
            [
                {"language": lang, "age_group": age, **row}
                for age, row in coverage.pop("alignment_coverage_by_age").items()
            ],
        )
        write_csv(folder / "alignment.csv", [coverage])
        del records, tokens

        annotated, manifest, matched, _ = annotated_tokens(lang)
        if annotated.empty:
            raise ValueError(
                f"No annotated tokens for {lang}. Confirm that prepared WAVs are available."
            )
        balance, age_rates, cell_rates = make_alignment_balance(lang, manifest, matched)
        annotated["alignment_probability"] = [
            cell_rates.get((a, g), age_rates.get(a, 1.0))
            for a, g in zip(annotated.age, annotated.gender)
        ]
        save_frame(TOKENS / f"{lang}_annotated.csv.gz", annotated)
        write_csv(folder / "alignment_by_age_and_gender.csv", balance)
        log(
            f"{lang}: {coverage['matched_textgrids']} matched TextGrids, {len(annotated)} annotated vowels"
        )
