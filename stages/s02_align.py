import json
import os
import shutil
import subprocess
import time
from pathlib import Path

from .common import ALIGNED, ANALYSIS, CORPORA

MFA_MODELS = {
    "ja": "japanese_mfa",
    "en": "english_mfa",
    "de": "german_mfa",
    "fr": "french_mfa",
    "es": "spanish_mfa",
}


def align(langs: list[str], num_jobs: int):
    executable = shutil.which(os.environ.get("MFA_BIN", "mfa"))
    if not executable:
        raise FileNotFoundError(
            "MFA is required for alignment. Activate the MFA environment or set MFA_BIN."
        )
    for lang in langs:
        model = MFA_MODELS[lang]
        marker = ANALYSIS / "mfa" / lang / "align_complete.json"
        if marker.is_file():
            print(
                json.dumps(
                    {
                        "stage": "align_skipped",
                        "language": lang,
                        "reason": "completed marker exists",
                    }
                ),
                flush=True,
            )
            continue
        corpus, out = CORPORA / lang, ALIGNED / lang
        out.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        out.mkdir(mode=0o700, parents=True, exist_ok=True)
        log = ANALYSIS / "mfa" / lang / "mfa_align.log"
        log.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        cmd = [
            executable,
            "align",
            str(corpus),
            model,
            model,
            str(out),
            "--num_jobs",
            str(num_jobs),
            "--output_format",
            "long_textgrid",
            "--ignore_oovs",
            "--clean",
            "--overwrite",
        ]
        print(
            json.dumps(
                {"stage": "align_start", "language": lang, "model": model, "num_jobs": num_jobs}
            ),
            flush=True,
        )
        env = os.environ.copy()
        env["PATH"] = (
            str(Path(executable).parent)
            + os.pathsep
            + os.environ.get("MFA_DEPENDENCY_BIN", str(Path(executable).parent))
            + os.pathsep
            + env.get("PATH", "")
        )
        with log.open("w", encoding="utf-8") as handle:
            result = subprocess.run(
                cmd, stdout=handle, stderr=subprocess.STDOUT, check=False, env=env
            )
        print(
            json.dumps(
                {
                    "stage": "align_complete",
                    "language": lang,
                    "exit_code": result.returncode,
                    "log": str(log),
                }
            ),
            flush=True,
        )
        if result.returncode != 0:
            raise RuntimeError(f"MFA alignment failed for {lang}; inspect {log}")
        marker.write_text(
            json.dumps(
                {
                    "language": lang,
                    "model": model,
                    "completed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "log": str(log),
                },
                indent=2,
            ),
            encoding="utf-8",
        )


def main(args):
    align(args.langs, args.num_jobs)
