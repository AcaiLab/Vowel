import argparse
import importlib
import os
import subprocess
from pathlib import Path

STAGES = {
    "sample": ("s01_sample", "Select speakers and prompts, then decode audio."),
    "align": ("s02_align", "Run the five language-specific MFA models."),
    "measure": ("s03_measure", "Extract vowel tokens, timing features and coverage."),
    "contrasts": (
        "s04_age_contrasts",
        "Estimate prompt-matched age differences and pool languages.",
    ),
    "robustness": ("s05_robustness", "Check boundary shifts, weighting and subgroups."),
    "aligners": ("s06_aligner_comparison", "Compare MFA and BFA for matched speakers."),
    "trends": ("s07_age_trends", "Fit age trends and repeat them in balanced samples."),
    "interactions": (
        "s08_position_and_length",
        "Test word position and Japanese vowel length marks.",
    ),
    "specificity": (
        "s09_vowels_and_consonants",
        "Compare vowel and consonant timing in the same clips.",
    ),
    "pitch": (
        "s10_pitch_prediction",
        "Evaluate pitch, voicing and vowel timing on held-out speakers.",
    ),
    "xlsr": ("s11_xlsr_prediction", "Evaluate frozen XLS-R embeddings with and without timing."),
    "figure": (
        "s12_plot_age_contrasts.R",
        "Draw the paper's age-contrast figure from aggregate results.",
    ),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, help="Data workspace. Defaults to CVMULTI_ROOT or ./work."
    )
    commands = parser.add_subparsers(dest="stage", required=True)
    for name, (_, description) in STAGES.items():
        command = commands.add_parser(name, help=description, description=description)
        if name in ("sample", "align", "measure"):
            command.add_argument(
                "--langs",
                nargs="+",
                choices=["ja", "en", "de", "fr", "es"],
                default=["ja", "en", "de", "fr", "es"],
            )
        if name == "sample":
            command.add_argument("--max-speakers-per-age", type=int, default=500)
            command.add_argument("--max-twenties-speakers", type=int, default=1500)
            command.add_argument("--max-clips-per-speaker", type=int, default=10)
            command.add_argument(
                "--metadata-only",
                action="store_true",
                help="Write manifests without decoding audio.",
            )
            command.add_argument(
                "--reuse-manifests",
                action="store_true",
                help="Decode from existing sample manifests.",
            )
        elif name == "align":
            command.add_argument("--num-jobs", type=int, default=12)
    args = parser.parse_args()
    os.umask(0o077)
    if args.root is not None:
        os.environ["CVMULTI_ROOT"] = str(args.root.expanduser().resolve())
    if args.stage == "figure":
        from stages.common import RESULTS

        script = Path(__file__).resolve().parent / "stages" / STAGES["figure"][0]
        subprocess.run(
            ["Rscript", str(script), str(RESULTS / "age_contrasts"), str(RESULTS / "figures")],
            check=True,
        )
    else:
        module = importlib.import_module("stages." + STAGES[args.stage][0])
        module.main(args)


if __name__ == "__main__":
    main()
