# Vowel timing across age groups in Common Voice

This code compares vowel duration in Japanese, English, German, French and Spanish read speech from Common Voice v27.

## Data and setup

From this folder, point `CVMULTI_ROOT` at your data workspace. The code looks for the following structure.

```text
<data workspace>/
  ja/cv-corpus-27.0-2026-09-11/ja/
    validated.tsv
    clip_durations.tsv
    clips/
  en/cv-corpus-27.0-2026-09-11/en/
  de/cv-corpus-27.0-2026-09-11/de/
  fr/cv-corpus-27.0-2026-09-11/fr/
  es/cv-corpus-27.0-2026-09-11/es/
```


```bash
export CVMULTI_ROOT="/path/to/private/data-workspace"
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```


```bash
for model in japanese_mfa english_mfa german_mfa french_mfa spanish_mfa; do
  mfa model download acoustic "$model"
  mfa model download dictionary "$model"
done
```

## Run the analyses

```bash
python run.py sample
python run.py align --num-jobs 12
python run.py measure
python run.py contrasts
python run.py robustness
python run.py aligners
python run.py trends
python run.py interactions
python run.py specificity
python run.py pitch
python run.py xlsr
python run.py figure
```
