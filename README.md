# Sanjeevani: symptom-based disease screening chatbot

M.Sc. Statistics dissertation project by Shyamal Kumar Das, Visva-Bharati University (2024):
*Disease Classification based on Statistical Machine Learning Models and Implementation in a Chatbot called Sanjeevani*.

> **Not a medical device.** For information only, not a diagnosis. In an emergency, seek medical care immediately.

## What is in this repository

The app here is a **later, lightweight web rewrite** of the dissertation chatbot. It is not the original code.

| | Dissertation (2024) | This app |
|---|---|---|
| Interface | Kivy / KivyMD chatbot | Browser app served by Python |
| Text features | spaCy word vectors | TF-IDF (words, bigrams, character 4-grams) |
| Models | MNB, LR, RF, KNN, MLP, SVM | Logistic regression, Complement NB, Multinomial NB |
| Combination | Majority vote | Weighted probability average |
| Small talk | DialoGPT | Rules, with optional Gemini / OpenAI-compatible API |

`experiments/reproduce_report.py` reconstructs the dissertation's six-model vote.

## Run

Python 3.9 or later, no third-party packages:

```bash
python app.py                 # http://127.0.0.1:8000
```

Options: `--no-browser`, `--port 8080`.

For open-ended chat, set `GEMINI_API_KEY` (model: `GEMINI_MODEL`, default `gemini-3.6-flash`) or
`OPENAI_API_KEY` (`OPENAI_MODEL`, `OPENAI_BASE_URL`). Messages typed on the chat screen are then sent to that
provider. Without a key, or if a request fails, the app answers offline.

## Retrain and test

```bash
python diagnosis.py --train              # 5-fold CV, rebuilds model.json.gz
python -m unittest discover -s tests -v
```

## Results

5-fold stratified cross-validation on 1,272 rows and 34 classes:

| Method | Accuracy |
|---|---|
| This app (ensemble) | 92.77% (top-3: 95.99%) |
| Reconstructed six-model vote, spaCy vectors | 87.42% |
| Dissertation, as reported | 88.10% |

The rows are not a like-for-like comparison: features, models and data cleaning differ. About 10% of rows
have a near-duplicate (80% or more shared words), so all cross-validation scores are likely optimistic.

## Reproduce the dissertation method

```bash
pip install -r experiments/requirements.txt
python experiments/reproduce_report.py
```

## Data

`SymptomsDisease.csv` is a cleaned dataset with 1,272 rows and 34 classes. The dissertation cites
[Symptom2Disease on Kaggle](https://www.kaggle.com/datasets/niyarrbarman/symptom2disease) as its source,
but that dataset covers only 24 of these conditions. The source of the other 10 classes (92 rows) is not yet
documented: Contact Dermatitis, Vitiligo, Ringworm, Eczema, Scabies, Folliculitis, Hives, Athlete's Foot,
Rosacea and Shingles. They have only 6 to 10 rows each, so their results are much less reliable.

## Limitations

- Always picks from 34 conditions, though it can answer "Unknown" for unclear input.
- Emergency warnings are simple English pattern rules. They will miss phrasings and can warn needlessly.
- Match scores come from a hand-weighted ensemble and are not calibrated probabilities.
- Not clinically validated.

## License

The code is released under the [MIT License](LICENSE). The licence does not cover the dataset or the
image and audio files in `static/assets/`, which keep their original terms.
