"""Clean and normalize SymptomsDisease.csv in place (UTF-8, RFC 4180)."""

from __future__ import annotations

import csv
import io
import re
from collections import Counter
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
CSV_PATH = PROJECT_DIR / "SymptomsDisease.csv"

LABEL_MAP = {
    "allergy": "Allergy",
    "diabetes": "Diabetes",
    "drug reaction": "Drug Reaction",
    "peptic ulcer disease": "Peptic Ulcer Disease",
    "urinary tract infection": "Urinary Tract Infection",
    "gastroesophageal reflux disease": "Gastroesophageal Reflux Disease",
    "chicken pox": "Chicken Pox",
    "cervical spondylosis": "Cervical Spondylosis",
    "fungal infection": "Fungal Infection",
}

# Verified encoding-corruption fixes (literal '?' bytes in the original CSV).
CORRUPTION_FIXES: list[tuple[str, str]] = [
    ("bumps??resembling acne??that", "bumps - resembling acne - that"),
    ("look?like?odules", "look like nodules"),
    ("back?re", "back're"),
    ("head?pain", "head pain"),
    ("head?ain", "head pain"),
    ("my?kin", "my skin"),
    ("from?y", "from my"),
    ("?y anus", "My anus"),
    ("? simply", "I simply"),
    ("don? feel", "don't feel"),
    ("don? know", "don't know"),
    ("can? do", "can't do"),
    ("can? sleep", "can't sleep"),
    ("changing? lot", "changing a lot"),
    ("scurring? lot", "scarring a lot"),
    ("skin.?", "skin."),
]

# Verified synonym-spin corruptions & common medical typos in the dataset.
TEXT_REPLACEMENTS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bon behalf of Pine Tree State\b", re.I), "for me"),
    (re.compile(r"\bon behalf of American state\b", re.I), "for me"),
    (re.compile(r"\bfor the American state\b", re.I), "for me"),
    (re.compile(r"\bfor the American government\b", re.I), "for me"),
    (re.compile(r"\bon behalf of Maine\b", re.I), "for me"),
    (re.compile(r"\bon behalf of me\b", re.I), "for me"),
    (re.compile(r"\bheavy on behalf of\b", re.I), "hard for"),
    (re.compile(r"\bonerous on behalf of\b", re.I), "hard for"),
    (re.compile(r"\barea unit\b", re.I), "are"),
    (re.compile(r"\bput together been\b", re.I), "also been"),
    (re.compile(r"\bconjointly been\b", re.I), "also been"),
    (re.compile(r"\bto steer\b", re.I), "to walk"),
    (re.compile(r"\bgrownup\b", re.I), "grown"),
    (re.compile(r"\bjoints have matured\b", re.I), "joints are swollen"),
    (re.compile(r"\bjoints are older\b", re.I), "joints are swollen"),
    (re.compile(r"\bneck has been really strong\b", re.I), "neck has been really stiff"),
    (re.compile(r"\bneck has been rock solid\b", re.I), "neck has been really stiff"),
    (re.compile(r"\bneck has been truly solid\b", re.I), "neck has been really stiff"),
    (re.compile(r"\bfrail in my muscles\b", re.I), "weak in my muscles"),
    (re.compile(r"\blow moods\b", re.I), "low temperatures"),
    (re.compile(r"\bspirits have been incredibly low\b", re.I), "temperatures have been very low"),
    (re.compile(r"\bfrequently croak\b", re.I), "frequently cough"),
    (re.compile(r"\bscurring\b", re.I), "scarring"),
    (re.compile(r"\bscurrying\b", re.I), "scarring"),
    (re.compile(r"\bnonheritable\b", re.I), "acquired"),
    (re.compile(r"\buninherited\b", re.I), "acquired"),
    (re.compile(r"\bnot inherited\b", re.I), "acquired"),
    # Common spelling errors that hurt token matching.
    (re.compile(r"\bvomitting\b", re.I), "vomiting"),
    (re.compile(r"\bapetite\b", re.I), "appetite"),
    (re.compile(r"\bexperince\b", re.I), "experience"),
    (re.compile(r"\bexperinenced\b", re.I), "experienced"),
    (re.compile(r"\baccomapanied\b", re.I), "accompanied"),
    (re.compile(r"\bacompanied\b", re.I), "accompanied"),
    (re.compile(r"\bnauseaus\b", re.I), "nauseous"),
    (re.compile(r"\bnauseos\b", re.I), "nauseous"),
    (re.compile(r"\bbehing\b", re.I), "behind"),
    (re.compile(r"\bexhasuted\b", re.I), "exhausted"),
    (re.compile(r"\bofetn\b", re.I), "often"),
    (re.compile(r"\bpersitent\b", re.I), "persistent"),
    (re.compile(r"\bbloos\b", re.I), "blood"),
    (re.compile(r"\bthiis\b", re.I), "this"),
    (re.compile(r"\btited\b", re.I), "tired"),
    (re.compile(r"\bcoludy\b", re.I), "cloudy"),
    (re.compile(r"\bstorng\b", re.I), "strong"),
    (re.compile(r"\bstrted\b", re.I), "started"),
    (re.compile(r"\bwhie\b", re.I), "while"),
    (re.compile(r"\bburing\b", re.I), "burning"),
    (re.compile(r"\bheadches\b", re.I), "headaches"),
    (re.compile(r"\btemperatues\b", re.I), "temperatures"),
    (re.compile(r"\bhace\b", re.I), "have"),
    (re.compile(r"\bbreething\b", re.I), "breathing"),
    (re.compile(r"\bbrethe\b", re.I), "breathe"),
    (re.compile(r"\bpropelry\b", re.I), "properly"),
    (re.compile(r"\brunny\b|\brunnny\b", re.I), "runny"),
    (re.compile(r"\binconvinience\b", re.I), "inconvenience"),
    (re.compile(r"\baburning\b", re.I), "a burning"),
    (re.compile(r"\bbeacuse\b", re.I), "because"),
    (re.compile(r"\bdifficultly\b", re.I), "difficulty"),
    (re.compile(r"\bmaintianing\b", re.I), "maintaining"),
    (re.compile(r"\bsclap\b", re.I), "scalp"),
    (re.compile(r"\bfucntion\b", re.I), "function"),
    (re.compile(r"\bpalipatations\b", re.I), "palpitations"),
    (re.compile(r"\bfeelinf\b", re.I), "feeling"),
    (re.compile(r"\bcontinious\b", re.I), "continuous"),
    (re.compile(r"\bdiarrhoeal\b|\bdiarrhoeic\b", re.I), "diarrheal"),
    (re.compile(r"\bdiarrhoea\b", re.I), "diarrhea"),
    (re.compile(r"\banaemia\b", re.I), "anemia"),
    (re.compile(r"\bodour\b", re.I), "odor"),
    (re.compile(r"\bcoloured\b", re.I), "colored"),
    (re.compile(r"\bcolour\b", re.I), "color"),
    (re.compile(r"\bflavour\b", re.I), "flavor"),
    (re.compile(r"\brealised\b", re.I), "realized"),
    (re.compile(r"\bmaterialised\b", re.I), "materialized"),
    (re.compile(r"\bpee is black\b", re.I), "urine is dark"),
    (re.compile(r"\bblack urine\b", re.I), "dark urine"),
]

# Third-person encyclopedia definitions that leak the disease name verbatim.
DEFINITION_PREFIXES = (
    "hives, also known as urticaria",
    "scabies, a contagious skin condition",
    "acne manifests in various forms",
    "eczema, also known as atopic dermatitis",
    "athlete's foot, medically termed tinea pedis",
    "folliculitis manifests as",
    "rosacea typically presents",
    "contact dermatitis presents",
    "impetigo, a highly contagious",
    "ringworm, also known as tinea corporis",
    "shingles, caused by the varicella-zoster",
    "psoriasis, a chronic skin condition",
    "vitiligo, a skin condition affecting pigmentation",
)

# Verified non-symptom / wrong-subject / truncated rows to drop.
DROP_SUBSTRINGS = (
    "my dog has this patch of hairless skin",
    "my child's daycare called and said she has impetigo",
    "interested in treatment options. i've heard about creams, light therapy",
    "are there any resources or support groups available",
    "interested in exploring alternative therapies like acupuncture",
    "was diagnosed with eczema a few months ago, but the creams",
)


def normalize_label(label: str) -> str:
    cleaned = re.sub(r"\s+", " ", label.strip())
    return LABEL_MAP.get(cleaned.lower(), cleaned)


def clean_text(text: str, disease: str) -> str:
    t = text.strip()
    for bad, good in CORRUPTION_FIXES:
        t = t.replace(bad, good)
    # Strip stray outer quotes left by triple-quoted / malformed CSV rows.
    t = t.strip().strip('"').strip()
    t = re.sub(r'"{2,}', '"', t)
    t = t.replace('"', "")
    for pattern, repl in TEXT_REPLACEMENTS:
        t = pattern.sub(repl, t)
    # Remove trailing orphaned spaces/dots issues.
    t = re.sub(r"\s+", " ", t).strip()
    # Scrub self-naming shortcut hints like "Could this be Vitiligo?" / "my psoriasis"
    # so the classifier learns symptoms instead of memorizing class labels.
    base_name = re.sub(r"\s*\(.*?\)", "", disease).strip()
    if len(base_name) >= 4:
        label_pat = re.compile(rf"\b{re.escape(base_name)}\b", re.I)
        scrubbed = label_pat.sub("this condition", t)
        if scrubbed != t:
            t = scrubbed
    # Remove trailing/leading punctuation artifacts like "regularly have..." missing 'I'.
    if t.startswith("regularly have indigestion"):
        t = "I " + t
    if t.startswith("must confess that"):
        t = "I " + t
    return t


def _repair_raw_lines(raw_text: str) -> str:
    """Repair the unclosed quote on Fungal infection row 328 before CSV parsing."""
    lines = raw_text.splitlines()
    repaired: list[str] = []
    for i, line in enumerate(lines):
        # Original line 328 ends with `skin.?` and never closes its quote.
        if line.startswith('Fungal infection,"') and not line.rstrip().endswith('"'):
            line = line.rstrip() + '"'
        # Original line 329 ends with trailing `"""` without an opening quote.
        if line.startswith("Fungal infection,") and not line.startswith('Fungal infection,"') and line.rstrip().endswith('"""'):
            prefix, rest = line.split(",", 1)
            rest = rest.strip().rstrip('"').strip()
            line = f'{prefix},"{rest}"'
        repaired.append(line)
    return "\n".join(repaired)


def should_drop_row(text: str) -> bool:
    low = text.lower().strip()
    if len(low) < 25:
        return True
    if low.endswith("have been getting"):
        return True
    if any(low.startswith(p) for p in DEFINITION_PREFIXES):
        return True
    if any(sub in low for sub in DROP_SUBSTRINGS):
        return True
    return False


def clean_csv(src_path: Path = CSV_PATH, dst_path: Path = CSV_PATH) -> dict[str, object]:
    raw_bytes = src_path.read_bytes()
    try:
        raw_text = raw_bytes.decode("utf-8-sig")
    except UnicodeDecodeError:
        raw_text = raw_bytes.decode("ISO-8859-1")

    repaired_text = _repair_raw_lines(raw_text)
    reader = csv.DictReader(io.StringIO(repaired_text))

    cleaned_rows: list[tuple[str, str]] = []
    seen_keys: set[tuple[str, str]] = set()
    stats = Counter()

    for row in reader:
        stats["input_rows"] += 1
        disease = normalize_label(row.get("Disease name") or "")
        text = row.get("Text") or ""
        if not disease or not text.strip():
            stats["dropped_blank"] += 1
            continue
        if should_drop_row(text.strip().strip('"').strip()):
            stats["dropped_off_domain"] += 1
            continue
        text = clean_text(text, disease)
        dedup_key = (disease, re.sub(r"[^a-z0-9]+", " ", text.lower()).strip())
        if dedup_key in seen_keys:
            stats["dropped_duplicates"] += 1
            continue
        seen_keys.add(dedup_key)
        cleaned_rows.append((disease, text))

    with dst_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Disease name", "Text"])
        writer.writerows(cleaned_rows)

    label_counts = Counter(d for d, _ in cleaned_rows)
    return {
        "rows_in": stats["input_rows"],
        "rows_out": len(cleaned_rows),
        "dropped_blank": stats["dropped_blank"],
        "dropped_off_domain": stats["dropped_off_domain"],
        "dropped_duplicates": stats["dropped_duplicates"],
        "classes": len(label_counts),
        "min_class_count": min(label_counts.values()),
        "max_class_count": max(label_counts.values()),
        "label_counts": dict(sorted(label_counts.items())),
    }


if __name__ == "__main__":
    summary = clean_csv()
    print(
        f"Cleaned CSV: {summary['rows_in']} -> {summary['rows_out']} rows | "
        f"{summary['classes']} classes (min={summary['min_class_count']}, max={summary['max_class_count']}) | "
        f"dropped dupes={summary['dropped_duplicates']}, off_domain={summary['dropped_off_domain']}, "
        f"blank={summary['dropped_blank']}"
    )
    for name, count in summary["label_counts"].items():  # type: ignore[union-attr]
        print(f"  {count:3d}  {name}")
