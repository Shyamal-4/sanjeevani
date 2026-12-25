"""Lightweight, dependency-free symptom-to-disease classifier (pure Python stdlib).

Replaces the old spaCy en_core_web_lg + XGBoost + scikit-learn import-time
training pipeline with a compact, persisted TF-IDF ensemble (Complement NB,
Multinomial NB, L2-regularized Logistic Regression, and class-centroid cosine
similarity) with negation handling, OOD rejection, and red-flag triage.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

PROJECT_DIR = Path(__file__).resolve().parent
CSV_PATH = PROJECT_DIR / "SymptomsDisease.csv"
MODEL_PATH = PROJECT_DIR / "model.json.gz"

DISCLAIMER = (
    "Informational screening only — not a medical diagnosis. "
    "Consult a qualified healthcare professional for evaluation and treatment."
)

# Stopwords exclude negation tokens so "no fever" is preserved properly.
STOPWORDS = frozenset(
    {
        "a", "about", "above", "after", "again", "all", "also", "am", "an", "and",
        "any", "are", "as", "at", "be", "because", "been", "before", "being",
        "below", "between", "both", "by", "can", "could", "day", "days", "did",
        "do", "does", "doing", "down", "during", "each", "even", "every", "few",
        "for", "from", "get", "getting", "got", "had", "has", "have", "having",
        "he", "her", "here", "hers", "him", "his", "how", "i", "if", "im", "in",
        "into", "is", "it", "its", "ive", "just", "keep", "like", "lot", "lots",
        "made", "make", "making", "many", "may", "me", "might", "more", "most",
        "much", "must", "my", "myself", "now", "of", "on", "once", "only", "or",
        "other", "our", "out", "over", "own", "past", "really", "same", "saw",
        "see", "seem", "seems", "she", "should", "since", "so", "some", "someone",
        "something", "sometimes", "started", "starting", "still", "such", "than",
        "that", "the", "their", "them", "then", "there", "these", "they", "thing",
        "things", "think", "this", "those", "though", "through", "time", "to",
        "today", "too", "try", "trying", "under", "up", "us", "used", "using",
        "very", "want", "was", "way", "we", "week", "weeks", "well", "were",
        "what", "when", "where", "which", "while", "who", "whom", "why", "will",
        "with", "work", "would", "yesterday", "yet", "you", "your", "yourself",
        "feel", "feeling", "felt", "experienced", "experiencing", "experience",
        "noticed", "noticing", "notice", "doctor", "doc", "mom", "dad", "mommy",
        "hey", "hello", "hi", "please", "help", "worried", "worry", "concerning",
        "concerned", "quite", "pretty", "bit", "little", "rather", "lately",
        "recently", "especially", "often", "frequently", "constantly", "always",
        "uncomfortable", "discomfort", "unpleasant", "miserable", "strange",
        "unusual", "terrible", "awful", "horrible", "bad", "worse", "severe",
        "extreme", "extremely", "intense", "mild", "minor", "major", "huge",
        "tiny", "small", "large", "big", "area", "areas", "part", "parts",
        "place", "places", "body", "whole", "around", "along", "accompanied",
        "become", "becoming", "became", "causing", "cause", "causes", "due",
        "unable", "able", "hard", "difficult", "difficulty", "problem",
        "problems", "issue", "issues", "trouble", "symptom", "symptoms",
        "condition", "health", "wrong", "know", "sure", "tell",
    }
)

NEGATION_WORDS = frozenset(
    {
        "no", "not", "never", "none", "nothing", "neither", "nor", "without",
        "hardly", "barely", "cant", "cannot", "dont", "doesnt", "didnt",
        "wont", "isnt", "arent", "wasnt", "werent", "havent", "hasnt", "hadnt",
    }
)

CLAUSE_BREAK_WORDS = frozenset({"but", "however", "although", "though", "except", "yet", "whereas"})

# Common medical typos normalized at both training and inference time.
TYPO_MAP = {
    "vomitting": "vomiting",
    "apetite": "appetite",
    "experince": "experience",
    "experinenced": "experienced",
    "acompanied": "accompanied",
    "accomapanied": "accompanied",
    "nauseaus": "nauseous",
    "nauseos": "nauseous",
    "exhasuted": "exhausted",
    "persitent": "persistent",
    "bloos": "blood",
    "coludy": "cloudy",
    "storng": "strong",
    "buring": "burning",
    "headches": "headaches",
    "temperatues": "temperatures",
    "breething": "breathing",
    "brethe": "breathe",
    "runnny": "runny",
    "sclap": "scalp",
    "palipatations": "palpitations",
    "diarrhoea": "diarrhea",
    "diarrhoeal": "diarrheal",
    "diarrhoeic": "diarrheic",
    "anaemia": "anemia",
    "odour": "odor",
    "colour": "color",
    "coloured": "colored",
    "scurring": "scarring",
    "scurrying": "scarring",
    "feaver": "fever",
    "fiver": "fever",
    "stomachache": "stomach ache",
    "headach": "headache",
    "hedache": "headache",
    "dizzyness": "dizziness",
    "itchines": "itchiness",
    "caugh": "cough",
    "caughing": "coughing",
    "sneezeing": "sneezing",
    "swolen": "swollen",
    "pimple": "pimples",
    "rashes": "rash",
    "mucous": "mucus",
    "phlem": "phlegm",
    "throath": "throat",
    "jointpain": "joint pain",
    "backpain": "back pain",
    "chestpain": "chest pain",
    "pee": "urine",
    "peeing": "urinate",
    "urinat": "urinate",
    "belly": "abdomen",
    "tummy": "abdomen",
    "stomach": "abdomen",
    "butt": "anus",
    "rectum": "anus",
    "temp": "fever",
    "temps": "fever",
    "temperature": "fever",
    "breathless": "shortness breath",
    "puke": "vomit",
    "puking": "vomiting",
    "throwup": "vomit",
}

LEMMA_EXACT = {
    "rashes": "rash", "rashy": "rash",
    "itches": "itch", "itching": "itch", "itchy": "itch", "itchiness": "itch", "scratching": "scratch", "scratchy": "scratch",
    "pains": "pain", "painful": "pain", "paining": "pain", "aches": "ache", "aching": "ache", "achy": "ache",
    "sores": "sore", "blisters": "blister", "blistering": "blister",
    "lesions": "lesion", "nodules": "nodule", "nodular": "nodule", "bumps": "bump", "bumpy": "bump",
    "pimples": "pimple", "blackheads": "blackhead", "whiteheads": "whitehead", "pustules": "pustule",
    "welts": "welt", "hives": "hive", "scales": "scale", "scaly": "scale", "flakes": "flake", "flaky": "flake", "flaking": "flake",
    "peels": "peel", "peeling": "peel", "cracks": "crack", "cracked": "crack", "cracking": "crack", "fissures": "fissure",
    "bleeds": "bleed", "bleeding": "bleed", "bloody": "blood",
    "bruises": "bruise", "bruising": "bruise",
    "veins": "vein", "vessels": "vessel", "calves": "calf", "legs": "leg", "arms": "arm", "hands": "hand", "feet": "foot", "toes": "toe", "fingers": "finger", "nails": "nail", "joints": "joint", "knees": "knee", "elbows": "elbow", "wrists": "wrist", "lips": "lip", "eyes": "eye", "eyelids": "eyelid", "cheeks": "cheek", "ears": "ear", "teeth": "tooth", "muscles": "muscle", "muscular": "muscle", "limbs": "limb", "sinuses": "sinus", "nodes": "node", "glands": "gland",
    "cramps": "cramp", "cramping": "cramp",
    "swells": "swell", "swelling": "swell", "swollen": "swell", "bloated": "bloat", "bloating": "bloat", "puffy": "puff", "puffing": "puff", "enlarged": "enlarge",
    "sneezes": "sneeze", "sneezing": "sneeze",
    "coughs": "cough", "coughing": "cough",
    "wheezes": "wheeze", "wheezing": "wheeze",
    "sweats": "sweat", "sweating": "sweat", "perspiring": "sweat", "perspiration": "sweat",
    "chills": "chill", "chilly": "chill", "shivers": "shiver", "shivering": "shiver", "shakes": "shake", "shaking": "shake", "trembles": "tremble", "trembling": "tremble", "tremors": "tremor",
    "vomits": "vomit", "vomiting": "vomit", "nauseous": "nausea", "nauseated": "nausea", "queasy": "nausea",
    "headaches": "headache", "migraines": "migraine",
    "dizzy": "dizziness", "lightheaded": "dizziness", "vertigo": "dizziness", "woozy": "dizziness",
    "fatigued": "fatigue", "tiredness": "fatigue", "tired": "fatigue", "exhausted": "fatigue", "exhaustion": "fatigue", "weary": "fatigue", "weariness": "fatigue", "lethargic": "fatigue", "lethargy": "fatigue", "weakness": "weak", "weakened": "weak",
    "urinating": "urinate", "urination": "urinate", "urges": "urge", "stools": "stool", "motions": "motion", "constipated": "constipation",
    "abdominal": "abdomen", "stomachs": "abdomen",
    "breathing": "breathe", "breath": "breathe", "respiratory": "breathe",
    "burning": "burn", "burns": "burn", "stinging": "sting", "tingling": "tingle", "throbbing": "throb", "pulsing": "pulse",
    "oozing": "ooze", "weeping": "weep", "crusted": "crust", "crusting": "crust", "crusty": "crust",
    "spots": "spot", "patches": "patch", "blotches": "blotch", "scars": "scar", "scarring": "scar",
    "dents": "dent", "dented": "dent", "pits": "pit", "pitted": "pit",
    "inflamed": "inflammation", "inflammatory": "inflammation", "irritated": "irritation", "irritating": "irritation",
    "redness": "red", "redder": "red", "reddish": "red", "yellowish": "yellow", "darkened": "dark", "discolored": "discolor", "discoloured": "discolor", "depigmented": "pale", "white": "white",
    "congested": "congestion", "clogged": "congestion", "stuffy": "congestion", "blocked": "congestion",
    "runny": "runny", "watery": "watery", "dripping": "drip",
    "swallowing": "swallow", "belching": "belch", "burping": "burp", "hiccups": "hiccup",
    "palpitations": "palpitation", "pounding": "rapid", "racing": "rapid",
    "blurred": "blur", "blurry": "blur", "hazy": "blur", "distorted": "distort",
    "concentrating": "concentrate", "concentration": "concentrate", "focusing": "focus",
    "sleeping": "sleep", "insomnia": "sleep",
    "stiffness": "stiff", "tightness": "tight",
    "numbness": "numb", "sensitive": "sensitivity",
    "hurts": "hurt", "hurting": "hurt",
    "heals": "heal", "healing": "heal",
    "ooze": "ooze", "discharge": "discharge", "fluid": "fluid", "pus": "pus",
    "infections": "infection", "infected": "infection",
    "standing": "stand", "walking": "walk", "moving": "move", "running": "run", "sitting": "sit",
    "eating": "eat", "appetite": "appetite", "hunger": "hungry",
    "thirst": "thirsty", "drinking": "drink", "dehydrated": "dehydrate", "hydrated": "dehydrate",
    "feverish": "fever", "fevers": "fever",
    "smelling": "smell", "smelly": "smell", "foul": "foul",
    "tasting": "taste", "metallic": "metallic",
    "hairs": "hair", "dandruff": "dandruff",
    "hormones": "hormone", "menstrual": "menstrual", "vaginal": "vaginal",
    "depressed": "depression", "irritable": "irritability", "anxious": "anxiety",
}

DISEASE_INFO: dict[str, str] = {
    "Acne": "A skin condition where pores clog with oil and dead skin cells, causing pimples, blackheads, or whiteheads. Gentle cleansing and non-comedogenic products often help; see a dermatologist if severe or scarring.",
    "Allergy": "An immune reaction to triggers like pollen, dust, food, or dander, often causing sneezing, itching, watery eyes, or swelling. Identify and avoid triggers; seek urgent care for breathing trouble or throat swelling.",
    "Arthritis": "Joint inflammation causing pain, stiffness, swelling, and reduced mobility. A doctor can distinguish osteoarthritis, rheumatoid, or other types and recommend targeted care.",
    "Athlete's Foot (Tinea Pedis)": "A contagious fungal infection affecting the feet (especially between toes), causing itching, burning, scaling, or peeling. Keeping feet clean/dry and using OTC antifungals typically helps.",
    "Bronchial Asthma": "A chronic airway condition causing wheezing, shortness of breath, chest tightness, and coughing. Consult a physician for proper diagnosis and an inhaler/action plan.",
    "Cervical Spondylosis": "Age-related wear and tear of the neck's spinal discs and joints, commonly causing neck pain, stiffness, dizziness, or limb numbness/weakness. Seek prompt care if numbness or weakness progresses.",
    "Chicken Pox": "A contagious viral infection (varicella-zoster) marked by an itchy, blistering rash, fever, and fatigue. Rest, fluids, and avoiding scratching help; consult a doctor for high-risk individuals.",
    "Common Cold": "A mild viral upper-respiratory infection causing sneezing, runny/stuffy nose, sore throat, and cough. Rest, hydration, and symptom relief usually resolve it within 7-10 days.",
    "Contact Dermatitis": "Skin inflammation triggered by direct contact with an irritant or allergen (soaps, chemicals, metals, plants). Avoid the suspected trigger and soothe the skin; seek care for spreading or oozing rashes.",
    "Dengue": "A mosquito-borne viral illness causing high fever, severe headache, pain behind the eyes, muscle/joint aches, and rash. Seek prompt medical evaluation and stay hydrated; avoid NSAIDs like aspirin/ibuprofen until evaluated.",
    "Diabetes": "A metabolic condition affecting blood sugar regulation, often causing excessive thirst, frequent urination, fatigue, blurred vision, or slow-healing wounds. A simple blood glucose test by a doctor can confirm it.",
    "Dimorphic Hemorrhoids": "Swollen veins around the lower rectum or anus, causing pain, itching, constipation strain, or bright red bleeding with bowel movements. See a doctor to confirm the cause and rule out other GI conditions.",
    "Drug Reaction": "An unexpected side effect or adverse reaction to a medication (rash, dizziness, nausea, mood/hair changes, or tremors). Contact your prescribing doctor before stopping critical medications; seek urgent care for breathing trouble.",
    "Eczema": "A chronic inflammatory skin condition (atopic dermatitis) causing dry, itchy, red, or scaly patches. Regular fragrance-free moisturizing and avoiding triggers help manage flares.",
    "Folliculitis": "Inflammation or infection of hair follicles causing small red or pus-filled bumps around hair-bearing areas. Gentle hygiene and avoiding friction help; see a clinician if painful or spreading.",
    "Fungal Infection": "A skin infection caused by fungi, typically producing itchy, red, scaly, or discolored patches and small bumps. Topical antifungals often help; a clinician can confirm the specific type.",
    "Gastroesophageal Reflux Disease": "Chronic stomach acid backing up into the esophagus, causing heartburn, sour taste, burping, or trouble swallowing. Note: radiating chest pain must always be evaluated urgently to rule out heart conditions.",
    "Hives (Urticaria)": "Raised, itchy red or pink welts that appear suddenly on the skin, sometimes triggered by allergies, stress, cold, or sun. Seek emergency care if accompanied by throat tightness or trouble breathing.",
    "Hypertension": "High blood pressure that may cause headaches, dizziness, balance issues, or chest discomfort—often with no symptoms at all. Check blood pressure promptly; sudden severe chest pain requires emergency care.",
    "Impetigo": "A contagious bacterial skin infection forming red sores (often near the nose/mouth) that rupture and develop honey-colored crusts. Consult a doctor—prescription antibiotics are commonly needed.",
    "Jaundice": "Yellowing of the skin or eyes with dark urine, itching, fatigue, or abdominal pain caused by elevated bilirubin. Prompt medical evaluation is essential to find the underlying liver or bile-duct cause.",
    "Malaria": "A serious mosquito-borne parasitic infection featuring cyclical high fever, chills, sweating, headache, nausea, and muscle aches. Seek urgent medical testing and antimalarial treatment if suspected.",
    "Migraine": "Recurring neurological headaches often paired with visual disturbances/aura, blurred vision, nausea, neck stiffness, or mood shifts. A physician can help identify triggers and preventive or acute treatments.",
    "Peptic Ulcer Disease": "Sores in the stomach or upper small intestine lining causing burning upper-abdominal pain, indigestion, bloating, or nausea. Seek urgent care for vomiting blood or black, tarry stools.",
    "Pneumonia": "A lung infection causing cough with discolored phlegm, high fever, chills, chest pain, rapid heart rate, and trouble breathing. Seek prompt medical evaluation, especially if short of breath.",
    "Psoriasis": "An autoimmune skin condition producing thickened, red, silvery-scaled plaques—often on elbows, knees, or scalp—and sometimes nail pitting or joint pain. A dermatologist can tailor treatment.",
    "Ringworm (Tinea Corporis)": "A contagious fungal skin infection forming ring-shaped, red, scaly, itchy patches with raised borders. OTC antifungal creams are commonly used; avoid sharing towels or clothing.",
    "Rosacea": "A chronic facial skin condition marked by persistent redness, flushing, visible blood vessels, acne-like bumps, or irritated eyes. Gentle skincare and sun protection help limit flare-ups.",
    "Scabies": "A contagious skin infestation by tiny mites causing intense itching (often worse at night) and red bumps in skin folds, wrists, or between fingers. Requires prescription treatment and washing bedding/clothes.",
    "Shingles (Herpes Zoster)": "A painful, blistering rash caused by reactivation of the chickenpox virus, usually in a band on one side of the body. Early antiviral treatment from a doctor reduces pain and complications—urgent if near the eye.",
    "Typhoid": "A bacterial infection (usually from contaminated food/water) causing sustained fever, abdominal pain, headache, chills, constipation or diarrhea, and weakness. Requires prompt medical testing and antibiotics.",
    "Urinary Tract Infection": "An infection of the bladder or kidneys causing burning urination, frequent strong urges, cloudy/foul-smelling or bloody urine, and pelvic or back pain. See a clinician for urine testing and antibiotics.",
    "Varicose Veins": "Enlarged, twisted, visible leg veins often paired with aching, swelling, heaviness, or calf cramps after standing or walking. Compression stockings and medical evaluation can help prevent complications.",
    "Vitiligo": "A non-contagious pigmentation condition where loss of melanin produces smooth, pale or white patches on the skin. A dermatologist can discuss sun protection and optional repigmentation therapies.",
}

# Red-flag rules checked on clause-level text with negation awareness.
# Deliberately broad: a needless warning costs less than a missed emergency.
_URGENT = " Seek emergency care now."
RED_FLAG_RULES: list[tuple[str, re.Pattern[str]]] = [
    (message + _URGENT, re.compile(pattern, re.I))
    for message, pattern in (
        (
            "Chest pain or pressure can signal a heart or lung emergency.",
            r"chest\s+(?:\w+\s+){0,2}?(?:pain|hurts?|hurting|pressure|tightness|discomfort|heaviness)|"
            r"(?:pain|pressure|tightness|heaviness)\s+(?:in|on|across)\s+(?:my\s+|the\s+)?chest|"
            r"(?:arm|jaw)\s+and\s+(?:my\s+)?chest\s+(?:\w+\s+)?(?:hurts?|ache)|\bheart attack\b",
        ),
        (
            "Trouble breathing can be life-threatening.",
            r"(?:can'?t|cannot|can not|unable to|not able to|hard to|struggling to|difficult(?:y)?(?: in)?|trouble)\s+breath|"
            r"shortness of breath|short of breath|gasping|choking|\bsuffocat",
        ),
        (
            "Swelling of the throat, tongue, lips or face can be a severe allergic reaction.",
            r"throat\s+(?:(?!not\b|no\b)\w+\s+){0,3}?(?:tight|swollen|swelling|closing)|swelling.{0,20}throat|"
            r"(?:lips?|tongue|face)\s+(?:(?!not\b|no\b)\w+\s+){0,2}?(?:swelling|swollen|swelled)|"
            r"(?:swelling|swollen)\s+(?:of\s+)?(?:my\s+)?(?:lips?|tongue|face)",
        ),
        (
            "These can be signs of a stroke.",
            r"slurr\w*\s+(?:speech|words)|(?:speech|words).{0,15}slurr|face\s+(?:is\s+)?droop|drooping\s+face|"
            r"(?:weak\w*|numb\w*|paraly\w*).{0,30}\bone side\b|\bone side\b.{0,30}(?:weak|numb|paraly)",
        ),
        (
            "Bringing up blood, or black or tarry stools, can mean internal bleeding.",
            r"(?:vomit\w*|throw\w*\s+up|threw\s+up|cough\w*(?:\s+up)?|puk\w*)\s+(?:\w+\s+)?blood|"
            r"blood\w*.{0,15}vomit|vomit\w*.{0,25}\bblood|"
            r"(?:black|tarry)(?:\s+and)?(?:\s+tarry)?\s+(?:stools?|poop)|(?:stools?|poop)\s+(?:(?!not\b|no\b)\w+\s+){0,2}?(?:black|tarry)",
        ),
        (
            "Sudden or severe loss of vision needs urgent attention to protect your sight.",
            r"(?:loss of|lost|losing)\s+(?:my\s+)?(?:vision|sight)|sudden\w*.{0,20}(?:blind|vision)|"
            r"eye.{0,30}(?:blurry|blurred)\s+vision|vision.{0,20}blurry.{0,30}blind",
        ),
        (
            "A sudden or extremely severe headache can be an emergency.",
            r"worst headache|thunderclap|sudden\w*\s+(?:and\s+)?severe\s+headache",
        ),
        (
            "Fainting, seizures or loss of consciousness need urgent assessment.",
            r"\bfainted\b|passed out|\bunconscious|lost consciousness|\bseizure|convulsion",
        ),
        (
            "High fever with confusion or severe drowsiness needs prompt evaluation.",
            r"(?:fever|temperature).{0,50}\b(?:confus\w*|deliri\w*|faint\w*)|(?:confus\w*|deliri\w*).{0,50}(?:fever|temperature)",
        ),
    )
]
RED_FLAG_RULES.append(
    (
        "If you are thinking of harming yourself, please contact emergency services or a crisis line "
        "now (in India, Tele-MANAS: 14416) and tell someone near you.",
        re.compile(r"suicid|kill(?:ing)? myself|end(?:ing)? my life|want to die|(?:harm|hurt)(?:ing)? myself on purpose", re.I),
    )
)

# A negation only cancels a warning when nothing below separates it from the symptom.
_NEG_SCOPE_BREAK = re.compile(r",|\band\s+(?=i\b|my\b)|\band\s+now\b")
_NEG_CLAUSE_RE = re.compile(
    r"\b(?:no|not|never|without|don'?t|doesn'?t|haven'?t|hasn'?t|didn'?t|denied|denies)\b(?!\s+only)",
    re.I,
)

# Input must mention the body or a recognisable symptom before a condition is suggested.
_MEDICAL_ANCHOR = re.compile(
    r"\b(?:skin|head\w*|face|eyes?|nose|mouth|lips?|tongue|throat|neck|chest|back|stomach|belly|tummy|abdom\w*|"
    r"arms?|hands?|fingers?|legs?|calf|calves|knees?|feet|foot|toes?|joints?|muscles?|elbows?|scalp|hair|nails?|"
    r"anus|rectum|heart|lungs?|body|veins?|urin\w*|pee\w*|stools?|bowel\w*|motions?|appetite|weight|sleep\w*|"
    r"fever\w*|feverish|cough\w*|cold|rash\w*|itch\w*|pains?|painful|aches?|aching|sore\w*|vomit\w*|nause\w*|"
    r"diarrh\w*|constipat\w*|dizz\w*|fatigue\w*|tired\w*|exhaust\w*|weak\w*|chills?|shiver\w*|sweat\w*|sneez\w*|"
    r"phlegm|mucus|wheez\w*|breath\w*|blister\w*|pimples?|acne|blackheads?|swell\w*|swollen|bruis\w*|cramp\w*|"
    r"jaundice|blood\w*|bleed\w*|heartburn|acid\w*|indigestion|bloat\w*|numb\w*|tingl\w*|palpitat\w*|vision|"
    r"eyesight|visual|menstrua\w*|monthly cycle|vaginal|sex|mood\w*|concentrat\w*|focus(?:ed)?|remember\w*|"
    r"mental clarity|brain fog|buttocks?|breakouts?|"
    r"thirst\w*|hung(?:er|ry)|dandruff|lymph|sinus\w*|congest\w*|infection)\b",
    re.I,
)


def detect_red_flags(text: str) -> list[str]:
    """Return urgent medical warnings while respecting simple clause-level negation."""
    cleaned = text.lower().replace("\u2019", "'")
    clauses = re.split(r"[.;!?]+|\bbut\b|\bhowever\b", cleaned)
    warnings: list[str] = []
    for clause in clauses:
        for message, pattern in RED_FLAG_RULES:
            if message in warnings:
                continue
            for match in pattern.finditer(clause):
                prefix = _NEG_SCOPE_BREAK.split(clause[: match.start()])[-1][-40:]
                if not _NEG_CLAUSE_RE.search(prefix):
                    warnings.append(message)
                    break
    return warnings


def _simple_lemma(word: str) -> str:
    w = TYPO_MAP.get(word, word)
    if w in LEMMA_EXACT:
        return LEMMA_EXACT[w]
    if len(w) > 5 and w.endswith("ing") and w[:-3] in LEMMA_EXACT:
        return LEMMA_EXACT[w[:-3]]
    if len(w) > 4 and w.endswith("ies"):
        return w[:-3] + "y"
    if len(w) > 4 and w.endswith("es") and not w.endswith(("ses", "xes", "zes")):
        return w[:-1]
    if len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
        return w[:-1]
    return w


def tokenize(text: str) -> tuple[list[str], list[str]]:
    """Return (content_tokens_with_negation, plain_positive_lemmas)."""
    cleaned = text.lower()
    # Apply multi-word typo fixes first.
    for bad, good in (
        ("stomachache", "stomach ache"),
        ("jointpain", "joint pain"),
        ("backpain", "back pain"),
        ("chestpain", "chest pain"),
        ("breathless", "shortness breath"),
        ("throwup", "vomit"),
    ):
        cleaned = cleaned.replace(bad, good)
    # Replace apostrophes inside contractions so "don't" -> "dont".
    cleaned = re.sub(r"([a-z])'([a-z])", r"\1\2", cleaned)
    # Split retaining punctuation markers for negation scope breaks.
    raw_items = re.findall(r"[a-z]+|[,.;!?]", cleaned)

    tokens: list[str] = []
    positive_lemmas: list[str] = []
    neg_scope = 0

    for item in raw_items:
        if item in ",.;!?":
            neg_scope = 0
            continue
        if item in CLAUSE_BREAK_WORDS:
            neg_scope = 0
            continue
        if item in NEGATION_WORDS:
            neg_scope = 3
            continue
        if len(item) < 2:
            continue
        if item in STOPWORDS:
            continue
        mapped = TYPO_MAP.get(item, item)
        for sub in mapped.split():
            if sub in STOPWORDS or len(sub) < 2:
                continue
            lemma = _simple_lemma(sub)
            if neg_scope > 0:
                tokens.append(f"neg_{lemma}")
                neg_scope -= 1
            else:
                tokens.append(lemma)
                positive_lemmas.append(lemma)

    return tokens, positive_lemmas


def extract_features(text: str) -> tuple[Counter[str], list[str]]:
    """Extract word unigrams, bigrams, and compact char_wb 4-grams."""
    tokens, positive_lemmas = tokenize(text)
    feats: Counter[str] = Counter()
    for tok in tokens:
        feats[f"w:{tok}"] += 1
    for i in range(len(tokens) - 1):
        feats[f"b:{tokens[i]}_{tokens[i + 1]}"] += 1
    # Compact char 4-grams over positive lemmas only (adds typo resilience).
    for tok in positive_lemmas:
        padded = f"<{tok}>"
        if len(padded) >= 4:
            for i in range(len(padded) - 3):
                feats[f"c:{padded[i:i + 4]}"] += 1
    return feats, tokens


def _softmax(logits: list[float]) -> list[float]:
    m = max(logits)
    exps = [math.exp(x - m) for x in logits]
    s = sum(exps) or 1.0
    return [e / s for e in exps]


def _round_float(x: float, ndigits: int = 4) -> float:
    return round(float(x), ndigits)


class _Vectorizer:
    """Pure-Python sublinear TF-IDF vectorizer."""

    def __init__(self, vocab: dict[str, int], idf: list[float]) -> None:
        self.vocab = vocab
        self.idf = idf

    @classmethod
    def fit(cls, texts: list[str], min_word_df: int = 2, min_char_df: int = 8) -> "_Vectorizer":
        df: Counter[str] = Counter()
        for t in texts:
            feats, _ = extract_features(t)
            for feat in feats:
                df[feat] += 1

        # Keep word unigrams/bigrams plus the most frequent char 4-grams (typo resilience, compact model).
        word_feats = [f for f, c in df.items() if not f.startswith("c:") and c >= min_word_df]
        char_feats = [
            f for f, c in df.most_common()
            if f.startswith("c:") and c >= min_char_df
        ][:1800]

        vocab: dict[str, int] = {}
        idf: list[float] = []
        n = len(texts)
        for feat in sorted(word_feats + char_feats):
            count = df[feat]
            vocab[feat] = len(vocab)
            idf.append(math.log((1.0 + n) / (1.0 + count)) + 1.0)
        return cls(vocab, idf)

    def transform_one(self, text: str) -> tuple[dict[int, float], int, int]:
        feats, tokens = extract_features(text)
        vec: dict[int, float] = {}
        known_word_tokens = 0
        for feat, tf in feats.items():
            idx = self.vocab.get(feat)
            if idx is not None:
                vec[idx] = (1.0 + math.log(tf)) * self.idf[idx]
                if feat.startswith("w:"):
                    known_word_tokens += 1
        norm = math.sqrt(sum(v * v for v in vec.values()))
        if norm > 0.0:
            inv = 1.0 / norm
            for k in vec:
                vec[k] *= inv
        return vec, known_word_tokens, len(set(tokens))

    def transform(self, texts: list[str]) -> list[dict[int, float]]:
        return [self.transform_one(t)[0] for t in texts]


def _fit_mnb(vecs: list[dict[int, float]], labels: list[int], n_classes: int, n_feats: int, alpha: float = 0.3):
    class_counts = Counter(labels)
    total = len(labels)
    priors = [math.log((class_counts[c] + 1.0) / (total + n_classes)) for c in range(n_classes)]
    feat_sums = [[0.0] * n_feats for _ in range(n_classes)]
    totals = [0.0] * n_classes
    for v, c in zip(vecs, labels):
        fs = feat_sums[c]
        for idx, val in v.items():
            fs[idx] += val
            totals[c] += val
    log_probs: list[list[float]] = []
    for c in range(n_classes):
        denom = totals[c] + alpha * n_feats
        log_probs.append([math.log((feat_sums[c][j] + alpha) / denom) for j in range(n_feats)])
    return priors, log_probs


def _fit_cnb(vecs: list[dict[int, float]], labels: list[int], n_classes: int, n_feats: int, alpha: float = 0.5):
    """Complement Naive Bayes — handles imbalanced classes robustly."""
    total_feat = [0.0] * n_feats
    class_feat = [[0.0] * n_feats for _ in range(n_classes)]
    grand_total = 0.0
    class_totals = [0.0] * n_classes
    for v, c in zip(vecs, labels):
        cf = class_feat[c]
        for idx, val in v.items():
            cf[idx] += val
            total_feat[idx] += val
            class_totals[c] += val
            grand_total += val

    weights: list[list[float]] = []
    for c in range(n_classes):
        denom = (grand_total - class_totals[c]) + alpha * n_feats
        raw = [math.log((total_feat[j] - class_feat[c][j] + alpha) / denom) for j in range(n_feats)]
        # Length-normalized CNB weights (Rennie et al., 2003).
        norm = sum(abs(x) for x in raw) or 1.0
        weights.append([-x / norm for x in raw])
    return weights


def _fit_logreg(
    vecs: list[dict[int, float]],
    labels: list[int],
    n_classes: int,
    n_feats: int,
    epochs: int = 16,
    lr: float = 2.2,
    l2: float = 1e-4,
    seed: int = 42,
):
    """L2-regularized multinomial logistic regression with class-balanced weighting."""
    rng = random.Random(seed)
    n = len(vecs)
    counts = Counter(labels)
    class_weight = [min(2.5, math.sqrt(n / (n_classes * counts[c]))) for c in range(n_classes)]
    # Precompute tuple pairs once per document (much faster than dict.items() per epoch).
    doc_items = [list(v.items()) for v in vecs]

    w = [[0.0] * n_feats for _ in range(n_classes)]
    b = [0.0] * n_classes
    order = list(range(n))
    exp = math.exp

    for epoch in range(epochs):
        rng.shuffle(order)
        step = lr / (1.0 + 0.12 * epoch)
        for i in order:
            items = doc_items[i]
            if not items:
                continue
            y = labels[i]
            scale_step = step * class_weight[y]
            logits = []
            for c in range(n_classes):
                wc = w[c]
                s = b[c]
                for idx, val in items:
                    s += wc[idx] * val
                logits.append(s)
            m = max(logits)
            exps = [exp(x - m) for x in logits]
            inv_sum = 1.0 / (sum(exps) or 1.0)
            for c in range(n_classes):
                prob = exps[c] * inv_sum
                grad = prob - 1.0 if c == y else prob
                if -1e-3 < grad < 1e-3:
                    continue
                sg = scale_step * grad
                b[c] -= sg
                wc = w[c]
                for idx, val in items:
                    wc[idx] -= sg * val
        decay = max(0.92, 1.0 - step * l2 * n * 0.1)
        for c in range(n_classes):
            wc = w[c]
            for j in range(n_feats):
                wc[j] *= decay
    return b, w


def _fit_centroids(vecs: list[dict[int, float]], labels: list[int], n_classes: int, n_feats: int) -> list[dict[int, float]]:
    sums: list[dict[int, float]] = [defaultdict(float) for _ in range(n_classes)]
    counts = Counter(labels)
    for v, c in zip(vecs, labels):
        sc = sums[c]
        for idx, val in v.items():
            sc[idx] += val
    centroids: list[dict[int, float]] = []
    for c in range(n_classes):
        sc = sums[c]
        denom = float(counts[c] or 1)
        averaged = {idx: val / denom for idx, val in sc.items()}
        norm = math.sqrt(sum(val * val for val in averaged.values()))
        if norm > 0:
            inv = 1.0 / norm
            averaged = {idx: val * inv for idx, val in averaged.items()}
        centroids.append(averaged)
    return centroids


def _load_dataset(csv_path: Path = CSV_PATH) -> tuple[list[str], list[str]]:
    texts: list[str] = []
    labels: list[str] = []
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            d = (row.get("Disease name") or "").strip()
            t = (row.get("Text") or "").strip()
            if d and t:
                texts.append(t)
                labels.append(d)
    return texts, labels


def _stratified_folds(labels: list[int], n_splits: int = 5, seed: int = 42) -> list[list[int]]:
    rng = random.Random(seed)
    by_class: dict[int, list[int]] = defaultdict(list)
    for i, y in enumerate(labels):
        by_class[y].append(i)
    folds: list[list[int]] = [[] for _ in range(n_splits)]
    for y in sorted(by_class):
        idxs = by_class[y][:]
        rng.shuffle(idxs)
        for k, idx in enumerate(idxs):
            folds[k % n_splits].append(idx)
    return folds


def _score_ensemble(
    vec: dict[int, float],
    mnb_priors: list[float],
    mnb_log_probs: list[list[float]],
    cnb_weights: list[list[float]],
    lr_b: list[float],
    lr_w: list[list[float]],
    centroids: list[dict[int, float]],
) -> tuple[list[float], float]:
    n_classes = len(mnb_priors)
    # 1) Logistic Regression softmax probabilities (primary discriminative signal)
    lr_logits = [lr_b[c] + sum(lr_w[c][idx] * val for idx, val in vec.items()) for c in range(n_classes)]
    p_lr = _softmax(lr_logits)

    # 2) Multinomial NB softmax probabilities (mild temperature scaling avoids overconfidence)
    mnb_scores = [mnb_priors[c] + sum(mnb_log_probs[c][idx] * val for idx, val in vec.items()) for c in range(n_classes)]
    p_mnb = _softmax([s * 0.6 for s in mnb_scores])

    # 3) Complement NB softmax probabilities (class-balance robustness)
    cnb_scores = [sum(cnb_weights[c][idx] * val for idx, val in vec.items()) for c in range(n_classes)]
    p_cnb = _softmax([s * 18.0 for s in cnb_scores])

    # 4) Class-centroid cosine similarities (for OOD detection + mild blend)
    sims = [sum(centroids[c].get(idx, 0.0) * val for idx, val in vec.items()) for c in range(n_classes)]
    max_sim = max(sims) if sims else 0.0

    # Soft-vote ensemble: balanced blend favoring calibrated logistic regression.
    probs = [
        0.55 * p_lr[c] + 0.25 * p_cnb[c] + 0.20 * p_mnb[c]
        for c in range(n_classes)
    ]
    total = sum(probs) or 1.0
    probs = [p / total for p in probs]
    return probs, max_sim


def _fit_bundle(train_texts: list[str], train_y: list[int], classes: list[str]):
    veczr = _Vectorizer.fit(train_texts)
    vecs = veczr.transform(train_texts)
    n_classes = len(classes)
    n_feats = len(veczr.vocab)
    mnb_priors, mnb_lp = _fit_mnb(vecs, train_y, n_classes, n_feats)
    cnb_w = _fit_cnb(vecs, train_y, n_classes, n_feats)
    lr_b, lr_w = _fit_logreg(vecs, train_y, n_classes, n_feats)
    centroids = _fit_centroids(vecs, train_y, n_classes, n_feats)
    return veczr, mnb_priors, mnb_lp, cnb_w, lr_b, lr_w, centroids


def evaluate_cv(csv_path: Path = CSV_PATH, n_splits: int = 5) -> dict[str, Any]:
    texts, raw_labels = _load_dataset(csv_path)
    classes = sorted(set(raw_labels))
    label_to_id = {c: i for i, c in enumerate(classes)}
    y_all = [label_to_id[c] for c in raw_labels]

    folds = _stratified_folds(y_all, n_splits=n_splits, seed=42)
    correct_ens = correct_lr = correct_cnb = correct_mnb = 0
    top3_correct = 0
    total = 0

    for fold_idx in range(n_splits):
        val_set = set(folds[fold_idx])
        tr_texts = [texts[i] for i in range(len(texts)) if i not in val_set]
        tr_y = [y_all[i] for i in range(len(texts)) if i not in val_set]
        va_texts = [texts[i] for i in folds[fold_idx]]
        va_y = [y_all[i] for i in folds[fold_idx]]

        veczr, mnb_p, mnb_lp, cnb_w, lr_b, lr_w, centroids = _fit_bundle(tr_texts, tr_y, classes)
        for text, truth in zip(va_texts, va_y):
            v, _, _ = veczr.transform_one(text)
            probs, _ = _score_ensemble(v, mnb_p, mnb_lp, cnb_w, lr_b, lr_w, centroids)
            n_c = len(classes)
            lr_pred = max(range(n_c), key=lambda c: lr_b[c] + sum(lr_w[c][idx] * val for idx, val in v.items()))
            mnb_pred = max(range(n_c), key=lambda c: mnb_p[c] + sum(mnb_lp[c][idx] * val for idx, val in v.items()))
            cnb_pred = max(range(n_c), key=lambda c: sum(cnb_w[c][idx] * val for idx, val in v.items()))
            top3 = sorted(range(n_c), key=lambda c: probs[c], reverse=True)[:3]

            correct_ens += int(top3[0] == truth)
            top3_correct += int(truth in top3)
            correct_lr += int(lr_pred == truth)
            correct_mnb += int(mnb_pred == truth)
            correct_cnb += int(cnb_pred == truth)
            total += 1

    return {
        "rows": total,
        "classes": len(classes),
        "cv_folds": n_splits,
        "ensemble_top1": round(correct_ens / total, 4),
        "ensemble_top3": round(top3_correct / total, 4),
        "logreg_top1": round(correct_lr / total, 4),
        "cnb_top1": round(correct_cnb / total, 4),
        "mnb_top1": round(correct_mnb / total, 4),
    }


def _pack_sparse_rows(rows: list[list[float]], precision: int = 4) -> list[list[float]]:
    # Quantized dense float lists compress extraordinarily well with gzip (~4x-6x).
    return [[_round_float(x, precision) for x in r] for r in rows]


def train_and_save(csv_path: Path = CSV_PATH, model_path: Path = MODEL_PATH) -> dict[str, Any]:
    metrics = evaluate_cv(csv_path=csv_path, n_splits=5)
    texts, raw_labels = _load_dataset(csv_path)
    classes = sorted(set(raw_labels))
    label_to_id = {c: i for i, c in enumerate(classes)}
    y_all = [label_to_id[c] for c in raw_labels]

    veczr, mnb_p, mnb_lp, cnb_w, lr_b, lr_w, centroids = _fit_bundle(texts, y_all, classes)

    payload = {
        "version": 1,
        "classes": classes,
        "vocab": veczr.vocab,
        "idf": [_round_float(x, 4) for x in veczr.idf],
        "mnb_priors": [_round_float(x, 4) for x in mnb_p],
        "mnb_log_probs": _pack_sparse_rows(mnb_lp, 3),
        "cnb_weights": _pack_sparse_rows(cnb_w, 4),
        "lr_bias": [_round_float(x, 4) for x in lr_b],
        "lr_weights": _pack_sparse_rows(lr_w, 3),
        "centroids": [
            {str(k): _round_float(v, 4) for k, v in c.items()}
            for c in centroids
        ],
        "metrics": metrics,
    }
    raw_json = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    with gzip.open(model_path, "wb", compresslevel=9) as f:
        f.write(raw_json)

    metrics["model_bytes"] = model_path.stat().st_size
    metrics["vocab_size"] = len(veczr.vocab)
    return metrics


class SymptomClassifier:
    """Lazy-loaded compact diagnosis model."""

    def __init__(self, model_path: Path = MODEL_PATH) -> None:
        self.model_path = model_path
        self._loaded = False
        self.classes: list[str] = []
        self.vectorizer: _Vectorizer | None = None
        self.mnb_priors: list[float] = []
        self.mnb_log_probs: list[list[float]] = []
        self.cnb_weights: list[list[float]] = []
        self.lr_bias: list[float] = []
        self.lr_weights: list[list[float]] = []
        self.centroids: list[dict[int, float]] = []
        self.metrics: dict[str, Any] = {}

    def ensure_loaded(self) -> None:
        if self._loaded:
            return
        if not self.model_path.exists():
            train_and_save(csv_path=CSV_PATH, model_path=self.model_path)
        with gzip.open(self.model_path, "rb") as f:
            data = json.loads(f.read().decode("utf-8"))
        self.classes = data["classes"]
        self.vectorizer = _Vectorizer(data["vocab"], data["idf"])
        self.mnb_priors = data["mnb_priors"]
        self.mnb_log_probs = data["mnb_log_probs"]
        self.cnb_weights = data["cnb_weights"]
        self.lr_bias = data["lr_bias"]
        self.lr_weights = data["lr_weights"]
        self.centroids = [{int(k): v for k, v in c.items()} for c in data["centroids"]]
        self.metrics = data.get("metrics", {})
        self._loaded = True

    def diagnose(self, input_symptoms: str) -> dict[str, Any]:
        text = (input_symptoms or "").strip()
        red_flags = detect_red_flags(text)
        if not text:
            return {
                "disease": "Unknown",
                "confidence": 0.0,
                "top_predictions": [],
                "is_unknown": True,
                "message": "Please describe your symptoms (for example: 'high fever, chills, headache, and pain behind the eyes').",
                "overview": "",
                "red_flags": red_flags,
                "disclaimer": DISCLAIMER,
            }

        self.ensure_loaded()
        assert self.vectorizer is not None
        vec, known_word_count, total_word_count = self.vectorizer.transform_one(text)

        # Reject empty/stopword-only, gibberish, or completely off-topic input.
        if total_word_count == 0 or known_word_count == 0 or not vec or not _MEDICAL_ANCHOR.search(text):
            return {
                "disease": "Unknown",
                "confidence": 0.0,
                "top_predictions": [],
                "is_unknown": True,
                "message": (
                    "I couldn't recognize specific medical symptoms in that message. "
                    "Try describing what you're feeling (e.g., rash, fever, cough, headache, stomach pain, duration)."
                ),
                "overview": "",
                "red_flags": red_flags,
                "disclaimer": DISCLAIMER,
            }

        probs, max_sim = _score_ensemble(
            vec,
            self.mnb_priors,
            self.mnb_log_probs,
            self.cnb_weights,
            self.lr_bias,
            self.lr_weights,
            self.centroids,
        )
        ranked = sorted(range(len(self.classes)), key=lambda c: probs[c], reverse=True)
        top_idx = ranked[0]
        top_prob = probs[top_idx]
        known_ratio = known_word_count / max(1, total_word_count)

        # Calibrated uncertainty gate prevents forcing nonsense into a random disease.
        is_unknown = (
            (top_prob < 0.14)
            or (max_sim < 0.11 and top_prob < 0.28)
            or (known_ratio < 0.34 and max_sim < 0.16)
        )

        top_predictions = [
            {
                "disease": self.classes[idx],
                "probability": round(probs[idx] * 100.0, 1),
                "overview": DISEASE_INFO.get(self.classes[idx], ""),
            }
            for idx in ranked[:3]
        ]

        if is_unknown:
            return {
                "disease": "Unknown",
                "confidence": round(top_prob * 100.0, 1),
                "top_predictions": top_predictions,
                "is_unknown": True,
                "message": (
                    "These symptoms aren't specific enough for a reliable match yet. "
                    "Please share a few more details—such as location, duration, fever, pain, rash, or other symptoms."
                ),
                "overview": "",
                "red_flags": red_flags,
                "disclaimer": DISCLAIMER,
            }

        best_disease = self.classes[top_idx]
        return {
            "disease": best_disease,
            "confidence": round(top_prob * 100.0, 1),
            "top_predictions": top_predictions,
            "is_unknown": False,
            "message": f"Top match: {best_disease} (match score {round(top_prob * 100.0, 1)} of 100, not a probability).",
            "overview": DISEASE_INFO.get(best_disease, ""),
            "red_flags": red_flags,
            "disclaimer": DISCLAIMER,
        }


_DEFAULT_CLASSIFIER = SymptomClassifier()


def get_classifier() -> SymptomClassifier:
    return _DEFAULT_CLASSIFIER


def diagnose(input_symptoms: str) -> dict[str, Any]:
    return _DEFAULT_CLASSIFIER.diagnose(input_symptoms)


def predict_disease(input_symptoms: str) -> str:
    """Backward-compatible helper returning a formatted string diagnosis."""
    result = diagnose(input_symptoms)
    if result["is_unknown"]:
        return "Unknown"
    return result["disease"]


def list_diseases() -> list[str]:
    _DEFAULT_CLASSIFIER.ensure_loaded()
    return list(_DEFAULT_CLASSIFIER.classes)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train or query the Sanjeevani diagnosis model.")
    parser.add_argument("--train", action="store_true", help="Run 5-fold CV and rebuild model.json.gz")
    parser.add_argument("--predict", type=str, help="Predict disease for a symptom description")
    args = parser.parse_args()

    if args.train:
        metrics = train_and_save()
        print(json.dumps(metrics, indent=2))
    elif args.predict:
        print(json.dumps(diagnose(args.predict), indent=2))
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
