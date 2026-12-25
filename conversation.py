"""Lightweight multi-turn health-assistant chatbot (0 MB local footprint).

Runs 100% offline by default using intent detection, disease Q&A, bounded
conversation memory, red-flag safety checks, and seamless handoff to
diagnosis.diagnose(). Optionally calls an external LLM API when
GEMINI_API_KEY or OPENAI_API_KEY is set in the environment.
"""

from __future__ import annotations

import json
import os
import random
import re
import threading
import urllib.error
import urllib.request
from typing import Any

from diagnosis import DISEASE_INFO, DISCLAIMER, detect_red_flags, diagnose

MAX_HISTORY_TURNS = 20

SYSTEM_PROMPT = (
    "You are Sanjeevani, a calm, empathetic medical-information assistant built by Shyamal. "
    "Provide clear, evidence-based health education, ask helpful follow-up questions about "
    "symptoms (duration, severity, location), flag emergency symptoms immediately (chest pain "
    "radiating to arm/jaw, breathing difficulty, throat swelling, vomiting blood, sudden vision "
    "loss), and always remind users that you are not a substitute for a qualified doctor. "
    "Keep responses concise and easy to read."
)

# Symptom indicator keywords used to detect when a chat message should trigger screening.
_SYMPTOM_HINTS = re.compile(
    r"\b(?:fever|cough|rash|itch\w*|pain\w*|ache\w*|headache|migraine|vomit\w*|nause\w*|"
    r"diarrh\w*|constipat\w*|dizz\w*|fatigue|tired|exhaust\w*|weak\w*|chill\w*|shiver\w*|"
    r"sweat\w*|sneez\w*|runny|congest\w*|phlegm|mucus|sore\s+throat|wheez\w*|breath\w*|"
    r"blister\w*|bump\w*|pimple\w*|acne|blackhead\w*|scar\w*|peel\w*|flak\w*|scaly|"
    r"swell\w*|swollen|bruis\w*|cramp\w*|vein\w*|yellow|jaundice|dark\s+urine|blood\w*|"
    r"pee\w*|urinat\w*|heartburn|acid\s+reflux|indigestion|bloat\w*|belch\w*|burp\w*|"
    r"stiff|numb\w*|tingl\w*|tremor\w*|palpitat\w*|blur\w*\s+vision|thirst\w*|hungry|"
    r"white\s+patch\w*|pale\s+patch\w*|welt\w*|hive\w*|ring-?shaped|ooz\w*|crust\w*|"
    r"dandruff|hair\s+loss|lymph\s+node\w*|weight\s+loss|weight\s+gain)\b",
    re.I,
)

_GREETINGS = (
    "Hi! I'm Sanjeevani, your medical assistant. Tell me how you're feeling, ask about a condition, or switch to Diagnosis for symptom screening.",
    "Hello! Good to meet you. I'm Sanjeevani—feel free to chat about your symptoms or ask about any of the 34 supported conditions.",
    "Hey there! I'm Sanjeevani. How can I help you today?",
)

_FAREWELLS = (
    "Take care of yourself! If symptoms worsen or persist, please consult a doctor. Bye!",
    "Wishing you good health! Feel free to come back anytime.",
)

_THANKS = (
    "You're welcome! Let me know if you have any other symptoms or questions.",
    "Happy to help! Take care and reach out anytime.",
)

# Short aliases so users can ask about parenthetical or abbreviated diseases naturally.
_DISEASE_ALIASES: dict[str, str] = {
    "gerd": "Gastroesophageal Reflux Disease",
    "acid reflux": "Gastroesophageal Reflux Disease",
    "uti": "Urinary Tract Infection",
    "hives": "Hives (Urticaria)",
    "urticaria": "Hives (Urticaria)",
    "ringworm": "Ringworm (Tinea Corporis)",
    "tinea corporis": "Ringworm (Tinea Corporis)",
    "athlete's foot": "Athlete's Foot (Tinea Pedis)",
    "athletes foot": "Athlete's Foot (Tinea Pedis)",
    "tinea pedis": "Athlete's Foot (Tinea Pedis)",
    "shingles": "Shingles (Herpes Zoster)",
    "herpes zoster": "Shingles (Herpes Zoster)",
    "asthma": "Bronchial Asthma",
    "piles": "Dimorphic Hemorrhoids",
    "hemorrhoids": "Dimorphic Hemorrhoids",
    "ulcer": "Peptic Ulcer Disease",
    "peptic ulcer": "Peptic Ulcer Disease",
    "high blood pressure": "Hypertension",
    "cold": "Common Cold",
    "chickenpox": "Chicken Pox",
    "spondylosis": "Cervical Spondylosis",
    "high sugar": "Diabetes",
    "blood sugar": "Diabetes",
    "skin allergy": "Contact Dermatitis",
}


def _find_mentioned_disease(low: str) -> str | None:
    # Check exact full disease names first (longest first to prevent substring shadowing).
    for disease in sorted(DISEASE_INFO, key=len, reverse=True):
        if disease.lower() in low:
            return disease
    for alias, disease in sorted(_DISEASE_ALIASES.items(), key=lambda kv: len(kv[0]), reverse=True):
        if re.search(rf"\b{re.escape(alias)}\b", low):
            return disease
    return None


def _active_llm_provider() -> str:
    if os.environ.get("GEMINI_API_KEY"):
        return "gemini"
    if os.environ.get("OPENAI_API_KEY"):
        return "openai"
    return "offline"


def _call_gemini(history: list[dict[str, str]]) -> str | None:
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        return None
    model = os.environ.get("GEMINI_MODEL", "gemini-3.6-flash").strip()
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    contents = [
        {
            "role": "user" if msg["role"] == "user" else "model",
            "parts": [{"text": msg["content"]}],
        }
        for msg in history[-MAX_HISTORY_TURNS:]
    ]
    payload = {
        "systemInstruction": {"parts": [{"text": SYSTEM_PROMPT}]},
        "contents": contents,
        "generationConfig": {"temperature": 0.4, "maxOutputTokens": 2048},
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "x-goog-api-key": api_key,
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        return body["candidates"][0]["content"]["parts"][0]["text"].strip()
    except (urllib.error.URLError, KeyError, IndexError, ValueError, TimeoutError):
        return None


def _call_openai_compatible(history: list[dict[str, str]]) -> str | None:
    api_key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not api_key:
        return None
    base_url = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
    model = os.environ.get("OPENAI_MODEL", "gpt-4o-mini").strip()
    messages = [{"role": "system", "content": SYSTEM_PROMPT}] + history[-MAX_HISTORY_TURNS:]
    payload = {
        "model": model,
        "messages": messages,
        "temperature": 0.4,
        "max_tokens": 400,
    }
    req = urllib.request.Request(
        f"{base_url}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        return body["choices"][0]["message"]["content"].strip()
    except (urllib.error.URLError, KeyError, IndexError, ValueError, TimeoutError):
        return None


class HealthChatBot:
    """Thread-safe multi-turn assistant with bounded history and zero heavy models."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._sessions: dict[str, dict[str, Any]] = {}
        self._rng = random.Random()

    def _get_session(self, session_id: str) -> dict[str, Any]:
        sid = (session_id or "default")[:64]
        if sid not in self._sessions:
            self._sessions[sid] = {"history": [], "last_disease": None}
        return self._sessions[sid]

    def reset(self, session_id: str = "default") -> None:
        with self._lock:
            self._sessions.pop((session_id or "default")[:64], None)

    @property
    def provider(self) -> str:
        return _active_llm_provider()

    def reply(self, user_input: str, session_id: str = "default") -> dict[str, Any]:
        text = (user_input or "").strip()
        if not text:
            return {
                "reply": "Please type a message or describe any symptoms you're experiencing.",
                "provider": self.provider,
                "red_flags": [],
                "diagnosis": None,
                "ended": False,
            }

        red_flags = detect_red_flags(text)
        active_provider = self.provider

        with self._lock:
            session = self._get_session(session_id)
            history: list[dict[str, str]] = session["history"]
            history.append({"role": "user", "content": text})
            if len(history) > MAX_HISTORY_TURNS * 2:
                del history[:-MAX_HISTORY_TURNS * 2]
            history_snapshot = list(history)

        llm_reply = None
        if active_provider == "gemini":
            llm_reply = _call_gemini(history_snapshot)
        elif active_provider == "openai":
            llm_reply = _call_openai_compatible(history_snapshot)

        with self._lock:
            session = self._get_session(session_id)
            if llm_reply:
                response_data = {
                    "reply": llm_reply,
                    "provider": active_provider,
                    "red_flags": red_flags,
                    "diagnosis": None,
                    "ended": False,
                }
            else:
                response_data = self._offline_reply(text, session, red_flags)
                response_data["provider"] = "offline"

            history = session["history"]
            history.append({"role": "assistant", "content": response_data["reply"]})
            if len(history) > MAX_HISTORY_TURNS * 2:
                del history[:-MAX_HISTORY_TURNS * 2]
            return response_data

    def _offline_reply(
        self, text: str, session: dict[str, Any], red_flags: list[str]
    ) -> dict[str, Any]:
        low = text.lower().strip()
        clean = re.sub(r"[^a-z0-9\s'-]", " ", low)
        clean = re.sub(r"\s+", " ", clean).strip()

        # 1) Farewell intent
        if re.fullmatch(r"(?:bye|goodbye|quit|exit|see ya|see you|good night)", clean):
            return {
                "reply": self._rng.choice(_FAREWELLS),
                "red_flags": red_flags,
                "diagnosis": None,
                "ended": True,
            }

        # 2) Pure greeting intent
        if re.fullmatch(r"(?:hi|hay|hey|hello|heya|namaste|good morning|good afternoon|good evening)(?: sanjeevani)?", clean):
            return {
                "reply": self._rng.choice(_GREETINGS),
                "red_flags": red_flags,
                "diagnosis": None,
                "ended": False,
            }

        # 3) How are you / small talk
        if re.search(r"\b(?:how are you|how r u|how's it going|what's up|whats up)\b", low) and not _SYMPTOM_HINTS.search(low):
            return {
                "reply": "I'm doing well and ready to help! How are you feeling today? You can describe any symptoms or ask about a condition.",
                "red_flags": red_flags,
                "diagnosis": None,
                "ended": False,
            }

        # 4) Thanks
        if re.search(r"\b(?:thank you|thanks|thx|appreciate it)\b", low) and not _SYMPTOM_HINTS.search(low):
            return {
                "reply": self._rng.choice(_THANKS),
                "red_flags": red_flags,
                "diagnosis": None,
                "ended": False,
            }

        # 5) Identity / creator
        if re.search(r"\b(?:who are you|who made you|who built you|what is your name|your name)\b", low):
            return {
                "reply": "I'm Sanjeevani, a lightweight medical assistant built by Shyamal. I can chat offline about common health questions, explain 34 conditions, and screen symptom descriptions.",
                "red_flags": red_flags,
                "diagnosis": None,
                "ended": False,
            }

        # 6) Help / capabilities
        if re.search(r"\b(?:help|what can you do|how do i use|commands|features|list diseases|supported diseases)\b", low):
            return {
                "reply": (
                    "Here's what I can do:\n"
                    "- Screen symptom descriptions right here in chat or in the Diagnosis tab\n"
                    "- Explain any of the 34 covered conditions (try: 'Tell me about dengue')\n"
                    "- Highlight emergency red-flag symptoms\n"
                    "Tip: Include location, severity, and duration when describing symptoms."
                ),
                "red_flags": red_flags,
                "diagnosis": None,
                "ended": False,
            }

        # 7) Explicit question about a named disease ("what is psoriasis", "tell me about migraine")
        mentioned = _find_mentioned_disease(low)
        symptom_matches = _SYMPTOM_HINTS.findall(low)
        if mentioned and re.search(r"\b(?:what is|tell me about|explain|info|information|about)\b", low):
            session["last_disease"] = mentioned
            return {
                "reply": f"{mentioned}: {DISEASE_INFO[mentioned]}\n\n{DISCLAIMER}",
                "red_flags": red_flags,
                "diagnosis": None,
                "ended": False,
            }

        # 8) Follow-up referencing last disease discussed
        if session.get("last_disease") and re.search(r"\b(?:tell me more|more info|what should i do|next step|details)\b", low):
            last = session["last_disease"]
            return {
                "reply": (
                    f"Regarding {last}: {DISEASE_INFO.get(last, '')}\n"
                    "If your symptoms are getting worse, lasting more than a few days, or interfering with daily life, please schedule a visit with a doctor."
                ),
                "red_flags": red_flags,
                "diagnosis": None,
                "ended": False,
            }

        # 9) Symptom description -> run integrated classifier directly!
        if symptom_matches or (len(clean.split()) >= 4 and not mentioned):
            result = diagnose(text)
            if not result["is_unknown"]:
                session["last_disease"] = result["disease"]
                alts = [
                    f"{p['disease']} (score {p['probability']})"
                    for p in result["top_predictions"][1:]
                    if p["probability"] >= 8.0
                ]
                reply_lines = [
                    f"Based on what you shared, my top screening match is **{result['disease']}** (match score {result['confidence']} of 100, not a probability).",
                ]
                if result["overview"]:
                    reply_lines.append(result["overview"])
                if alts:
                    reply_lines.append("Other possibilities to keep in mind: " + ", ".join(alts) + ".")
                reply_lines.append(
                    "Adding duration, severity, or any additional symptoms helps narrow this down. "
                    "You can also use the Diagnosis tab for the full breakdown."
                )
                return {
                    "reply": "\n\n".join(reply_lines),
                    "red_flags": red_flags,
                    "diagnosis": result,
                    "ended": False,
                }
            if symptom_matches:
                return {
                    "reply": (
                        "I noticed you mentioned some symptoms, but I need a little more detail to narrow things down. "
                        "Could you share how long this has lasted, where it's located, and any other symptoms (like fever, pain, rash, or fatigue)?"
                    ),
                    "red_flags": red_flags,
                    "diagnosis": None,
                    "ended": False,
                }

        # 10) Bare mention of a known disease
        if mentioned:
            session["last_disease"] = mentioned
            return {
                "reply": f"{mentioned}: {DISEASE_INFO[mentioned]}\n\nIf you're experiencing symptoms, describe them and I can run a quick screening.",
                "red_flags": red_flags,
                "diagnosis": None,
                "ended": False,
            }

        # 11) General fallback
        return {
            "reply": (
                "I'm running in lightweight offline mode, so I'm best at symptom screening and explaining common conditions. "
                "Try describing your symptoms (for example: 'itchy red scaly patches on elbows and knees') "
                "or ask 'What is migraine?'."
            ),
            "red_flags": red_flags,
            "diagnosis": None,
            "ended": False,
        }

    # Convenience alias matching original API shape.
    def generate_response(self, user_input: str, session_id: str = "default") -> str:
        return self.reply(user_input, session_id=session_id)["reply"]


bot = HealthChatBot
