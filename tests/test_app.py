"""Unit and integration tests for the Sanjeevani web app."""

from __future__ import annotations

import csv
import json
import sys
import threading
import unittest
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app import create_server  # noqa: E402
from conversation import HealthChatBot, MAX_HISTORY_TURNS  # noqa: E402
from diagnosis import CSV_PATH, MODEL_PATH, detect_red_flags, diagnose, tokenize  # noqa: E402


class TestDatasetIntegrity(unittest.TestCase):
    def test_csv_clean_and_deduplicated(self) -> None:
        with CSV_PATH.open("r", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        self.assertGreater(len(rows), 1000)
        seen = set()
        labels = Counter()
        for row in rows:
            d = row["Disease name"].strip()
            t = row["Text"].strip()
            self.assertTrue(d and t)
            labels[d] += 1
            key = (d, t.lower())
            self.assertNotIn(key, seen, f"Duplicate row found: {d} / {t[:50]}")
            seen.add(key)
        self.assertEqual(len(labels), 34)
        self.assertGreaterEqual(min(labels.values()), 5)

    def test_compact_model_size(self) -> None:
        self.assertTrue(MODEL_PATH.exists())
        self.assertLess(MODEL_PATH.stat().st_size, 5 * 1024 * 1024)


class TestDiagnosisEngine(unittest.TestCase):
    def test_negation_preserved(self) -> None:
        toks, pos = tokenize("I do not have fever or rash")
        self.assertIn("neg_fever", toks)
        self.assertIn("neg_rash", toks)
        self.assertNotIn("fever", pos)

    def test_empty_and_gibberish_return_unknown(self) -> None:
        self.assertTrue(diagnose("")["is_unknown"])
        self.assertTrue(diagnose("   ")["is_unknown"])
        self.assertTrue(diagnose("asdfghjkl qwertz 12345")["is_unknown"])
        self.assertTrue(diagnose("I the and is of")["is_unknown"])

    def test_known_symptom_predictions(self) -> None:
        cases = [
            (
                "I have burning urination, frequent urges to urinate at night, and cloudy foul smelling urine with blood",
                "Urinary Tract Infection",
            ),
            (
                "My skin has silver scaly patches on elbows and knees, peeling skin, and small dents in my nails",
                "Psoriasis",
            ),
            (
                "My calves have prominent swollen veins protruding from my skin and cramp when I stand or walk",
                "Varicose Veins",
            ),
            (
                "I have yellow skin, dark urine, intense itching, vomiting, weight loss, and abdominal pain",
                "Jaundice",
            ),
        ]
        for text, expected in cases:
            result = diagnose(text)
            self.assertFalse(result["is_unknown"], msg=f"Unexpected Unknown for: {text}")
            self.assertEqual(result["disease"], expected, msg=f"Got {result['top_predictions']}")
            self.assertIn("disclaimer", result)

    def test_red_flags_and_negation(self) -> None:
        self.assertTrue(detect_red_flags("chest pain radiating to my jaw and left arm"))
        self.assertTrue(detect_red_flags("my throat feels tight and I have trouble breathing"))
        self.assertTrue(detect_red_flags("I am vomiting blood and have dark tarry stools"))
        self.assertEqual(detect_red_flags("I have no chest pain and no trouble breathing"), [])

    def test_red_flag_phrasings(self) -> None:
        for text in (
            "I have crushing chest pain",
            "my left arm and chest hurt",
            "I have no fever, and I can't breathe",
            "I don't have a cough and I can't breathe",
            "My lips are swelling and I am wheezing",
            "sudden weakness on one side and slurred speech",
            "I am throwing up blood",
            "I want to vomit and there is blood",
            "my stool is black",
            "worst headache of my life with stiff neck",
            "I fainted",
        ):
            self.assertTrue(detect_red_flags(text), msg=text)
        for text in (
            "I don't have any trouble breathing",
            "no chest pain",
            "I have not fainted",
            "my stool is not black",
            "itchy red patches on my elbows",
        ):
            self.assertEqual(detect_red_flags(text), [], msg=text)

    def test_off_topic_returns_unknown(self) -> None:
        for text in ("my car engine is making a burning smell", "my phone screen has a crack"):
            self.assertTrue(diagnose(text)["is_unknown"], msg=text)


class TestConversationEngine(unittest.TestCase):
    def test_intents_and_history_bound(self) -> None:
        bot = HealthChatBot()
        self.assertIn("Sanjeevani", bot.reply("hello", "t1")["reply"])
        self.assertIn("Shyamal", bot.reply("who built you?", "t1")["reply"])
        self.assertIn("Migraine", bot.reply("what is migraine?", "t1")["reply"])
        self.assertTrue(bot.reply("bye", "t1")["ended"])

        # Stress test: 60 turns must never raise (unlike old DialoGPT max_length=1000 crash).
        for i in range(60):
            r = bot.reply(f"I have mild itching and red bumps turn {i}", "stress")
            self.assertTrue(r["reply"])
        self.assertLessEqual(len(bot._sessions["stress"]["history"]), MAX_HISTORY_TURNS * 2)

        bot.reset("stress")
        self.assertNotIn("stress", bot._sessions)


class TestWebAPI(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.server = create_server("127.0.0.1", 0)
        cls.port = cls.server.server_address[1]
        cls.base = f"http://127.0.0.1:{cls.port}"
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=5)

    def _post(self, path: str, payload: dict) -> tuple[int, dict]:
        req = urllib.request.Request(
            f"{self.base}{path}",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))

    def test_pages_and_endpoints(self) -> None:
        with urllib.request.urlopen(f"{self.base}/", timeout=10) as resp:
            self.assertEqual(resp.status, 200)
            self.assertIn(b"Sanjeevani", resp.read())

        with urllib.request.urlopen(f"{self.base}/api/health", timeout=10) as resp:
            health = json.loads(resp.read().decode("utf-8"))
            self.assertEqual(health["status"], "ok")
            self.assertEqual(health["diseases_count"], 34)

        status, chat = self._post("/api/chat", {"message": "hello", "session_id": "webtest"})
        self.assertEqual(status, 200)
        self.assertIn("reply", chat)

        status, diag = self._post(
            "/api/diagnose",
            {"symptoms": "high fever chills sweating headache muscle pain nausea"},
        )
        self.assertEqual(status, 200)
        self.assertIn("top_predictions", diag)
        self.assertFalse(diag["is_unknown"])

        status, reset = self._post("/api/reset", {"session_id": "webtest"})
        self.assertEqual(status, 200)
        self.assertEqual(reset["status"], "reset")

        # Static path traversal must be rejected.
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            urllib.request.urlopen(f"{self.base}/../diagnosis.py", timeout=10)
        self.assertIn(ctx.exception.code, (403, 404))


if __name__ == "__main__":
    unittest.main()
