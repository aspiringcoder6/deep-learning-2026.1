from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from essay_scoring.experimental.reading import assigned_reading
from essay_scoring.prompts import SOURCE_URL


class ReviewReadingTests(unittest.TestCase):
    def test_matching_uses_the_assigned_reading_and_exact_offsets(self):
        reading = "🔥 A cyclist crossed the desert. The broken pump offered salty water."
        essay = "👋 The broken pump offered salty water. The cyclist crossed the desert."
        with TemporaryDirectory() as folder:
            path = Path(folder)
            (path / "Prompt-3.txt").write_text(reading, encoding="utf-8")
            (path / "Prompt-4.txt").write_text(essay, encoding="utf-8")
            result = assigned_reading(path, 3, essay)

        self.assertEqual(result["text"], reading)
        self.assertEqual(result["source_url"], SOURCE_URL)
        self.assertIn(
            ("👋 The broken pump offered salty water.", "The broken pump offered salty water."),
            {(essay[slice(*item["essay_span"])], reading[slice(*item["source_span"])])
             for item in result["matches"]},
        )

    def test_missing_reading_and_unrelated_essay_have_no_matches(self):
        with TemporaryDirectory() as folder:
            path = Path(folder)
            missing = assigned_reading(path, 3)
            self.assertIsNone(missing["text"])
            self.assertEqual(missing["matches"], [])
            (path / "Prompt-3.txt").write_text("The cyclist crossed the desert.", encoding="utf-8")
            unrelated = assigned_reading(path, 3, "Marzipan marmots nurture orchids.")
            self.assertEqual(unrelated["matches"], [])
            with self.assertRaises(ValueError):
                assigned_reading(path, 7)
