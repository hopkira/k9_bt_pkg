"""Offline tests for spoken shutdown authorisation phrase."""

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from k9_bt_pkg.shutdown_auth import (  # noqa: E402
    is_shutdown_authorisation,
    normalise_authorisation_text,
)


class ShutdownAuthTest(unittest.TestCase):
    def test_accepts_exact_phrase_case_and_punctuation(self):
        for phrase in (
            'Sierra Uniform Delta Oscar seven hundred',
            'Sierra Uniform Delta Oscar seven hundred.',
            'sierra, uniform, delta, oscar, seven hundred!',
            'Sierra Uniform Delta Oscar 700',
            '  SIERRA   UNIFORM DELTA OSCAR SEVEN HUNDRED  ',
        ):
            with self.subTest(phrase=phrase):
                self.assertTrue(is_shutdown_authorisation(phrase))
        self.assertEqual(
            normalise_authorisation_text('Sierra Uniform Delta Oscar 700'),
            'sierra uniform delta oscar seven hundred',
        )

    def test_rejects_wrong_or_incomplete_phrases(self):
        for phrase in (
            '',
            'sierra uniform delta oscar',
            'sierra uniform delta oscar seven',
            'sierra uniform delta oscar seven hundred now',
            'sierra uniform delta oscar seven one hundred',
            'uniform delta oscar seven hundred',
            'sierra uniform delta oscar 7000',
            'anything else',
        ):
            with self.subTest(phrase=phrase):
                self.assertFalse(is_shutdown_authorisation(phrase))


if __name__ == '__main__':
    unittest.main()
