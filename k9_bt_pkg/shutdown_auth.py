"""Spoken shutdown authorisation phrase validation."""

from __future__ import annotations

import re


AUTHORISATION_PHRASE = 'sierra uniform delta oscar seven hundred'
AUTHORISATION_TOKENS = tuple(AUTHORISATION_PHRASE.split())


def normalise_authorisation_text(text: str) -> str:
    value = str(text or '').lower().replace('’', "'")
    value = re.sub(r'[^a-z0-9\s]', ' ', value)
    tokens = value.split()
    expanded = []
    for token in tokens:
        if token == '700':
            expanded.extend(('seven', 'hundred'))
        else:
            expanded.append(token)
    return ' '.join(expanded)


def is_shutdown_authorisation(text: str) -> bool:
    return normalise_authorisation_text(text) == AUTHORISATION_PHRASE
