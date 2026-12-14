# Copyright © 2023–2025 Thomas Virdis
# Licensed under the GNU General Public License, version 3 or later.

from __future__ import annotations

from dataclasses import dataclass


###############################################################################
@dataclass(frozen=True)
class TextNormalizationSnapshot:
    matching_stopwords: frozenset[str]
    clinical_generic_terms: frozenset[str]
    formulation_stopwords: frozenset[str]
    manufacturer_tokens: frozenset[str]
    manufacturer_suffixes: tuple[str, ...]
    trailing_temporal_tokens: frozenset[str]
    noisy_phrases: frozenset[str]
    drug_non_mentions: frozenset[str]


###############################################################################
def empty_text_normalization_snapshot() -> TextNormalizationSnapshot:
    return TextNormalizationSnapshot(
        matching_stopwords=frozenset(),
        clinical_generic_terms=frozenset(),
        formulation_stopwords=frozenset(),
        manufacturer_tokens=frozenset(),
        manufacturer_suffixes=(),
        trailing_temporal_tokens=frozenset(),
        noisy_phrases=frozenset(),
        drug_non_mentions=frozenset(),
    )
