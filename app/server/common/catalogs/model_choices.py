# Copyright © 2023–2025 Thomas Virdis
# Licensed under the GNU General Public License, version 3 or later.

from __future__ import annotations


from common.utils.catalog_loader import CatalogLoader


###############################################################################
def get_text_extraction_model_choices() -> list[str]:
    return CatalogLoader.get_string_list(
        "llm_models.json", "text_extraction_model_choices"
    )


###############################################################################
def get_clinical_model_choices() -> list[str]:
    return CatalogLoader.get_string_list("llm_models.json", "clinical_model_choices")


