# Copyright © 2023–2025 Thomas Virdis
# Licensed under the GNU General Public License, version 3 or later.

from __future__ import annotations

import json
import re
from typing import Any, Generic, TypeVar

from pydantic import BaseModel

from common.prompts.structured_output import build_schema_format_instructions

T = TypeVar("T", bound=BaseModel)


###############################################################################
class StructuredOutputParser(Generic[T]):

    # -------------------------------------------------------------------------
    def __init__(self, *, schema: type[T]) -> None:
        self.schema = schema

    # -------------------------------------------------------------------------
    def get_format_instructions(self) -> str:
        schema_json = json.dumps(
            self.schema.model_json_schema(),
            separators=(",", ":"),
            ensure_ascii=True,
        )
        return build_schema_format_instructions(schema_json=schema_json)

    # -------------------------------------------------------------------------
    def parse(self, text: str) -> T:
        payload = parse_json_object_strict(text)
        return self.schema.model_validate(payload)


###############################################################################
def parse_json_object_strict(raw: str) -> dict[str, Any]:
    text = (raw or "").strip()
    if not text:
        raise ValueError("empty_input")
    if text.startswith("```"):
        stripped = re.sub(r"^```(?:json)?\s*", "", text, count=1, flags=re.IGNORECASE)
        stripped = re.sub(r"\s*```$", "", stripped, count=1)
        text = stripped.strip()
    decoder = json.JSONDecoder()
    try:
        parsed, end_index = decoder.raw_decode(text)
    except json.JSONDecodeError as exc:
        raise ValueError("invalid_json_object") from exc
    if not isinstance(parsed, dict):
        raise ValueError("top_level_object_required")
    prefix = text[: text.find("{")].strip()
    if prefix:
        raise ValueError("leading_prose_not_allowed")
    trailing = text[end_index:].strip()
    if trailing:
        raise ValueError("trailing_prose_not_allowed")
    return parsed


