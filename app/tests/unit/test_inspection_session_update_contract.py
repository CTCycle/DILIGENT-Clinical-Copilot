# Copyright © 2023–2025 Thomas Virdis
# Licensed under the GNU General Public License, version 3 or later.

from __future__ import annotations

from services.inspection.service import DataInspectionService


###############################################################################
class FakeSerializer:

    # -------------------------------------------------------------------------
    def __init__(self) -> None:
        self.metadata_calls: list[dict[str, object]] = []

    # -------------------------------------------------------------------------
    def get_session_detail(self, session_id: int) -> dict[str, object]:
        return {"session_id": session_id, "path": "clinical"}

    # -------------------------------------------------------------------------
    def list_manual_report_edits(self, session_id: int) -> list[dict[str, object]]:
        _ = session_id
        return []

    # -------------------------------------------------------------------------
    def update_session_metadata(
        self,
        session_id: int,
        *,
        metadata: dict[str, object] | None,
    ) -> dict[str, object]:
        self.metadata_calls.append({"session_id": session_id, "metadata": metadata})
        return self.get_session_detail(session_id)


###############################################################################
def test_update_session_updates_metadata_only() -> None:
    serializer = FakeSerializer()
    service = DataInspectionService(
        clinical_session_repository=serializer,
        drug_catalog_repository=serializer,
        knowledge_repository=serializer,
        session_timeline_repository=serializer,
        session_revision_repository=serializer,
        timeline_extractor=object(),
        jobs=object(),  # type: ignore[arg-type]
    )

    payload = service.update_session(7, metadata={"source": "manual"})

    assert payload == {
        "session_id": 7,
        "path": "clinical",
        "manual_edit_history": [],
    }
    assert serializer.metadata_calls == [
        {"session_id": 7, "metadata": {"source": "manual"}}
    ]
