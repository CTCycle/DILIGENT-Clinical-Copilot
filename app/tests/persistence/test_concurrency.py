# Copyright © 2023–2025 Thomas Virdis
# Licensed under the GNU General Public License, version 3 or later.

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

from repository_fixtures import build_repository_graph


###############################################################################
def test_concurrent_session_writes_remain_isolated(persistence_engine) -> None:  # type: ignore[no-untyped-def]
    def save(index: int) -> int:
        repository = build_repository_graph(
            engine=persistence_engine
        ).clinical_session_repository
        session_id = repository.save_clinical_session(
            {"patient_name": f"Concurrent Patient {index}"}
        )
        assert session_id is not None
        return int(session_id)

    with ThreadPoolExecutor(max_workers=4) as executor:
        session_ids = list(executor.map(save, range(4)))

    repository = build_repository_graph(
        engine=persistence_engine
    ).clinical_session_repository
    items, total = repository.list_sessions(
        search="Concurrent Patient",
        offset=0,
        limit=10,
    )
    assert total == 4
    assert {item["session_id"] for item in items} == set(session_ids)


###############################################################################
def test_concurrent_set_default_leaves_exactly_one_default(persistence_engine) -> None:  # type: ignore[no-untyped-def]
    repository = build_repository_graph(engine=persistence_engine).agent_repository
    agent_ids = [
        repository.create_agent(
            name=f"Agent {index}",
            description="",
            configuration={"v": index},
            configuration_hash="a" * 64,
            schema_version=4,
            is_default=index == 0,
        )["id"]
        for index in range(4)
    ]

    def promote(agent_id: str) -> str:
        graph = build_repository_graph(engine=persistence_engine)
        return graph.agent_repository.set_default(agent_id)["id"]

    with ThreadPoolExecutor(max_workers=4) as executor:
        promoted = list(executor.map(promote, agent_ids * 3))

    assert promoted == agent_ids * 3
    defaults = [item["id"] for item in repository.list_agents() if item["is_default"]]
    assert len(defaults) == 1
