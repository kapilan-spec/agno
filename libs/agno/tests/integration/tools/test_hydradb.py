"""Integration tests for HydraDBTools. Skipped unless HYDRADB_URI and HYDRADB_TOKEN are set."""

import json
import os
import subprocess
import time
import urllib.error
import urllib.request
import uuid
from typing import List, Optional

import pytest

pytest.importorskip("neo4j")

from agno.tools.hydradb import HydraDBTools

pytestmark = pytest.mark.skipif(
    not os.environ.get("HYDRADB_URI") or not os.environ.get("HYDRADB_TOKEN"),
    reason="HYDRADB_URI and HYDRADB_TOKEN not set",
)


def _edges_from(tools: HydraDBTools, src_id: int) -> List[dict]:
    with tools.driver.session(database=tools.database) as session:
        result = session.run(
            "MATCH (s {id: $id})-[r:RELATES]->(o:Entity) RETURN r.predicate AS predicate, o.id AS id, o.name AS name",
            {"id": src_id},
        )
        return result.data()


def _delete(tools: HydraDBTools, names: List[str]) -> None:
    rows = [{"id": HydraDBTools.entity_id(name)} for name in names]
    with tools.driver.session(database=tools.database) as session:
        session.run(
            "UNWIND $rows AS row MATCH (n {id: row.id}) DETACH DELETE n",
            {"rows": rows},
        ).consume()


def _wait_ready(timeout: float = 90) -> None:
    deadline = time.time() + timeout
    last_error: Optional[Exception] = None
    while time.time() < deadline:
        try:
            with urllib.request.urlopen("http://127.0.0.1:9090/readyz", timeout=2) as response:
                if response.status == 200:
                    return
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_error = exc
        time.sleep(1)
    raise AssertionError(f"HydraDB did not become ready: {last_error}")


def _connect(attempts: int = 30) -> HydraDBTools:
    last_error: Optional[Exception] = None
    for _ in range(attempts):
        try:
            return HydraDBTools()
        except Exception as exc:
            last_error = exc
            time.sleep(1)
    raise AssertionError(last_error)


def test_facts_are_idempotent_and_walkable():
    tag = uuid.uuid4().hex[:10]
    alice = f"hydradb-agno-{tag} alice"
    billing = f"hydradb-agno-{tag} billing"
    postgres = f"hydradb-agno-{tag} postgres"
    checkout = f"hydradb-agno-{tag} checkout"
    extra = f"hydradb-agno-{tag} extra"
    names = [alice, billing, postgres, checkout, extra]
    prefix = f"hydradb-agno-{tag}"

    tools = HydraDBTools()
    try:
        facts = [
            {"subject": alice, "predicate": "owns", "object": billing},
            {"subject": billing, "predicate": "depends_on", "object": postgres},
            {"subject": checkout, "predicate": "depends_on", "object": billing},
            {"subject": alice, "predicate": "calls", "object": billing},
        ]
        first = json.loads(tools.add_facts(facts))
        second = json.loads(tools.add_facts(facts))
        assert first["facts"] == 4
        assert second["facts"] == 4

        edges = _edges_from(tools, HydraDBTools.entity_id(alice))
        assert len(edges) == 2
        assert {edge["predicate"] for edge in edges} == {"owns", "calls"}
        assert {edge["name"] for edge in edges} == {billing}

        exact = json.loads(tools.find_entities(alice.upper()))
        assert exact == [{"id": HydraDBTools.entity_id(alice), "name": alice}]

        prefixed = json.loads(tools.find_entities(prefix, limit=1))
        assert len(prefixed) == 1

        prefixed = json.loads(tools.find_entities(prefix, limit=10))
        assert {row["name"] for row in prefixed} == {alice, billing, postgres, checkout}

        outward = json.loads(tools.get_related(alice, hops=2, direction="out"))
        assert outward["found"] is True
        assert outward["truncated"] is False
        by_hop = {}
        for fact in outward["facts"]:
            by_hop.setdefault(fact["hop"], []).append((fact["subject"], fact["predicate"], fact["object"]))
        assert ("owns" in {item[1] for item in by_hop[1]}) or ("calls" in {item[1] for item in by_hop[1]})
        assert (billing, "depends_on", postgres) in by_hop[2]

        inward = json.loads(tools.get_related(postgres, hops=2, direction="in"))
        hop1 = {(fact["subject"], fact["predicate"], fact["object"]) for fact in inward["facts"] if fact["hop"] == 1}
        hop2 = {(fact["subject"], fact["predicate"], fact["object"]) for fact in inward["facts"] if fact["hop"] == 2}
        assert (billing, "depends_on", postgres) in hop1
        assert (checkout, "depends_on", billing) in hop2
        assert (alice, "owns", billing) in hop2

        both = json.loads(tools.get_related(billing, hops=1, direction="both"))
        predicates = {(fact["subject"], fact["predicate"], fact["object"]) for fact in both["facts"]}
        assert (billing, "depends_on", postgres) in predicates
        assert (alice, "owns", billing) in predicates
        assert (checkout, "depends_on", billing) in predicates
    finally:
        _delete(tools, names)
        tools.close()


@pytest.mark.asyncio
async def test_async_round_trip():
    tag = uuid.uuid4().hex[:10]
    owner = f"hydradb-agno-{tag} owner"
    service = f"hydradb-agno-{tag} service"
    names = [owner, service]
    tools = HydraDBTools()
    try:
        stored = json.loads(await tools.aadd_facts([{"subject": owner, "predicate": "owns", "object": service}]))
        assert stored["facts"] == 1
        again = json.loads(await tools.aadd_facts([{"subject": owner, "predicate": "owns", "object": service}]))
        assert again["facts"] == 1
        assert len(_edges_from(tools, HydraDBTools.entity_id(owner))) == 1

        found = json.loads(await tools.afind_entities(owner))
        assert found[0]["name"] == owner
        related = json.loads(await tools.aget_related(owner, hops=1, direction="out"))
        assert related["facts"] == [{"subject": owner, "predicate": "owns", "object": service, "hop": 1}]
    finally:
        _delete(tools, names)
        await tools.aclose()


def test_data_survives_restart_and_writes_still_work():
    if subprocess.run(["docker", "inspect", "hydradb"], capture_output=True).returncode != 0:
        pytest.skip("no local hydradb container to restart")

    tag = uuid.uuid4().hex[:10]
    keeper = f"hydradb-agno-{tag} keeper"
    other = f"hydradb-agno-{tag} other"
    added = f"hydradb-agno-{tag} added"
    names = [keeper, other, added]

    tools = HydraDBTools()
    try:
        json.loads(tools.add_facts([{"subject": keeper, "predicate": "owns", "object": other}]))
    finally:
        tools.close()

    subprocess.run(["docker", "restart", "hydradb"], check=True, timeout=180)
    _wait_ready()
    revived = _connect()
    try:
        found = json.loads(revived.find_entities(keeper))
        assert found == [{"id": HydraDBTools.entity_id(keeper), "name": keeper}]
        related = json.loads(revived.get_related(keeper, hops=1, direction="out"))
        assert related["facts"] == [{"subject": keeper, "predicate": "owns", "object": other, "hop": 1}]

        stored = json.loads(revived.add_facts([{"subject": keeper, "predicate": "calls", "object": added}]))
        assert stored["facts"] == 1
        edges = _edges_from(revived, HydraDBTools.entity_id(keeper))
        assert {edge["predicate"] for edge in edges} == {"owns", "calls"}
    finally:
        _delete(revived, names)
        revived.close()
