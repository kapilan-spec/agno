import json
import os
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from agno.tools.hydradb import (
    HydraDBTools,
    chunk_rows,
    edge_upsert_query,
    exact_entity_query,
    inbound_query,
    node_upsert_query,
    outbound_query,
    prefix_entity_query,
    prepare_facts,
)

_FORBIDDEN = ("]-(", "ON CREATE", "RETURN *", "CONTAINS", "BEGIN")


def _assert_query_shape(query: str) -> None:
    for token in _FORBIDDEN:
        assert token not in query, query
    assert "ON MATCH" not in query


def _result(rows):
    result = MagicMock()
    result.data.return_value = rows
    return result


def _async_result(rows=None):
    result = MagicMock()
    result.data = AsyncMock(return_value=list(rows or []))
    result.consume = AsyncMock()
    return result


@pytest.fixture
def hydradb_tools():
    with patch("neo4j.GraphDatabase.driver") as mock_driver:
        session = mock_driver.return_value.session.return_value
        session.__enter__.return_value = session
        session.__exit__.return_value = False
        tools = HydraDBTools(uri="bolt://127.0.0.1:7687", token="token")
        yield tools, session, mock_driver


@pytest.fixture
def async_tools(hydradb_tools):
    tools, sync_session, _mock_driver = hydradb_tools
    with patch("neo4j.AsyncGraphDatabase.driver") as mock_async_driver:
        session = AsyncMock()
        session.__aenter__.return_value = session
        session.__aexit__.return_value = False
        driver = mock_async_driver.return_value
        driver.session.return_value = session
        driver.close = AsyncMock()
        yield tools, sync_session, session


def test_missing_token_raises_before_connect():
    with patch("neo4j.GraphDatabase.driver") as mock_driver, patch.dict(os.environ, {}, clear=True):
        with pytest.raises(ValueError, match="HYDRADB_TOKEN"):
            HydraDBTools()
        mock_driver.assert_not_called()


def test_env_fallbacks_and_default_user():
    with (
        patch("neo4j.GraphDatabase.driver") as mock_driver,
        patch.dict(
            os.environ,
            {
                "HYDRADB_URI": "bolt://db.example:7687",
                "HYDRADB_TOKEN": "sekret",
                "HYDRADB_GRAPH_ID": "graph-1",
            },
            clear=True,
        ),
    ):
        tools = HydraDBTools()
        mock_driver.assert_called_once_with("bolt://db.example:7687", auth=("neo4j", "sekret"))
        mock_driver.return_value.verify_connectivity.assert_called_once()
        assert tools.database == "graph-1"
        assert tools.user == "neo4j"


def test_connectivity_failure_raises():
    with patch("neo4j.GraphDatabase.driver") as mock_driver:
        mock_driver.return_value.verify_connectivity.side_effect = RuntimeError("Connection failed")
        with pytest.raises(RuntimeError, match="Connection failed"):
            HydraDBTools(uri="bolt://127.0.0.1:7687", token="token")


def test_invalid_label_and_relationship_type_rejected():
    with patch("neo4j.GraphDatabase.driver") as mock_driver:
        with pytest.raises(ValueError, match="label"):
            HydraDBTools(uri="bolt://127.0.0.1:7687", token="token", label="Bad-Label")
        with pytest.raises(ValueError, match="relationship_type"):
            HydraDBTools(uri="bolt://127.0.0.1:7687", token="token", relationship_type="rel type")
        mock_driver.assert_not_called()


def test_entity_and_fact_ids_are_stable_and_in_range():
    alice = HydraDBTools.entity_id("  Alice   Smith ")
    assert alice == HydraDBTools.entity_id("alice smith")
    assert alice == HydraDBTools.entity_id("ALICE SMITH")
    assert alice != HydraDBTools.entity_id("Bob")
    assert 0 <= alice < 2**63

    for name in ("café", "billing-api", "a  b   c"):
        value = HydraDBTools.entity_id(name)
        assert 0 <= value < 2**63

    src = HydraDBTools.entity_id("Alice")
    dst = HydraDBTools.entity_id("Billing")
    owns = HydraDBTools.fact_id(src, "owns", dst)
    calls = HydraDBTools.fact_id(src, "calls", dst)
    assert owns == HydraDBTools.fact_id(src, "owns", dst)
    assert owns != calls
    assert 0 <= owns < 2**63
    assert 0 <= calls < 2**63


def test_prepare_facts_dedupes_and_keeps_distinct_predicates():
    nodes, edges, error = prepare_facts(
        [
            {"subject": "Alice", "predicate": "owns", "object": "Billing"},
            {"subject": " alice ", "predicate": "OWNS", "object": "billing"},
            {"subject": "Alice", "predicate": "calls", "object": "Billing"},
        ]
    )
    assert error is None
    assert len(nodes) == 2
    assert len(edges) == 2
    assert {edge["predicate"] for edge in edges} == {"owns", "calls"}
    assert len({edge["rid"] for edge in edges}) == 2
    stored = {node["name_key"]: node for node in nodes}
    assert stored["alice"]["name"] == "Alice"
    assert stored["billing"]["name"] == "Billing"


def test_chunk_rows_splits_at_1024():
    rows = [{"id": index} for index in range(1025)]
    batches = chunk_rows(rows)
    assert [len(batch) for batch in batches] == [1024, 1]
    assert len(chunk_rows([{"id": index} for index in range(1024)])) == 1


def test_add_facts_batches_and_query_shape(hydradb_tools):
    tools, session, _mock_driver = hydradb_tools
    facts = [{"subject": f"s{index}", "predicate": "rel", "object": f"o{index}"} for index in range(1025)]
    payload = json.loads(tools.add_facts(facts))

    assert payload["facts"] == 1025
    assert payload["entities"] == 2050
    calls = session.run.call_args_list
    node_calls = [call for call in calls if "MERGE (n {id: row.id})" in call.args[0]]
    edge_calls = [call for call in calls if "MERGE (s)-[r:" in call.args[0]]
    assert [len(call.args[1]["rows"]) for call in node_calls] == [1024, 1024, 2]
    assert [len(call.args[1]["rows"]) for call in edge_calls] == [1024, 1]
    for call in calls:
        _assert_query_shape(call.args[0])
        assert "]->" in call.args[0] or "MERGE (n {id: row.id})" in call.args[0]


def test_add_facts_rejects_bad_input_without_writing(hydradb_tools):
    tools, session, _mock_driver = hydradb_tools
    assert tools.add_facts([]) == json.dumps({"entities": 0, "facts": 0, "batches": 0})
    session.run.assert_not_called()

    error = tools.add_facts([{"subject": "Alice", "predicate": " ", "object": "Billing"}])
    assert error.startswith("Error adding facts:")
    session.run.assert_not_called()

    error = tools.add_facts([{"subject": "Alice", "object": "Billing"}])
    assert "missing predicate" in error
    session.run.assert_not_called()


def test_add_facts_returns_error_string(hydradb_tools):
    tools, session, _mock_driver = hydradb_tools
    session.run.side_effect = RuntimeError("Query failed")
    result = tools.add_facts([{"subject": "Alice", "predicate": "owns", "object": "Billing"}])
    assert result.startswith("Error adding facts:")
    assert "Query failed" in result


def test_find_entities_exact_skips_prefix(hydradb_tools):
    tools, session, _mock_driver = hydradb_tools
    session.run.return_value = _result([{"id": 7, "name": "Alice"}])
    found = json.loads(tools.find_entities("  ALICE "))
    assert found == [{"id": 7, "name": "Alice"}]
    assert session.run.call_count == 1
    query, params = session.run.call_args.args
    assert "name_key = $key" in query
    assert "STARTS WITH" not in query
    assert params == {"key": "alice"}
    _assert_query_shape(query)


def test_find_entities_prefix_when_exact_misses(hydradb_tools):
    tools, session, _mock_driver = hydradb_tools

    def run(query, params=None):
        if "name_key = $key" in query:
            return _result([])
        assert "STARTS WITH" in query
        assert params["limit"] == 2
        _assert_query_shape(query)
        return _result([{"id": 3, "name": "Billing"}, {"id": 4, "name": "Billpay"}])

    session.run.side_effect = run
    found = json.loads(tools.find_entities("Bill", limit=2))
    assert [row["name"] for row in found] == ["Billing", "Billpay"]


def test_find_entities_error_string(hydradb_tools):
    tools, session, _mock_driver = hydradb_tools
    assert tools.find_entities("   ").startswith("Error finding entities:")
    session.run.side_effect = RuntimeError("Query failed")
    result = tools.find_entities("Alice")
    assert result.startswith("Error finding entities:")
    assert "Query failed" in result


def _chain_run(query, params=None):
    params = params or {}
    if "name_key = $key" in query:
        known = {
            "alice": {"id": 1, "name": "Alice"},
            "billing": {"id": 2, "name": "Billing"},
        }
        row = known.get(params.get("key"))
        return _result([row] if row else [])
    if "]->(o:" in query:
        chain = {
            1: ("owns", 2, "Billing"),
            2: ("depends_on", 3, "Postgres"),
            3: ("stores", 4, "Disk"),
        }
        step = chain.get(params.get("id"))
        if step is None:
            return _result([])
        predicate, node_id, name = step
        return _result([{"predicate": predicate, "id": node_id, "name": name}])
    if "]->(s " in query:
        if params.get("id") == 2:
            return _result([{"predicate": "owns", "id": 1, "name": "Alice"}])
        return _result([])
    return _result([])


def test_get_related_clamps_hops_and_direction(hydradb_tools):
    tools, session, _mock_driver = hydradb_tools
    session.run.side_effect = _chain_run

    wide = json.loads(tools.get_related("Alice", hops=9, direction="out"))
    assert wide["found"] is True
    assert wide["hops"] == 3
    assert wide["direction"] == "out"
    assert [fact["hop"] for fact in wide["facts"]] == [1, 2, 3]
    assert wide["facts"][2]["object"] == "Disk"
    outbound_ids = [call.args[1]["id"] for call in session.run.call_args_list if "]->(o:" in call.args[0]]
    assert outbound_ids == [1, 2, 3]
    assert all("]->(s " not in call.args[0] for call in session.run.call_args_list)
    for call in session.run.call_args_list:
        _assert_query_shape(call.args[0])

    session.run.reset_mock()
    session.run.side_effect = _chain_run
    inward = json.loads(tools.get_related("Billing", hops=0, direction="in"))
    assert inward["hops"] == 1
    assert inward["facts"] == [{"subject": "Alice", "predicate": "owns", "object": "Billing", "hop": 1}]
    assert all("]->(o:" not in call.args[0] for call in session.run.call_args_list)

    session.run.reset_mock()
    session.run.side_effect = _chain_run
    missing = json.loads(tools.get_related("Nobody", direction="both"))
    assert missing["found"] is False
    assert missing["facts"] == []


def test_get_related_invalid_direction_and_query_error(hydradb_tools):
    tools, session, _mock_driver = hydradb_tools
    result = tools.get_related("Alice", direction="sideways")
    assert result.startswith("Error getting related facts:")
    session.run.assert_not_called()

    session.run.side_effect = RuntimeError("Query failed")
    result = tools.get_related("Alice")
    assert result.startswith("Error getting related facts:")
    assert "Query failed" in result


def test_run_cypher_query_passthrough_and_errors(hydradb_tools):
    tools, session, _mock_driver = hydradb_tools
    assert "run_cypher_query" not in tools.functions
    session.run.return_value = _result([{"id": 1}])
    payload = json.loads(tools.run_cypher_query("MATCH (n:Entity) RETURN n.id AS id", {"id": 1}))
    assert payload == [{"id": 1}]
    assert tools.run_cypher_query("").startswith("Error running Cypher query:")

    session.run.side_effect = RuntimeError("Query failed")
    result = tools.run_cypher_query("MATCH (n:Entity) RETURN n.id AS id")
    assert result.startswith("Error running Cypher query:")
    assert "Query failed" in result


def test_enable_flags_and_all(hydradb_tools):
    tools, _session, _mock_driver = hydradb_tools
    assert set(tools.functions) == {"add_facts", "find_entities", "get_related"}
    assert set(tools.async_functions) == {"add_facts", "find_entities", "get_related"}
    assert tools.name == "hydradb_tools"
    assert tools.add_instructions is True
    assert "add_facts" in tools.instructions


def test_all_enables_cypher_and_selective_flags():
    with patch("neo4j.GraphDatabase.driver") as mock_driver:
        session = mock_driver.return_value.session.return_value
        session.__enter__.return_value = session
        everything = HydraDBTools(uri="bolt://127.0.0.1:7687", token="token", all=True)
        assert set(everything.functions) == {
            "add_facts",
            "find_entities",
            "get_related",
            "run_cypher_query",
        }
        assert set(everything.async_functions) == set(everything.functions)

        selected = HydraDBTools(
            uri="bolt://127.0.0.1:7687",
            token="token",
            enable_add_facts=False,
            enable_find_entities=False,
            enable_get_related=True,
            enable_run_cypher_query=True,
        )
        assert set(selected.functions) == {"get_related", "run_cypher_query"}
        assert set(selected.async_functions) == {"get_related", "run_cypher_query"}


def test_query_builders_stay_inside_the_subset():
    queries = [
        node_upsert_query("Entity"),
        edge_upsert_query("Entity", "RELATES"),
        exact_entity_query("Entity"),
        prefix_entity_query("Entity"),
        outbound_query("Entity", "RELATES"),
        inbound_query("Entity", "RELATES"),
    ]
    assert any("LIMIT $limit" in query for query in queries)
    for query in queries:
        _assert_query_shape(query)
    source = Path(__file__).resolve().parents[3] / "agno" / "tools" / "hydradb.py"
    text = source.read_text(encoding="utf-8")
    for token in (".execute_write(", ".execute_read(", ".begin_transaction("):
        assert token not in text


@pytest.mark.asyncio
async def test_async_variants_call_the_same_queries(async_tools):
    tools, sync_session, async_session = async_tools
    facts = [{"subject": "Alice", "predicate": "owns", "object": "Billing"}]
    tools.add_facts(facts)
    sync_queries = [call.args[0] for call in sync_session.run.call_args_list]

    async_session.run = AsyncMock(return_value=_async_result())
    await tools.aadd_facts(facts)
    async_queries = [call.args[0] for call in async_session.run.call_args_list]
    assert async_queries == sync_queries
    assert len(async_queries) == 2

    sync_session.run.reset_mock()
    sync_session.run.side_effect = _chain_run
    sync_related = tools.get_related("Alice", hops=2, direction="both")

    def async_run(query, params=None):
        sync_result = _chain_run(query, params)
        return _async_result(sync_result.data.return_value)

    async_session.run = AsyncMock(side_effect=async_run)
    async_related = await tools.aget_related("Alice", hops=2, direction="both")
    assert json.loads(async_related) == json.loads(sync_related)
    assert [call.args[0] for call in async_session.run.call_args_list] == [
        call.args[0] for call in sync_session.run.call_args_list
    ]


@pytest.mark.asyncio
async def test_async_error_string(async_tools):
    tools, _sync_session, async_session = async_tools
    async_session.run = AsyncMock(side_effect=RuntimeError("Query failed"))
    result = await tools.aadd_facts([{"subject": "Alice", "predicate": "owns", "object": "Billing"}])
    assert result.startswith("Error adding facts:")
    assert "Query failed" in result

    result = await tools.afind_entities("Alice")
    assert result.startswith("Error finding entities:")
    result = await tools.aget_related("Alice")
    assert result.startswith("Error getting related facts:")
    result = await tools.arun_cypher_query("MATCH (n:Entity) RETURN n.id AS id")
    assert result.startswith("Error running Cypher query:")
