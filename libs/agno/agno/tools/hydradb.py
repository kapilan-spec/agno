"""Graph memory tools backed by HydraDB.

HydraDB is a source-available graph database (Elastic License 2.0). It speaks
a subset of OpenCypher over the Bolt protocol, so the official Neo4j driver
can talk to it. These tools give an agent a fixed way to record facts as
subject-predicate-object relations, look an entity up by name, and walk a few
hops. Writes are idempotent. The agent does not invent a schema or node ids.

Queries stay inside that subset: one directed relationship type per hop,
``MERGE`` on an integer ``id`` followed by ``SET``, and property projections
only. HydraDB rejects Bolt transactions, so every statement is an auto-commit
``session.run``.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

try:
    from neo4j import AsyncGraphDatabase, GraphDatabase
except ImportError:
    raise ImportError("`neo4j` not installed. Please install using `pip install neo4j`")

from agno.tools import Toolkit
from agno.utils.log import log_debug, logger

# Signed 64-bit range. HydraDB node ids are non-negative integers.
_ID_MASK = (1 << 63) - 1
_BATCH_SIZE = 1024
_MAX_HOPS = 3
_MAX_FIND_LIMIT = 100
_MAX_RELATED_LIMIT = 200
_MAX_FRONTIER = 64
_IDENTIFIER_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")

_INSTRUCTIONS = (
    "You store facts in HydraDB as subject-predicate-object relations. "
    "Use add_facts to record them. Each fact is an object with subject, predicate, and object. "
    "Writing the same fact again does not create a duplicate. "
    "Use find_entities to look up a name. An exact name match wins; otherwise names with that prefix are returned. "
    "Use get_related to walk relations from an entity. hops is from 1 to 3. direction is out, in, or both. "
    "Do not invent node ids."
)

ReadFn = Callable[[str, Dict[str, Any]], List[Dict[str, Any]]]


def normalise_key(value: str) -> str:
    """Strip, collapse whitespace, and casefold a name or predicate."""
    return " ".join(value.split()).casefold()


def display_name(value: str) -> str:
    """Strip and collapse whitespace, keeping the caller's casing."""
    return " ".join(value.split())


def hash_id(value: str) -> int:
    """Stable non-negative integer id from a string. Same input, same id."""
    digest = hashlib.blake2b(value.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "big") & _ID_MASK


def chunk_rows(rows: Sequence[Dict[str, Any]], size: int = _BATCH_SIZE) -> List[List[Dict[str, Any]]]:
    """Split rows into batches of at most ``size`` items."""
    if size < 1:
        raise ValueError("batch size must be positive")
    return [list(rows[index : index + size]) for index in range(0, len(rows), size)]


def validate_identifier(value: str, what: str) -> str:
    """Reject labels and relationship types that cannot be spliced into Cypher safely."""
    if not isinstance(value, str) or _IDENTIFIER_RE.fullmatch(value) is None:
        raise ValueError(f"Invalid {what} {value!r}. Use a letter or underscore, then letters, digits, or underscores.")
    return value


def clamp_hops(hops: Any) -> int:
    """Clamp a hop count to the range HydraDB-style walks stay inside (1..3)."""
    if isinstance(hops, bool) or not isinstance(hops, int):
        raise ValueError("hops must be an integer")
    if hops < 1:
        return 1
    if hops > _MAX_HOPS:
        return _MAX_HOPS
    return hops


def clamp_limit(limit: Any, maximum: int) -> int:
    """Require a positive integer limit and cap it."""
    if isinstance(limit, bool) or not isinstance(limit, int):
        raise ValueError("limit must be an integer")
    if limit < 1:
        raise ValueError("limit must be at least 1")
    return min(limit, maximum)


def normalise_direction(direction: Any) -> str:
    """Map a direction word to ``out``, ``in``, or ``both``."""
    if not isinstance(direction, str):
        raise ValueError("direction must be out, in, or both")
    value = direction.strip().lower()
    if value in ("both", "either"):
        return "both"
    if value in ("out", "outgoing", "outbound"):
        return "out"
    if value in ("in", "incoming", "inbound"):
        return "in"
    raise ValueError("direction must be out, in, or both")


def node_upsert_query(label: str) -> str:
    """Batch vertex upsert. Identity is ``id``; the label and properties are SET afterwards."""
    return f"UNWIND $rows AS row MERGE (n {{id: row.id}}) SET n:{label}, n.name = row.name, n.name_key = row.name_key"


def edge_upsert_query(label: str, relationship_type: str) -> str:
    """Batch edge upsert. One directed type. ``MERGE`` on the edge id keeps a retry from duplicating it."""
    return (
        "UNWIND $rows AS row "
        f"MATCH (s:{label} {{id: row.src}}), (d:{label} {{id: row.dst}}) "
        f"MERGE (s)-[r:{relationship_type} {{id: row.rid}}]->(d) "
        "SET r.predicate = row.predicate"
    )


def exact_entity_query(label: str) -> str:
    return f"MATCH (n:{label}) WHERE n.name_key = $key RETURN n.id AS id, n.name AS name LIMIT 1"


def prefix_entity_query(label: str) -> str:
    return (
        f"MATCH (n:{label}) WHERE n.name_key STARTS WITH $key "
        "RETURN n.id AS id, n.name AS name ORDER BY name LIMIT $limit"
    )


def outbound_query(label: str, relationship_type: str) -> str:
    return (
        f"MATCH (s {{id: $id}})-[r:{relationship_type}]->(o:{label}) "
        "RETURN r.predicate AS predicate, o.id AS id, o.name AS name LIMIT $limit"
    )


def inbound_query(label: str, relationship_type: str) -> str:
    # A one-hop pattern with the fixed id on the right returns nodes that point at it.
    # Variable-length inbound does not, which is why hops are walked one at a time.
    return (
        f"MATCH (o:{label})-[r:{relationship_type}]->(s {{id: $id}}) "
        "RETURN r.predicate AS predicate, o.id AS id, o.name AS name LIMIT $limit"
    )


def prepare_facts(
    facts: Any,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Optional[str]]:
    """Validate and dedupe facts into node rows and edge rows.

    Returns ``(nodes, edges, error)``. ``error`` is set when nothing should be written.
    """
    if not isinstance(facts, list):
        return [], [], "Error adding facts: facts must be a list"

    nodes_by_id: Dict[int, Dict[str, Any]] = {}
    edges_by_id: Dict[int, Dict[str, Any]] = {}
    for index, fact in enumerate(facts):
        if not isinstance(fact, dict):
            return [], [], (f"Error adding facts: fact {index} must be an object with subject, predicate, and object")
        for field in ("subject", "predicate", "object"):
            if field not in fact:
                return [], [], f"Error adding facts: fact {index} is missing {field}"
            if not isinstance(fact[field], str):
                return [], [], f"Error adding facts: fact {index} {field} must be a string"

        subject = display_name(fact["subject"])
        predicate = display_name(fact["predicate"])
        obj = display_name(fact["object"])
        subject_key = subject.casefold()
        predicate_key = predicate.casefold()
        object_key = obj.casefold()
        if not subject_key or not predicate_key or not object_key:
            return [], [], (f"Error adding facts: fact {index} has an empty subject, predicate, or object")

        src_id = hash_id(subject_key)
        dst_id = hash_id(object_key)
        fact_key = f"{src_id}|{predicate_key}|{dst_id}"
        rid = hash_id(fact_key)
        nodes_by_id.setdefault(src_id, {"id": src_id, "name": subject, "name_key": subject_key})
        nodes_by_id.setdefault(dst_id, {"id": dst_id, "name": obj, "name_key": object_key})
        edges_by_id.setdefault(
            rid,
            {"src": src_id, "dst": dst_id, "rid": rid, "predicate": predicate},
        )

    return list(nodes_by_id.values()), list(edges_by_id.values()), None


def _json(payload: Any) -> str:
    return json.dumps(payload, default=str)


def _entity_rows(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    cleaned: List[Dict[str, Any]] = []
    for row in rows:
        cleaned.append({"id": int(row["id"]), "name": row.get("name")})
    return cleaned


class HydraDBTools(Toolkit):
    """Record and recall graph facts in a local or remote HydraDB node."""

    def __init__(
        self,
        uri: Optional[str] = None,
        token: Optional[str] = None,
        user: str = "neo4j",
        database: Optional[str] = None,
        label: str = "Entity",
        relationship_type: str = "RELATES",
        enable_add_facts: bool = True,
        enable_find_entities: bool = True,
        enable_get_related: bool = True,
        enable_run_cypher_query: bool = False,
        all: bool = False,
        **kwargs: Any,
    ):
        """Connect to HydraDB and register the enabled tools.

        The username is ignored by HydraDB. Pass the auth token as the password.
        ``database`` is the graph id (``default`` on a local node), not a Neo4j
        database name.

        Args:
            uri: Bolt URI. Falls back to ``HYDRADB_URI``, then ``bolt://127.0.0.1:7687``.
            token: Auth token. Falls back to ``HYDRADB_TOKEN``. Required.
            user: Bolt username. HydraDB accepts any non-empty username. Default ``neo4j``.
            database: Graph id. Falls back to ``HYDRADB_GRAPH_ID``, then ``default``.
            label: Node label written by ``add_facts``. Must be a plain identifier.
            relationship_type: Relationship type written by ``add_facts``. Must be a plain identifier.
            enable_add_facts: Register ``add_facts``.
            enable_find_entities: Register ``find_entities``.
            enable_get_related: Register ``get_related``.
            enable_run_cypher_query: Register raw Cypher. Off by default.
            all: Register every tool, including raw Cypher.
            **kwargs: Passed to ``Toolkit``, including ``instructions`` and ``timeout``.
        """
        self.uri = uri or os.getenv("HYDRADB_URI") or "bolt://127.0.0.1:7687"
        resolved_token = token or os.getenv("HYDRADB_TOKEN")
        if not resolved_token:
            raise ValueError("HydraDB token not provided. Set HYDRADB_TOKEN or pass token.")
        self.token = resolved_token
        self.user = user or "neo4j"
        self.database = database or os.getenv("HYDRADB_GRAPH_ID") or "default"
        self.label = validate_identifier(label, "label")
        self.relationship_type = validate_identifier(relationship_type, "relationship_type")

        try:
            self.driver = GraphDatabase.driver(self.uri, auth=(self.user, self.token))
            self.driver.verify_connectivity()
            log_debug("Connected to HydraDB")
        except Exception:
            logger.exception("Failed to connect to HydraDB")
            raise

        self._async_driver_obj: Any = None

        tools: List[Any] = []
        async_tools: List[tuple[Any, str]] = []
        if all or enable_add_facts:
            tools.append(self.add_facts)
            async_tools.append((self.aadd_facts, "add_facts"))
        if all or enable_find_entities:
            tools.append(self.find_entities)
            async_tools.append((self.afind_entities, "find_entities"))
        if all or enable_get_related:
            tools.append(self.get_related)
            async_tools.append((self.aget_related, "get_related"))
        if all or enable_run_cypher_query:
            tools.append(self.run_cypher_query)
            async_tools.append((self.arun_cypher_query, "run_cypher_query"))

        instructions = kwargs.pop("instructions", _INSTRUCTIONS)
        add_instructions = kwargs.pop("add_instructions", True)
        super().__init__(
            name="hydradb_tools",
            tools=tools,
            async_tools=async_tools,
            instructions=instructions,
            add_instructions=add_instructions,
            **kwargs,
        )

    @staticmethod
    def entity_id(name: str) -> int:
        """Integer id for an entity name. Case and extra whitespace do not change it."""
        return hash_id(normalise_key(name))

    @staticmethod
    def fact_id(src_id: int, predicate_key: str, dst_id: int) -> int:
        """Integer id for one fact. ``predicate_key`` is the normalised predicate."""
        return hash_id(f"{src_id}|{predicate_key}|{dst_id}")

    def close(self) -> None:
        """Close the sync driver."""
        driver = getattr(self, "driver", None)
        if driver is not None:
            driver.close()

    async def aclose(self) -> None:
        """Close the async driver, if one was opened, and the sync driver."""
        if self._async_driver_obj is not None:
            await self._async_driver_obj.close()
            self._async_driver_obj = None
        self.close()

    def _async_driver(self) -> Any:
        if self._async_driver_obj is None:
            self._async_driver_obj = AsyncGraphDatabase.driver(self.uri, auth=(self.user, self.token))
        return self._async_driver_obj

    def _run(self, query: str, params: Optional[Dict[str, Any]] = None, *, read: bool) -> List[Dict[str, Any]]:
        # Auto-commit. Do not use execute_read, execute_write, or begin_transaction:
        # those send Bolt BEGIN, which HydraDB rejects.
        log_debug(f"HydraDB query: {query}")
        with self.driver.session(database=self.database) as session:
            result = session.run(query, params or {})
            if read:
                return list(result.data())
            result.consume()
            return []

    async def _arun(self, query: str, params: Optional[Dict[str, Any]] = None, *, read: bool) -> List[Dict[str, Any]]:
        log_debug(f"HydraDB query: {query}")
        driver = self._async_driver()
        async with driver.session(database=self.database) as session:
            result = await session.run(query, params or {})
            if read:
                return list(await result.data())
            await result.consume()
            return []

    def _write_batches(self, query: str, batches: List[List[Dict[str, Any]]]) -> None:
        for batch in batches:
            self._run(query, {"rows": batch}, read=False)

    async def _awrite_batches(self, query: str, batches: List[List[Dict[str, Any]]]) -> None:
        for batch in batches:
            await self._arun(query, {"rows": batch}, read=False)

    def _store_facts(self, nodes: List[Dict[str, Any]], edges: List[Dict[str, Any]]) -> str:
        node_batches = chunk_rows(nodes)
        edge_batches = chunk_rows(edges)
        self._write_batches(node_upsert_query(self.label), node_batches)
        self._write_batches(edge_upsert_query(self.label, self.relationship_type), edge_batches)
        return _json(
            {
                "entities": len(nodes),
                "facts": len(edges),
                "batches": len(node_batches) + len(edge_batches),
            }
        )

    async def _astore_facts(self, nodes: List[Dict[str, Any]], edges: List[Dict[str, Any]]) -> str:
        node_batches = chunk_rows(nodes)
        edge_batches = chunk_rows(edges)
        await self._awrite_batches(node_upsert_query(self.label), node_batches)
        await self._awrite_batches(edge_upsert_query(self.label, self.relationship_type), edge_batches)
        return _json(
            {
                "entities": len(nodes),
                "facts": len(edges),
                "batches": len(node_batches) + len(edge_batches),
            }
        )

    def add_facts(self, facts: List[Dict[str, str]]) -> str:
        """Record subject-predicate-object facts.

        The same fact written twice updates one edge. Two predicates between the
        same pair stay two edges. Names are matched case-insensitively.

        Args:
            facts: Objects with ``subject``, ``predicate``, and ``object`` strings.

        Returns:
            JSON with ``entities``, ``facts``, and ``batches`` counts, or an error string.
        """
        try:
            nodes, edges, error = prepare_facts(facts)
            if error:
                return error
            if not edges:
                return _json({"entities": 0, "facts": 0, "batches": 0})
            return self._store_facts(nodes, edges)
        except Exception as exc:
            logger.exception("Error adding facts")
            return f"Error adding facts: {exc}"

    async def aadd_facts(self, facts: List[Dict[str, str]]) -> str:
        """Async form of ``add_facts``. Same arguments and return value."""
        try:
            nodes, edges, error = prepare_facts(facts)
            if error:
                return error
            if not edges:
                return _json({"entities": 0, "facts": 0, "batches": 0})
            return await self._astore_facts(nodes, edges)
        except Exception as exc:
            logger.exception("Error adding facts")
            return f"Error adding facts: {exc}"

    def find_entities(self, name: str, limit: int = 10) -> str:
        """Find entities by name.

        An exact normalised match is returned alone. If there is none, entities
        whose normalised name starts with the query are returned, ordered by name.

        Args:
            name: Entity name or prefix.
            limit: Maximum prefix matches. Exact match returns at most one row.

        Returns:
            JSON list of ``{"id", "name"}`` objects, or an error string.
        """
        try:
            bounded = clamp_limit(limit, _MAX_FIND_LIMIT)
            key = normalise_key(name) if isinstance(name, str) else ""
            if not key:
                return "Error finding entities: name is empty"
            exact = self._run(exact_entity_query(self.label), {"key": key}, read=True)
            if exact:
                return _json(_entity_rows(exact[:1]))
            prefix = self._run(
                prefix_entity_query(self.label),
                {"key": key, "limit": bounded},
                read=True,
            )
            return _json(_entity_rows(prefix))
        except Exception as exc:
            logger.exception("Error finding entities")
            return f"Error finding entities: {exc}"

    async def afind_entities(self, name: str, limit: int = 10) -> str:
        """Async form of ``find_entities``. Same arguments and return value."""
        try:
            bounded = clamp_limit(limit, _MAX_FIND_LIMIT)
            key = normalise_key(name) if isinstance(name, str) else ""
            if not key:
                return "Error finding entities: name is empty"
            exact = await self._arun(exact_entity_query(self.label), {"key": key}, read=True)
            if exact:
                return _json(_entity_rows(exact[:1]))
            prefix = await self._arun(
                prefix_entity_query(self.label),
                {"key": key, "limit": bounded},
                read=True,
            )
            return _json(_entity_rows(prefix))
        except Exception as exc:
            logger.exception("Error finding entities")
            return f"Error finding entities: {exc}"

    def _neighbor_queries(self, direction: str) -> List[Tuple[str, str]]:
        queries: List[Tuple[str, str]] = []
        if direction in ("out", "both"):
            queries.append(("out", outbound_query(self.label, self.relationship_type)))
        if direction in ("in", "both"):
            queries.append(("in", inbound_query(self.label, self.relationship_type)))
        return queries

    def _absorb(
        self,
        facts: List[Dict[str, Any]],
        names: Dict[int, Any],
        expanded: set[int],
        nxt: List[int],
        rows: List[Dict[str, Any]],
        current_name: str,
        tag: str,
        hop: int,
        limit: int,
        frontier_cap: int,
    ) -> bool:
        """Append triples from one neighbor query. Return True when a cap is hit."""
        for row in rows:
            other_id = int(row["id"])
            raw_name = row.get("name")
            other_name = "" if raw_name is None else str(raw_name)
            names[other_id] = other_name
            if tag == "out":
                subject = current_name
                obj = other_name
            else:
                subject = other_name
                obj = current_name
            facts.append(
                {
                    "subject": subject,
                    "predicate": row.get("predicate"),
                    "object": obj,
                    "hop": hop,
                }
            )
            if other_id not in expanded and other_id not in nxt:
                nxt.append(other_id)
            if len(facts) >= limit or len(nxt) >= frontier_cap:
                return True
        return False

    def _related_payload(
        self,
        entity: str,
        found: bool,
        hops: int,
        direction: str,
        facts: List[Dict[str, Any]],
        truncated: bool,
    ) -> str:
        return _json(
            {
                "entity": entity,
                "found": found,
                "hops": hops,
                "direction": direction,
                "truncated": truncated,
                "facts": facts,
            }
        )

    def _walk(
        self,
        read: ReadFn,
        entity: str,
        hops: int,
        direction: str,
        limit: int,
    ) -> str:
        key = normalise_key(entity)
        found_rows = read(exact_entity_query(self.label), {"key": key})
        if not found_rows:
            return self._related_payload(entity, False, hops, direction, [], False)

        start = found_rows[0]
        start_id = int(start["id"])
        names: Dict[int, Any] = {start_id: start.get("name")}
        frontier = [start_id]
        expanded: set[int] = set()
        facts: List[Dict[str, Any]] = []
        frontier_cap = min(limit, _MAX_FRONTIER)
        queries = self._neighbor_queries(direction)

        for hop in range(1, hops + 1):
            nxt: List[int] = []
            for node_id in frontier:
                if node_id in expanded:
                    continue
                expanded.add(node_id)
                current_name = names.get(node_id) or ""
                for tag, query in queries:
                    remaining = limit - len(facts)
                    if remaining < 1:
                        return self._related_payload(entity, True, hops, direction, facts, True)
                    rows = read(query, {"id": node_id, "limit": remaining})
                    if self._absorb(
                        facts,
                        names,
                        expanded,
                        nxt,
                        rows,
                        str(current_name),
                        tag,
                        hop,
                        limit,
                        frontier_cap,
                    ):
                        return self._related_payload(entity, True, hops, direction, facts, True)
            frontier = nxt
            if not frontier:
                break

        return self._related_payload(entity, True, hops, direction, facts, False)

    async def _awalk(self, entity: str, hops: int, direction: str, limit: int) -> str:
        key = normalise_key(entity)
        found_rows = await self._arun(exact_entity_query(self.label), {"key": key}, read=True)
        if not found_rows:
            return self._related_payload(entity, False, hops, direction, [], False)

        start = found_rows[0]
        start_id = int(start["id"])
        names: Dict[int, Any] = {start_id: start.get("name")}
        frontier = [start_id]
        expanded: set[int] = set()
        facts: List[Dict[str, Any]] = []
        frontier_cap = min(limit, _MAX_FRONTIER)
        queries = self._neighbor_queries(direction)

        for hop in range(1, hops + 1):
            nxt: List[int] = []
            for node_id in frontier:
                if node_id in expanded:
                    continue
                expanded.add(node_id)
                current_name = names.get(node_id) or ""
                for tag, query in queries:
                    remaining = limit - len(facts)
                    if remaining < 1:
                        return self._related_payload(entity, True, hops, direction, facts, True)
                    rows = await self._arun(query, {"id": node_id, "limit": remaining}, read=True)
                    if self._absorb(
                        facts,
                        names,
                        expanded,
                        nxt,
                        rows,
                        str(current_name),
                        tag,
                        hop,
                        limit,
                        frontier_cap,
                    ):
                        return self._related_payload(entity, True, hops, direction, facts, True)
            frontier = nxt
            if not frontier:
                break

        return self._related_payload(entity, True, hops, direction, facts, False)

    def _prepare_related(self, entity: str, hops: int, direction: str, limit: int) -> Tuple[int, str, int]:
        if not isinstance(entity, str) or not normalise_key(entity):
            raise ValueError("entity name is empty")
        return clamp_hops(hops), normalise_direction(direction), clamp_limit(limit, _MAX_RELATED_LIMIT)

    def get_related(self, entity: str, hops: int = 1, direction: str = "both", limit: int = 50) -> str:
        """Walk relations from an entity, one hop at a time.

        ``hops`` is clamped to 1..3. ``direction`` is ``out`` (edges leaving the
        entity), ``in`` (edges pointing at it), or ``both``. The walk stops at
        ``limit`` triples. Each hop is a separate directed query because an
        inbound variable-length pattern does not return the nodes that reach
        the start.

        Args:
            entity: Entity name. Matched on the normalised name.
            hops: How many hops to walk. Values outside 1..3 are clamped.
            direction: ``out``, ``in``, or ``both``.
            limit: Maximum triples to return.

        Returns:
            JSON with ``facts`` (subject, predicate, object, hop), or an error string.
        """
        try:
            bounded_hops, bounded_direction, bounded_limit = self._prepare_related(entity, hops, direction, limit)
        except ValueError as exc:
            return f"Error getting related facts: {exc}"
        try:

            def read(query: str, params: Dict[str, Any]) -> List[Dict[str, Any]]:
                return self._run(query, params, read=True)

            return self._walk(read, entity, bounded_hops, bounded_direction, bounded_limit)
        except Exception as exc:
            logger.exception("Error getting related facts")
            return f"Error getting related facts: {exc}"

    async def aget_related(self, entity: str, hops: int = 1, direction: str = "both", limit: int = 50) -> str:
        """Async form of ``get_related``. Same arguments and return value."""
        try:
            bounded_hops, bounded_direction, bounded_limit = self._prepare_related(entity, hops, direction, limit)
        except ValueError as exc:
            return f"Error getting related facts: {exc}"
        try:
            return await self._awalk(entity, bounded_hops, bounded_direction, bounded_limit)
        except Exception as exc:
            logger.exception("Error getting related facts")
            return f"Error getting related facts: {exc}"

    def run_cypher_query(self, query: str, params: Optional[Dict[str, Any]] = None) -> str:
        """Run one Cypher statement. Off unless ``enable_run_cypher_query`` or ``all`` is set.

        HydraDB accepts a subset of OpenCypher:

        - One directed relationship type per hop. Undirected patterns are rejected.
        - Node ids are non-negative integers. Upsert a vertex with ``MERGE`` on ``id``, then ``SET``.
        - ``RETURN`` property projections or ``count``, ``sum``, ``avg``, ``collect``. No ``RETURN *``.
        - ``WHERE`` supports comparisons, ``STARTS WITH``, ``AND``, ``OR``, and ``NOT``.
          ``CONTAINS`` and ``ENDS WITH`` are rejected.
        - No Bolt transactions. The statement auto-commits.

        Args:
            query: One Cypher statement.
            params: Parameters for that statement.

        Returns:
            JSON list of rows, or an error string.
        """
        if not isinstance(query, str) or not query.strip():
            return "Error running Cypher query: query is empty"
        if params is not None and not isinstance(params, dict):
            return "Error running Cypher query: params must be an object"
        try:
            rows = self._run(query, params or {}, read=True)
            return _json(rows)
        except Exception as exc:
            logger.exception("Error running Cypher query")
            return f"Error running Cypher query: {exc}"

    async def arun_cypher_query(self, query: str, params: Optional[Dict[str, Any]] = None) -> str:
        """Async form of ``run_cypher_query``. Same arguments and return value."""
        if not isinstance(query, str) or not query.strip():
            return "Error running Cypher query: query is empty"
        if params is not None and not isinstance(params, dict):
            return "Error running Cypher query: params must be an object"
        try:
            rows = await self._arun(query, params or {}, read=True)
            return _json(rows)
        except Exception as exc:
            logger.exception("Error running Cypher query")
            return f"Error running Cypher query: {exc}"
