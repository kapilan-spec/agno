"""
Record facts as relations in HydraDB and recall them a couple of hops later.

HydraDB is a source-available graph database (Elastic License 2.0). This
example uses the Apache-2.0 ``neo4j`` driver over Bolt. It does not install
the database.

## Run with Docker

```bash
mkdir -p .hydradb/store
printf '%s\n' 'local-development-token-32-bytes' > .hydradb/auth-token
chmod 600 .hydradb/auth-token
docker run -d --name hydradb \
  -p 127.0.0.1:7687:7687 -p 127.0.0.1:8443:8443 -p 127.0.0.1:9090:9090 \
  -v "$PWD/.hydradb/store:/data" \
  -v "$PWD/.hydradb/auth-token:/run/secrets/auth-token:ro" \
  -e CLOUD_PROVIDER=local -e LOCAL_PATH=/data \
  -e GRAPH_NAMESPACE=default -e GRAPH_ID=default \
  -e GRAPH_CELL_ID=cell-0 -e GRAPH_CELLS=cell-0 -e GRAPH_NODE_ID=node-0 \
  -e GRAPH_ADVERTISED_BOLT_ADDR=127.0.0.1:7687 \
  -e GRAPH_BOLT_NODE_ADDRESSES=node-0=127.0.0.1:7687 \
  -e GRAPH_AUTH_TOKEN_FILE=/run/secrets/auth-token -e GRAPH_ALLOW_PLAINTEXT=true \
  ghcr.io/hydra-db/hydradb:latest
curl -fsS http://127.0.0.1:9090/readyz && echo READY
```

On Linux the container runs as uid 10001. If it exits with ``Permission denied``,
hand the mounts to that uid before ``docker run``:

```bash
sudo chown -R 10001:10001 .hydradb/store .hydradb/auth-token
```

## Python setup

```bash
uv pip install neo4j
```

```env
HYDRADB_URI=bolt://127.0.0.1:7687
HYDRADB_TOKEN=local-development-token-32-bytes
HYDRADB_GRAPH_ID=default
OPENAI_API_KEY=...
```

``HYDRADB_URI`` defaults to ``bolt://127.0.0.1:7687`` and ``HYDRADB_GRAPH_ID``
defaults to ``default``. ``HYDRADB_TOKEN`` is required. The Bolt username is
ignored; the token is the password.

Run from the repository root:

```bash
python cookbook/91_tools/hydradb_tools.py
```
"""

import os

from agno.agent import Agent
from agno.models.openai import OpenAIResponses
from agno.tools.hydradb import HydraDBTools

# ---------------------------------------------------------------------------
# Create Agent
# ---------------------------------------------------------------------------


def create_agent() -> Agent:
    return Agent(
        model=OpenAIResponses(id="gpt-5.6-luna"),
        tools=[HydraDBTools()],
        markdown=True,
        instructions=[
            "Record facts with add_facts. Each fact has subject, predicate, and object.",
            "Look a name up with find_entities before treating it as missing.",
            "Answer questions about relations with get_related.",
            "Use hops=2 when the answer crosses two facts. direction is out, in, or both.",
            "Do not invent node ids.",
        ],
    )


# ---------------------------------------------------------------------------
# Run Agent
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    if not os.getenv("OPENAI_API_KEY"):
        print("OPENAI_API_KEY is not set, so this example cannot call the model.")
        raise SystemExit(1)

    agent = create_agent()

    agent.print_response(
        "Record these facts about a small billing project. "
        "Alice owns the billing service. "
        "The billing service depends on postgres. "
        "Call add_facts once with both facts."
    )

    agent.print_response(
        "Record these further facts. "
        "The checkout service depends on the billing service. "
        "Bob owns the checkout service. "
        "Call add_facts once with both facts."
    )

    agent.print_response(
        "Which services depend on a service that Alice owns? "
        "That answer crosses two facts, so use get_related with hops=2."
    )
