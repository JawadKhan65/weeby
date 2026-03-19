"""
knowledge_graph.py
------------------
Complete Neo4j Knowledge CRUD for a persistent memory agent.
Covers: nodes, relationships, search, and context retrieval.

Usage:
    kg = KnowledgeGraph("bolt://localhost:7687", "neo4j", "password")
    kg.create_node("Person", {"name": "Jawad", "role": "founder"})
    kg.create_relationship("Jawad", "BUILDING", "Klärwerk")
    kg.get_context("Klärwerk")
    kg.close()
"""

from neo4j import GraphDatabase
from datetime import datetime
from langchain.tools import tool
import uuid
import json


class KnowledgeGraph:
    def __init__(self, uri: str, user: str, password: str):
        self.driver = GraphDatabase.driver(uri, auth=(user, password))
        self._ensure_indexes()

    def close(self):
        self.driver.close()

    # ------------------------------------------------------------------ #
    #  INDEXES — run once on startup for fast lookups
    # ------------------------------------------------------------------ #

    def _ensure_indexes(self):
        with self.driver.session() as s:
            s.run("CREATE INDEX entity_name IF NOT EXISTS FOR (n:Entity) ON (n.name)")
            s.run("CREATE INDEX memory_id IF NOT EXISTS FOR (n:Memory) ON (n.id)")
            s.run(
                "CREATE INDEX memory_ts IF NOT EXISTS FOR (n:Memory) ON (n.timestamp)"
            )

    # ================================================================== #
    #  NODE CRUD
    # ================================================================== #

    @tool
    def create_node(self, label: str, properties: dict) -> dict:
        """
        Create or update a node. Uses MERGE so duplicates are never created.

        Args:
            label      : Node type e.g. "Person", "Company", "Product"
            properties : Dict of properties. Must include "name".

        Returns:
            The created/updated node as a dict.

        Example:
            kg.create_node("Company", {
                "name": "Arvana GmbH",
                "type": "lead_gen_agency",
                "market": "DACH",
                "status": "prospect"
            })
        """
        if "name" not in properties:
            raise ValueError("Every node must have a 'name' property.")

        properties["updated_at"] = datetime.utcnow().isoformat()

        with self.driver.session() as s:
            result = s.run(
                f"""
                MERGE (n:{label} {{name: $name}})
                SET n += $props
                SET n:Entity
                RETURN n
            """,
                name=properties["name"],
                props=properties,
            )

            record = result.single()
            return dict(record["n"]) if record else {}

    @tool
    def read_node(self, name: str) -> dict | None:
        """
        Fetch a single node by name.

        Example:
            node = kg.read_node("Arvana GmbH")
        """
        with self.driver.session() as s:
            result = s.run(
                """
                MATCH (n {name: $name})
                RETURN n, labels(n) AS labels
            """,
                name=name,
            )

            record = result.single()
            if not record:
                return None
            return {**dict(record["n"]), "_labels": record["labels"]}

    @tool
    def update_node(self, name: str, properties: dict) -> dict:
        """
        Update properties on an existing node.

        Example:
            kg.update_node("Arvana GmbH", {"status": "replied", "reply_date": "2026-03-20"})
        """
        properties["updated_at"] = datetime.utcnow().isoformat()

        with self.driver.session() as s:
            result = s.run(
                """
                MATCH (n {name: $name})
                SET n += $props
                RETURN n
            """,
                name=name,
                props=properties,
            )

            record = result.single()
            return dict(record["n"]) if record else {}

    @tool
    def delete_node(self, name: str, detach: bool = True) -> bool:
        """
        Delete a node. If detach=True, also removes all its relationships.

        Args:
            name   : Node name to delete.
            detach : If True (default), deletes relationships too.
                     If False, raises error if node has relationships.

        Example:
            kg.delete_node("Arvana GmbH")
        """
        clause = "DETACH DELETE n" if detach else "DELETE n"

        with self.driver.session() as s:
            result = s.run(
                f"""
                MATCH (n {{name: $name}})
                {clause}
                RETURN count(n) AS deleted
            """,
                name=name,
            )

            record = result.single()
            return record and record["deleted"] > 0

    def list_nodes(self, label: str = None, limit: int = 50) -> list[dict]:
        """
        List all nodes, optionally filtered by label.

        Example:
            kg.list_nodes("Company")   # all companies
            kg.list_nodes()            # everything
        """
        with self.driver.session() as s:
            if label:
                result = s.run(
                    f"""
                    MATCH (n:{label})
                    RETURN n, labels(n) AS labels
                    ORDER BY n.name
                    LIMIT $limit
                """,
                    limit=limit,
                )
            else:
                result = s.run(
                    """
                    MATCH (n)
                    WHERE NOT n:Memory
                    RETURN n, labels(n) AS labels
                    ORDER BY n.name
                    LIMIT $limit
                """,
                    limit=limit,
                )

            return [{**dict(r["n"]), "_labels": r["labels"]} for r in result]

    # ================================================================== #
    #  RELATIONSHIP CRUD
    # ================================================================== #

    @tool
    def create_relationship(
        self, from_name: str, rel_type: str, to_name: str, properties: dict = {}
    ) -> dict:
        """
        Create or update a relationship between two nodes.
        Both nodes must already exist.

        Args:
            from_name  : Name of the source node.
            rel_type   : Relationship type in UPPER_SNAKE_CASE e.g. "CONTACTED"
            to_name    : Name of the target node.
            properties : Optional properties on the relationship.

        Returns:
            Dict with from, rel_type, to, and properties.

        Example:
            kg.create_relationship("Jawad", "CONTACTED", "Arvana GmbH", {
                "date": "2026-03-17",
                "channel": "email",
                "status": "sent"
            })
        """
        properties["created_at"] = datetime.utcnow().isoformat()

        with self.driver.session() as s:
            result = s.run(
                f"""
                MATCH (a {{name: $from_name}})
                MATCH (b {{name: $to_name}})
                MERGE (a)-[r:{rel_type}]->(b)
                SET r += $props
                RETURN a.name AS from, type(r) AS rel, b.name AS to, properties(r) AS props
            """,
                from_name=from_name,
                to_name=to_name,
                props=properties,
            )

            record = result.single()
            if not record:
                raise ValueError(
                    f"Could not create relationship. "
                    f"Check that '{from_name}' and '{to_name}' both exist."
                )
            return {
                "from": record["from"],
                "rel": record["rel"],
                "to": record["to"],
                "properties": dict(record["props"]),
            }

    @tool
    def read_relationships(
        self, name: str, direction: str = "both", rel_type: str = None
    ) -> list[dict]:
        """
        Get all relationships for a node.

        Args:
            name      : Node name.
            direction : "out" | "in" | "both"
            rel_type  : Optional filter e.g. "CONTACTED"

        Example:
            kg.read_relationships("Jawad", direction="out")
            kg.read_relationships("Jawad", rel_type="CONTACTED")
        """
        rel_filter = f":{rel_type}" if rel_type else ""

        patterns = {
            "out": f"(a {{name: $name}})-[r{rel_filter}]->(b)",
            "in": f"(a {{name: $name}})<-[r{rel_filter}]-(b)",
            "both": f"(a {{name: $name}})-[r{rel_filter}]-(b)",
        }
        pattern = patterns.get(direction, patterns["both"])

        with self.driver.session() as s:
            result = s.run(
                f"""
                MATCH {pattern}
                RETURN a.name AS from, type(r) AS rel, b.name AS to,
                       properties(r) AS props
                ORDER BY r.created_at DESC
            """,
                name=name,
            )

            return [
                {
                    "from": r["from"],
                    "rel": r["rel"],
                    "to": r["to"],
                    "properties": dict(r["props"]),
                }
                for r in result
            ]

    @tool
    def update_relationship(
        self, from_name: str, rel_type: str, to_name: str, properties: dict
    ) -> dict:
        """
        Update properties on an existing relationship.

        Example:
            kg.update_relationship("Jawad", "CONTACTED", "Arvana GmbH", {
                "status": "replied",
                "reply_date": "2026-03-20"
            })
        """
        properties["updated_at"] = datetime.utcnow().isoformat()

        with self.driver.session() as s:
            result = s.run(
                f"""
                MATCH (a {{name: $from_name}})-[r:{rel_type}]->(b {{name: $to_name}})
                SET r += $props
                RETURN a.name AS from, type(r) AS rel, b.name AS to, properties(r) AS props
            """,
                from_name=from_name,
                to_name=to_name,
                props=properties,
            )

            record = result.single()
            return (
                {
                    "from": record["from"],
                    "rel": record["rel"],
                    "to": record["to"],
                    "properties": dict(record["props"]),
                }
                if record
                else {}
            )

    @tool
    def delete_relationship(self, from_name: str, rel_type: str, to_name: str) -> bool:
        """
        Delete a specific relationship between two nodes.
        Does NOT delete the nodes themselves.

        Example:
            kg.delete_relationship("Jawad", "CONTACTED", "Arvana GmbH")
        """
        with self.driver.session() as s:
            result = s.run(
                f"""
                MATCH (a {{name: $from_name}})-[r:{rel_type}]->(b {{name: $to_name}})
                DELETE r
                RETURN count(r) AS deleted
            """,
                from_name=from_name,
                to_name=to_name,
            )

            record = result.single()
            return record and record["deleted"] > 0

    # ================================================================== #
    #  MEMORY CRUD (agent conversation storage)
    # ================================================================== #

    @tool
    def store_memory(
        self, text: str, session_id: str, entities: list[dict] = []
    ) -> str:
        """
        Store a conversation turn as a Memory node and
        link it to any entities mentioned.

        Args:
            text       : The conversation text to remember.
            session_id : Unique session identifier.
            entities   : List of {"name": str, "label": str} dicts
                         extracted from the text.

        Returns:
            The memory_id (UUID string).

        Example:
            kg.store_memory(
                text="Jawad decided to ship before LangGraph refactor",
                session_id="session_001",
                entities=[
                    {"name": "Jawad", "label": "Person"},
                    {"name": "Klärwerk", "label": "Product"}
                ]
            )
        """
        memory_id = str(uuid.uuid4())
        timestamp = datetime.utcnow().isoformat()

        with self.driver.session() as s:
            s.run(
                """
                CREATE (m:Memory {
                    id: $id,
                    text: $text,
                    session_id: $session_id,
                    timestamp: $timestamp
                })
            """,
                id=memory_id,
                text=text,
                session_id=session_id,
                timestamp=timestamp,
            )

            for entity in entities:
                s.run(
                    f"""
                    MERGE (e:{entity["label"]} {{name: $name}})
                    SET e:Entity
                    WITH e
                    MATCH (m:Memory {{id: $memory_id}})
                    MERGE (m)-[:MENTIONS]->(e)
                """,
                    name=entity["name"],
                    memory_id=memory_id,
                )

        return memory_id

    @tool
    def read_memories(self, session_id: str = None, limit: int = 20) -> list[dict]:
        """
        Retrieve stored memories, optionally filtered by session.

        Example:
            kg.read_memories(session_id="session_001", limit=10)
        """
        with self.driver.session() as s:
            if session_id:
                result = s.run(
                    """
                    MATCH (m:Memory {session_id: $session_id})
                    RETURN m
                    ORDER BY m.timestamp DESC
                    LIMIT $limit
                """,
                    session_id=session_id,
                    limit=limit,
                )
            else:
                result = s.run(
                    """
                    MATCH (m:Memory)
                    RETURN m
                    ORDER BY m.timestamp DESC
                    LIMIT $limit
                """,
                    limit=limit,
                )

            return [dict(r["m"]) for r in result]

    @tool
    def delete_memory(self, memory_id: str) -> bool:
        """
        Delete a specific memory node and its relationships.

        Example:
            kg.delete_memory("abc123-...")
        """
        with self.driver.session() as s:
            result = s.run(
                """
                MATCH (m:Memory {id: $memory_id})
                DETACH DELETE m
                RETURN count(m) AS deleted
            """,
                memory_id=memory_id,
            )

            record = result.single()
            return record and record["deleted"] > 0

    # ================================================================== #
    #  CONTEXT RETRIEVAL (the agent's "remember" function)
    # ================================================================== #

    @tool
    def get_context(self, topic: str, depth: int = 2) -> str:
        """
        Traverse the graph from a topic node and return
        everything connected — formatted as a string
        ready to inject into a Claude system prompt.

        Args:
            topic : Starting node name e.g. "Klärwerk"
            depth : How many hops to traverse (1 or 2 recommended)

        Returns:
            A formatted string for system prompt injection.

        Example:
            context = kg.get_context("Arvana GmbH")
            # → "Arvana GmbH is a Company (lead_gen_agency, DACH, prospect).
            #    Jawad CONTACTED Arvana GmbH on 2026-03-17 via email (status: sent).
            #    Klärwerk TARGETS Arvana GmbH."
        """
        with self.driver.session() as s:
            result = s.run(
                f"""
                MATCH (start {{name: $topic}})
                MATCH (start)-[r*1..{depth}]-(related)
                WHERE NOT related:Memory
                RETURN DISTINCT
                    start.name AS start,
                    [rel in r | {{type: type(rel), props: properties(rel)}}] AS rels,
                    related.name AS related,
                    labels(related) AS related_labels,
                    properties(related) AS related_props
                LIMIT 30
            """,
                topic=topic,
            )

            lines = []
            seen = set()

            for record in result:
                rel_chain = " → ".join(r["type"] for r in record["rels"])
                entry = (
                    f"{record['start']} "
                    f"--[{rel_chain}]--> "
                    f"{record['related']} "
                    f"({', '.join(record['related_labels'])})"
                )
                if entry not in seen:
                    seen.add(entry)
                    lines.append(entry)

                    props = {
                        k: v
                        for k, v in record["related_props"].items()
                        if k not in ("name", "updated_at", "created_at")
                    }
                    if props:
                        lines.append(
                            "  Properties: "
                            + ", ".join(f"{k}={v}" for k, v in props.items())
                        )

            if not lines:
                return f"No context found for: {topic}"

            return f"=== Context for: {topic} ===\n" + "\n".join(lines)

    @tool
    def search_nodes(self, query: str, limit: int = 10) -> list[dict]:
        """
        Full-text search across all node names and properties.

        Example:
            kg.search_nodes("GDPR")
            kg.search_nodes("lead gen")
        """
        with self.driver.session() as s:
            result = s.run(
                """
                MATCH (n)
                WHERE toLower(n.name) CONTAINS toLower($search_query)
                   OR toLower(toString(n.type)) CONTAINS toLower($search_query)
                   OR toLower(toString(n.status)) CONTAINS toLower($search_query)
                RETURN n, labels(n) AS labels
                LIMIT $limit
            """,
                search_query=query,
                limit=limit,
            )

            return [{**dict(r["n"]), "_labels": r["labels"]} for r in result]

    # ================================================================== #
    #  BULK OPERATIONS
    # ================================================================== #

    @tool
    def bulk_create_nodes(self, nodes: list[dict]) -> int:
        """
        Create multiple nodes in one transaction.

        Args:
            nodes: List of {"label": str, "properties": dict}

        Returns:
            Number of nodes created.

        Example:
            kg.bulk_create_nodes([
                {"label": "Company", "properties": {"name": "BizXpand", "market": "DACH"}},
                {"label": "Company", "properties": {"name": "NxtMilestone", "market": "Germany"}},
            ])
        """
        count = 0
        for node in nodes:
            self.create_node(node["label"], node["properties"])
            count += 1
        return count

    @tool
    def wipe_all(self, confirm: str = "") -> bool:
        """
        Delete everything in the database.
        Requires confirm="YES_DELETE_EVERYTHING" to execute.

        Example:
            kg.wipe_all(confirm="YES_DELETE_EVERYTHING")
        """
        if confirm != "YES_DELETE_EVERYTHING":
            print("Aborted. Pass confirm='YES_DELETE_EVERYTHING' to proceed.")
            return False

        with self.driver.session() as s:
            s.run("MATCH (n) DETACH DELETE n")
        return True

    # ================================================================== #
    #  EXPORT / IMPORT
    # ================================================================== #

    @tool
    def export_graph(self) -> dict:
        """
        Export the entire graph as a JSON-serializable dict.
        Useful for backups or migrating between environments.
        """
        with self.driver.session() as s:
            nodes_result = s.run("""
                MATCH (n)
                WHERE NOT n:Memory
                RETURN n, labels(n) AS labels
            """)
            nodes = [
                {"labels": r["labels"], "properties": dict(r["n"])}
                for r in nodes_result
            ]

            rels_result = s.run("""
                MATCH (a)-[r]->(b)
                WHERE NOT a:Memory AND NOT b:Memory
                RETURN a.name AS from, type(r) AS rel,
                       b.name AS to, properties(r) AS props
            """)
            relationships = [
                {
                    "from": r["from"],
                    "rel": r["rel"],
                    "to": r["to"],
                    "properties": dict(r["props"]),
                }
                for r in rels_result
            ]

        return {
            "exported_at": datetime.utcnow().isoformat(),
            "nodes": nodes,
            "relationships": relationships,
        }


# ====================================================================== #
#  QUICK REFERENCE — Relationship types for Klärwerk agent
# ====================================================================== #
#
#  BUILDING       Jawad → Klärwerk
#  CONTACTED      Jawad → Company (date, channel, status)
#  REPLIED        Company → Jawad (date, sentiment)
#  DECIDED        Jawad → Decision (description, reason, date)
#  TARGETS        Klärwerk → Company
#  GENERATED      Klärwerk → Document (type, date, valid_until)
#  WORKS_WITH     Jawad → Technology (e.g. Next.js, Puppeteer)
#  LEARNED        Agent → Concept
#  MENTIONS       Memory → Entity
#  PARTNER_OF     Company → Company
#  COMPETITOR_OF  Product → Product
#
# ====================================================================== #


if __name__ == "__main__":
    # ------------------------------------------------------------------ #
    #  DEMO — builds the Klärwerk knowledge graph from scratch
    # ------------------------------------------------------------------ #
    kg = KnowledgeGraph("bolt://localhost:7687", "neo4j", "12345678")

    print("--- Creating nodes ---")
    kg.create_node("Person", {"name": "Jawad", "role": "founder", "location": "Lahore"})
    kg.create_node(
        "Product", {"name": "Klärwerk", "stage": "MVP", "price": 99, "currency": "EUR"}
    )
    kg.create_node(
        "Company",
        {
            "name": "Arvana GmbH",
            "type": "lead_gen_agency",
            "market": "DACH",
            "status": "prospect",
        },
    )
    kg.create_node(
        "Company",
        {
            "name": "BizXpand",
            "type": "lead_gen_agency",
            "market": "DACH",
            "status": "prospect",
        },
    )
    kg.create_node(
        "Decision",
        {
            "name": "Ship before LangGraph",
            "reason": "preserve momentum",
            "date": "2026-03-01",
        },
    )
    kg.create_node("Technology", {"name": "Next.js", "type": "framework"})
    kg.create_node("Technology", {"name": "Puppeteer", "type": "pdf_generation"})
    print("Nodes created.")

    print("\n--- Creating relationships ---")
    kg.create_relationship("Jawad", "BUILDING", "Klärwerk")
    kg.create_relationship("Jawad", "DECIDED", "Ship before LangGraph")
    kg.create_relationship(
        "Jawad",
        "CONTACTED",
        "Arvana GmbH",
        {"date": "2026-03-17", "channel": "email", "status": "sent"},
    )
    kg.create_relationship(
        "Jawad",
        "CONTACTED",
        "BizXpand",
        {"date": "2026-03-17", "channel": "email", "status": "sent"},
    )
    kg.create_relationship("Klärwerk", "TARGETS", "Arvana GmbH")
    kg.create_relationship("Klärwerk", "WORKS_WITH", "Next.js")
    kg.create_relationship("Klärwerk", "WORKS_WITH", "Puppeteer")
    print("Relationships created.")

    print("\n--- Storing a memory ---")
    memory_id = kg.store_memory(
        text="Jawad decided to ship the LIA generator before refactoring to LangGraph to preserve momentum.",
        session_id="session_001",
        entities=[
            {"name": "Jawad", "label": "Person"},
            {"name": "Klärwerk", "label": "Product"},
        ],
    )
    print(f"Memory stored: {memory_id}")

    print("\n--- Reading a node ---")
    node = kg.read_node("Arvana GmbH")
    print(node)

    print("\n--- Reading relationships ---")
    rels = kg.read_relationships("Jawad", direction="out")
    for r in rels:
        print(f"  {r['from']} --[{r['rel']}]--> {r['to']}")

    print("\n--- Getting context for: Klärwerk ---")
    context = kg.get_context("Klärwerk")
    print(context)

    print("\n--- Updating a node ---")
    kg.update_node(
        "Arvana GmbH", {"status": "demo_scheduled", "demo_date": "2026-03-22"}
    )
    print("Updated.")

    print("\n--- Searching nodes ---")
    results = kg.search_nodes("DACH")
    for r in results:
        print(f"  {r['name']} ({r['_labels']})")

    print("\n--- Exporting graph ---")
    export = kg.export_graph()
    print(
        f"Exported {len(export['nodes'])} nodes, {len(export['relationships'])} relationships."
    )

    kg.close()
    print("\nDone.")
