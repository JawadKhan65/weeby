"""
vector_store.py
---------------
Complete Qdrant vector store for persistent agent memory.
Handles semantic search across conversations, documents,
tasks, and any text the agent needs to remember and retrieve.

Dependencies:
    pip install "qdrant-client[fastembed]" python-dotenv

Environment variables (.env):
    QDRANT_HOST=localhost
    QDRANT_PORT=6333
    QDRANT_API_KEY=          # only needed for Qdrant Cloud

Quick start:
    vs = VectorStore()
    vs.upsert("memory", "Jawad is building Klärwerk for German lead gen agencies", {"source": "conversation"})
    results = vs.search("memory", "what is Jawad building")
"""

import os
import uuid
from datetime import datetime, timezone
from dotenv import load_dotenv
from langchain.tools import tool
from qdrant_client import QdrantClient, models
from qdrant_client.models import (
    Distance,
    VectorParams,
    PointStruct,  # point structure for upsert what it do is to define the structure of the data point that will be stored in the vector database. It includes the point's ID, vector representation, and any additional payload (metadata) associated with that point.
    Filter,  # filter for search queries, allowing you to specify conditions on the metadata fields to narrow down search results.
    FieldCondition,  # used within a Filter to define a specific condition on a metadata field, such as matching a value or checking for the existence of a field.
    MatchValue,  # used within a FieldCondition to specify the value that a metadata field should match for the condition to be satisfied.
    UpdateStatus,  # represents the status of an update operation, indicating whether it was completed successfully or if there were any issues.
)

load_dotenv()


# ──────────────────────────────────────────────────────────────────── #
#  CONFIG
# ──────────────────────────────────────────────────────────────────── #

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# Each collection serves a different memory purpose.
# Add more as your agent's scope grows.
COLLECTIONS = {
    "memory": "Short and long-term conversation memory",
    "documents": "User documents, notes, files read by agent",
    "tasks": "Task history, outcomes, what worked or failed",
    "web_content": "Pages the agent visited and extracted",
    "knowledge": "Facts, decisions, learned information",
    "emails": "Email drafts, sent emails, received emails",
}


# ──────────────────────────────────────────────────────────────────── #
#  VECTOR STORE CLASS
# ──────────────────────────────────────────────────────────────────── #


class VectorStore:
    def __init__(
        self,
        host: str = None,
        port: int = None,
        api_key: str = None,
        url: str = None,
    ):

        qdrant_url = url or os.getenv("QDRANT_URL")
        qdrant_host = host or os.getenv("QDRANT_HOST", "localhost")
        qdrant_port = port or int(os.getenv("QDRANT_PORT", 6333))
        qdrant_api_key = api_key or os.getenv("QDRANT_API_KEY")

        if qdrant_url:
            self.client = QdrantClient(url=qdrant_url, api_key=qdrant_api_key)
        else:
            self.client = QdrantClient(host=qdrant_host, port=qdrant_port)

        self._ensure_collections()

    # ──────────────────────────────────────────────────────────────── #
    #  COLLECTION MANAGEMENT
    # ──────────────────────────────────────────────────────────────── #

    def _ensure_collections(self):
        """
        Create all collections if they don't exist.
        Safe to call on every startup — skips existing ones.
        """
        existing = {c.name for c in self.client.get_collections().collections}
        for name in COLLECTIONS:
            if name not in existing:
                self.client.create_collection(
                    collection_name=name,
                    vectors_config=VectorParams(
                        size=self.client.get_embedding_size(EMBEDDING_MODEL),
                        distance=Distance.COSINE,
                    ),
                )
                print(f"Created collection: {name}")

    # for avoidance of circular imports, embedding and search logic is in private methods
    def _embed_text(self, text: str) -> models.Document:
        return models.Document(
            text=text.strip().replace("\n", " "),
            model=EMBEDDING_MODEL,
        )

    def _embed_text_batch(self, texts: list[str]) -> list[models.Document]:
        return [
            models.Document(
                text=t.strip().replace("\n", " "),
                model=EMBEDDING_MODEL,
            )
            for t in texts
        ]

    def _upsert_impl(
        self,
        collection: str,
        text: str,
        metadata: dict = {},
        point_id: str = None,
    ) -> str:
        if collection not in COLLECTIONS and collection not in [
            c.name for c in self.client.get_collections().collections
        ]:
            raise ValueError(
                f"Collection '{collection}' does not exist. "
                f"Call create_collection('{collection}') first."
            )

        point_id = point_id or str(uuid.uuid4())
        vector = self._embed_text(text)

        payload = {
            "text": text,
            "created_at": datetime.now(timezone.utc).isoformat(),
            **metadata,
        }

        self.client.upsert(
            collection_name=collection,
            points=[PointStruct(id=point_id, vector=vector, payload=payload)],
        )

        return point_id

    def _search_impl(
        self,
        collection: str,
        query: str,
        top_k: int = 5,
        score_threshold: float = 0.5,
        filters: dict = None,
    ) -> list[dict]:
        query_doc = self._embed_text(query)

        qdrant_filter = None
        if filters:
            conditions = [
                FieldCondition(key=k, match=MatchValue(value=v))
                for k, v in filters.items()
            ]
            qdrant_filter = Filter(must=conditions)

        results = self.client.query_points(
            collection_name=collection,
            query=query_doc,
            limit=top_k,
            score_threshold=score_threshold,
            query_filter=qdrant_filter,
            with_payload=True,
        ).points

        return [
            {
                "id": str(r.id),
                "score": round(r.score, 4),
                "text": r.payload.get("text", ""),
                "metadata": {k: v for k, v in r.payload.items() if k != "text"},
            }
            for r in results
        ]

    def _search_many_impl(
        self,
        collections: list[str],
        query: str,
        top_k: int = 3,
        score_threshold: float = 0.5,
    ) -> dict[str, list[dict]]:
        return {
            col: self._search_impl(
                col,
                query,
                top_k=top_k,
                score_threshold=score_threshold,
            )
            for col in collections
        }

    @tool
    def create_collection(self, name: str, description: str = "") -> bool:
        """
        Create a new custom collection.

        Example:
            vs.create_collection("klarwerk_leads", "Potential clients for Klärwerk")
        """
        existing = {c.name for c in self.client.get_collections().collections}
        if name in existing:
            print(f"Collection '{name}' already exists.")
            return False

        self.client.create_collection(
            collection_name=name,
            vectors_config=VectorParams(
                size=self.client.get_embedding_size(EMBEDDING_MODEL),
                distance=Distance.COSINE,
            ),
        )
        COLLECTIONS[name] = description
        return True

    @tool
    def delete_collection(self, name: str, confirm: str = "") -> bool:
        """
        Delete a collection and ALL its data permanently.
        Requires confirm="YES_DELETE" to execute.

        Example:
            vs.delete_collection("web_content", confirm="YES_DELETE")
        """
        if confirm != "YES_DELETE":
            print("Aborted. Pass confirm='YES_DELETE' to proceed.")
            return False

        self.client.delete_collection(name)
        COLLECTIONS.pop(name, None)
        return True

    @tool
    def list_collections(self) -> list[dict]:
        """
        List all collections with their point counts.

        Example:
            vs.list_collections()
        """
        collections = self.client.get_collections().collections
        result = []
        for c in collections:
            info = self.client.get_collection(c.name)
            result.append(
                {
                    "name": c.name,
                    "description": COLLECTIONS.get(c.name, ""),
                    "points_count": info.points_count,
                }
            )
        return result

    # ──────────────────────────────────────────────────────────────── #
    #  EMBEDDING
    # ──────────────────────────────────────────────────────────────── #
    @tool
    def embed(self, text: str) -> models.Document:
        """
        Wrap text as a Qdrant FastEmbed document.
        Called internally before every upsert and search.
        """
        return self._embed_text(text)

    @tool
    def embed_batch(self, texts: list[str]) -> list[models.Document]:
        """
        Wrap multiple texts as Qdrant FastEmbed documents.

        Example:
            vectors = vs.embed_batch(["text one", "text two", "text three"])
        """
        return self._embed_text_batch(texts)

    # ──────────────────────────────────────────────────────────────── #
    #  UPSERT (create or update)
    # ──────────────────────────────────────────────────────────────── #
    @tool
    def upsert(
        self,
        collection: str,
        text: str,
        metadata: dict = {},
        point_id: str = None,
    ) -> str:
        """
        Store a piece of text with metadata in a collection.
        If point_id already exists, it is overwritten.

        Args:
            collection : Collection name (must exist in COLLECTIONS)
            text       : The text to embed and store
            metadata   : Any extra data to store alongside the vector
            point_id   : Optional fixed ID. Auto-generated UUID if not provided.

        Returns:
            The point_id of the stored entry.

        Example:
            vs.upsert("memory",
                "Jawad decided to ship Klärwerk before LangGraph refactor",
                metadata={
                    "source": "conversation",
                    "session_id": "sess_001",
                    "timestamp": "2026-03-17T14:00:00",
                    "tags": ["klarwerk", "decision"]
                }
            )
        """
        return self._upsert_impl(collection, text, metadata, point_id)

    @tool
    def upsert_batch(
        self,
        collection: str,
        entries: list[dict],
    ) -> list[str]:
        """
        Store multiple entries in one operation. Much faster than
        calling upsert() in a loop for large sets.

        Args:
            collection : Collection name
            entries    : List of {"text": str, "metadata": dict, "id": str (optional)}

        Returns:
            List of point IDs.

        Example:
            vs.upsert_batch("emails", [
                {"text": "Email to Arvana GmbH about GDPR tool", "metadata": {"to": "info@arvana.de", "status": "sent"}},
                {"text": "Email to BizXpand about LIA documents", "metadata": {"to": "info@bizxpand.de", "status": "draft"}},
            ])
        """
        texts = [e["text"] for e in entries]
        vectors = self._embed_text_batch(texts)
        ids = [e.get("id", str(uuid.uuid4())) for e in entries]
        now = datetime.now(timezone.utc).isoformat()

        points = [
            PointStruct(
                id=ids[i],
                vector=vectors[i],
                payload={
                    "text": entries[i]["text"],
                    "created_at": now,
                    **entries[i].get("metadata", {}),
                },
            )
            for i in range(len(entries))
        ]

        self.client.upsert(collection_name=collection, points=points)
        return ids

    # ──────────────────────────────────────────────────────────────── #
    #  SEARCH
    # ──────────────────────────────────────────────────────────────── #

    @tool
    def search(
        self,
        collection: str,
        query: str,
        top_k: int = 5,
        score_threshold: float = 0.5,
        filters: dict = None,
    ) -> list[dict]:
        """
        Semantic search — find the most relevant stored entries
        for a given query.

        Args:
            collection      : Collection to search in
            query           : Natural language query
            top_k           : How many results to return (default 5)
            score_threshold : Minimum similarity score 0-1 (default 0.5)
            filters         : Optional exact-match filters on metadata fields

        Returns:
            List of dicts with: text, score, metadata, id

        Example:
            # Simple search
            results = vs.search("memory", "what did Jawad decide about architecture")

            # With filters
            results = vs.search("emails", "GDPR compliance",
                filters={"status": "sent"})

            # Retrieve more results
            results = vs.search("knowledge", "lead generation Germany", top_k=10)
        """
        return self._search_impl(
            collection=collection,
            query=query,
            top_k=top_k,
            score_threshold=score_threshold,
            filters=filters,
        )

    @tool
    def search_many(
        self,
        collections: list[str],
        query: str,
        top_k: int = 3,
        score_threshold: float = 0.5,
    ) -> dict[str, list[dict]]:
        """
        Search across multiple collections simultaneously.
        Useful for building full context before an LLM call.

        Returns:
            Dict mapping collection name to its results.

        Example:
            context = vs.search_many(
                ["memory", "tasks", "emails"],
                query="Arvana GmbH outreach",
                top_k=3
            )
            # context["memory"]  → recent decisions about Arvana
            # context["tasks"]   → tasks involving Arvana
            # context["emails"]  → emails sent to Arvana
        """
        return self._search_many_impl(
            collections=collections,
            query=query,
            top_k=top_k,
            score_threshold=score_threshold,
        )

    @tool
    def get_context_for_prompt(
        self,
        query: str,
        collections: list[str] = None,
        top_k: int = 3,
        score_threshold: float = 0.5,
    ) -> str:
        """
        High-level function — search across collections and return
        a formatted string ready to inject into a Claude system prompt.

        This is the function the agent calls before every LLM request.

        Args:
            query       : Current user input or task description
            collections : Which collections to search (default: all)
            top_k       : Results per collection
            score_threshold : Minimum relevance score

        Returns:
            Formatted context string for system prompt injection.

        Example:
            context = vs.get_context_for_prompt(
                "Find the CEO email for Arvana GmbH",
                collections=["memory", "tasks", "emails"]
            )
        """
        cols = collections or list(COLLECTIONS.keys())
        all_results = self._search_many_impl(cols, query, top_k, score_threshold)

        sections = []
        for col, results in all_results.items():
            if not results:
                continue
            section_lines = [f"[{col.upper()}]"]
            for r in results:
                section_lines.append(f"  • {r['text']}  (relevance: {r['score']})")
            sections.append("\n".join(section_lines))

        if not sections:
            return "No relevant context found in memory."

        return (
            "=== Relevant memory ===\n"
            + "\n\n".join(sections)
            + "\n=== End of memory ==="
        )

    # ──────────────────────────────────────────────────────────────── #
    #  READ (by ID)
    # ──────────────────────────────────────────────────────────────── #
    @tool
    def get(self, collection: str, point_id: str) -> dict | None:
        """
        Retrieve a specific entry by its ID.

        Example:
            entry = vs.get("memory", "abc123-...")
        """
        results = self.client.retrieve(
            collection_name=collection,
            ids=[point_id],
            with_payload=True,
            with_vectors=False,
        )
        if not results:
            return None

        r = results[0]
        return {
            "id": str(r.id),
            "text": r.payload.get("text", ""),
            "metadata": {k: v for k, v in r.payload.items() if k != "text"},
        }

    @tool
    def list_recent(
        self,
        collection: str,
        limit: int = 20,
        filters: dict = None,
    ) -> list[dict]:
        """
        Retrieve recent entries by scroll (no query needed).
        Useful for reviewing what the agent has stored.

        Example:
            vs.list_recent("memory", limit=10)
            vs.list_recent("emails", filters={"status": "sent"})
        """
        qdrant_filter = None
        if filters:
            conditions = [
                FieldCondition(key=k, match=MatchValue(value=v))
                for k, v in filters.items()
            ]
            qdrant_filter = Filter(must=conditions)

        results, _ = self.client.scroll(
            collection_name=collection,
            scroll_filter=qdrant_filter,
            limit=limit,
            with_payload=True,
            with_vectors=False,
        )

        return [
            {
                "id": str(r.id),
                "text": r.payload.get("text", ""),
                "metadata": {k: v for k, v in r.payload.items() if k != "text"},
            }
            for r in results
        ]

    # ──────────────────────────────────────────────────────────────── #
    #  UPDATE
    # ──────────────────────────────────────────────────────────────── #

    @tool
    def update_metadata(
        self,
        collection: str,
        point_id: str,
        metadata: dict,
    ) -> bool:
        """
        Update only the metadata (payload) of an existing entry
        without re-embedding the text.

        Example:
            vs.update_metadata("emails", point_id, {"status": "replied", "reply_date": "2026-03-20"})
        """
        result = self.client.set_payload(
            collection_name=collection,
            payload=metadata,
            points=[point_id],
        )
        return result.status == UpdateStatus.COMPLETED

    @tool
    def update_text(
        self,
        collection: str,
        point_id: str,
        new_text: str,
        metadata: dict = {},
    ) -> bool:
        """
        Update the text of an existing entry — re-embeds the text.
        Preserves the same point_id.

        Example:
            vs.update_text("tasks", point_id, "Task completed successfully after 3 retries")
        """
        self._upsert_impl(collection, new_text, metadata, point_id=point_id)
        return True

    # ──────────────────────────────────────────────────────────────── #
    #  DELETE
    # ──────────────────────────────────────────────────────────────── #
    @tool
    def delete(self, collection: str, point_id: str) -> bool:
        """
        Delete a single entry by ID.

        Example:
            vs.delete("memory", "abc123-...")
        """
        self.client.delete(
            collection_name=collection,
            points_selector=[point_id],
        )
        return True

    @tool
    def delete_many(self, collection: str, point_ids: list[str]) -> int:
        """
        Delete multiple entries by ID.

        Example:
            vs.delete_many("web_content", ["id1", "id2", "id3"])
        """
        self.client.delete(
            collection_name=collection,
            points_selector=point_ids,
        )
        return len(point_ids)

    @tool
    def delete_by_filter(
        self,
        collection: str,
        filters: dict,
        confirm: str = "",
    ) -> bool:
        """
        Delete all entries matching a metadata filter.
        Requires confirm="YES_DELETE" to execute.

        Example:
            vs.delete_by_filter("web_content",
                {"session_id": "sess_001"},
                confirm="YES_DELETE"
            )
        """
        if confirm != "YES_DELETE":
            print("Aborted. Pass confirm='YES_DELETE' to proceed.")
            return False

        conditions = [
            FieldCondition(key=k, match=MatchValue(value=v)) for k, v in filters.items()
        ]
        self.client.delete(
            collection_name=collection,
            points_selector=Filter(must=conditions),
        )
        return True

    @tool
    def wipe_collection(self, collection: str, confirm: str = "") -> bool:
        """
        Delete ALL entries in a collection but keep the collection itself.
        Requires confirm="YES_WIPE" to execute.

        Example:
            vs.wipe_collection("web_content", confirm="YES_WIPE")
        """
        if confirm != "YES_WIPE":
            print("Aborted. Pass confirm='YES_WIPE' to proceed.")
            return False

        self.client.delete_collection(collection)
        self.client.create_collection(
            collection_name=collection,
            vectors_config=VectorParams(
                size=self.client.get_embedding_size(EMBEDDING_MODEL),
                distance=Distance.COSINE,
            ),
        )
        return True

    # ──────────────────────────────────────────────────────────────── #
    #  STATS
    # ──────────────────────────────────────────────────────────────── #
    @tool
    def stats(self, collection: str = None) -> dict:
        """
        Get stats for one or all collections.

        Example:
            vs.stats()              # all collections
            vs.stats("memory")      # just memory
        """
        if collection:
            info = self.client.get_collection(collection)
            return {
                "collection": collection,
                "points_count": info.points_count,
                "status": str(info.status),
            }

        result = {}
        for name in COLLECTIONS:
            try:
                info = self.client.get_collection(name)
                result[name] = {
                    "points_count": info.points_count,
                    "status": str(info.status),
                }
            except Exception:
                result[name] = {"error": "not found"}
        return result


# ──────────────────────────────────────────────────────────────── #
#  AGENT MEMORY HELPER — high-level wrapper for agent use
# ──────────────────────────────────────────────────────────────── #


class AgentMemory:
    """
    Simplified interface for the browser agent.
    Wraps VectorStore with opinionated defaults for
    the most common agent memory operations.

    Usage:
        mem = AgentMemory()
        mem.remember("Jawad wants me to find CEO emails for German agencies")
        mem.remember_task("searched linkedin for Arvana GmbH CEO", status="done", result="found: ceo@arvana.de")
        mem.remember_page("https://arvana.de/contact", "Contact page with email info@arvana.de")

        context = mem.recall("who should I contact at Arvana")
    """

    def __init__(self):
        self.vs = VectorStore()

    @tool
    def remember(
        self,
        text: str,
        session_id: str = "default",
        tags: list[str] = [],
    ) -> str:
        """Store a general memory — conversation, decision, fact."""
        return self.vs.upsert(
            "memory",
            text,
            {
                "session_id": session_id,
                "tags": tags,
                "timestamp": datetime.now(timezone.utc).isoformat(),
            },
        )

    @tool
    def remember_task(
        self,
        description: str,
        status: str,
        result: str = "",
        url: str = "",
        tags: list[str] = [],
    ) -> str:
        """Store a completed or failed task with its outcome."""
        return self.vs.upsert(
            "tasks",
            description,
            {
                "status": status,  # done | failed | paused | blocked
                "result": result,
                "url": url,
                "tags": tags,
                "timestamp": datetime.now(timezone.utc).isoformat(),
            },
        )

    def remember_page(
        self,
        url: str,
        content: str,
        extracted_data: dict = {},
    ) -> str:
        """Store content extracted from a web page."""
        return self.vs.upsert(
            "web_content",
            content,
            {
                "url": url,
                "extracted_data": str(extracted_data),
                "timestamp": datetime.now(timezone.utc).isoformat(),
            },
        )

    @tool
    def remember_email(
        self,
        subject: str,
        body: str,
        to: str,
        status: str = "draft",
    ) -> str:
        """Store an email the agent drafted or sent."""
        return self.vs.upsert(
            "emails",
            f"{subject}\n\n{body}",
            {
                "subject": subject,
                "to": to,
                "status": status,  # draft | sent | replied
                "timestamp": datetime.now(timezone.utc).isoformat(),
            },
        )

    @tool
    def recall(
        self,
        query: str,
        top_k: int = 4,
    ) -> str:
        """
        Retrieve relevant context for an agent query.
        Returns formatted string for system prompt injection.
        """
        return self.vs.get_context_for_prompt(
            query,
            collections=["memory", "tasks", "emails", "web_content", "knowledge"],
            top_k=top_k,
            score_threshold=0.45,
        )

    @tool
    def recall_tasks_like(self, description: str, top_k: int = 5) -> list[dict]:
        """Find similar past tasks — helps agent avoid repeating failed approaches."""
        return self.vs.search("tasks", description, top_k=top_k, score_threshold=0.5)

    @tool
    def recall_page(self, url_or_topic: str, top_k: int = 3) -> list[dict]:
        """Find pages the agent has visited on a topic."""
        return self.vs.search("web_content", url_or_topic, top_k=top_k)


# ──────────────────────────────────────────────────────────────── #
#  DEMO
# ──────────────────────────────────────────────────────────────── #

if __name__ == "__main__":
    print("=== VectorStore Demo ===\n")

    vs = VectorStore()

    print("--- Collection stats (before) ---")
    for name, stat in vs.stats().items():
        print(f"  {name}: {stat.get('points_count', 0)} points")

    print("\n--- Upserting entries ---")

    id1 = vs.upsert(
        "memory",
        "Jawad decided to ship Klärwerk before refactoring to LangGraph to preserve momentum",
        {
            "session_id": "sess_001",
            "tags": ["klarwerk", "decision"],
            "timestamp": "2026-03-17T10:00:00",
        },
    )
    id2 = vs.upsert(
        "memory",
        "The 83 days bug was caused by Claude converting 90 days to business days — fixed with placeholder token",
        {
            "session_id": "sess_001",
            "tags": ["klarwerk", "bug", "fix"],
            "timestamp": "2026-03-17T11:00:00",
        },
    )
    id3 = vs.upsert(
        "tasks",
        "Searched Arvana GmbH contact page for CEO email address",
        {
            "status": "done",
            "result": "found info@arvana-gmbh.de",
            "url": "https://arvana-gmbh.de/contact",
            "timestamp": "2026-03-17T12:00:00",
        },
    )
    id4 = vs.upsert(
        "emails",
        "GDPR compliance tool for lead gen agencies — Interessenabwägung auto-generated in 2 minutes",
        {
            "to": "info@arvana-gmbh.de",
            "subject": "GDPR documentation for your B2B campaigns",
            "status": "sent",
            "timestamp": "2026-03-17T13:00:00",
        },
    )
    id5 = vs.upsert(
        "knowledge",
        "German UWG § 7 requires documented Legitimate Interest Assessment for all B2B cold outreach campaigns",
        {
            "category": "legal",
            "market": "Germany",
            "tags": ["gdpr", "uwg", "compliance"],
        },
    )
    print("  Stored 5 entries across memory, tasks, emails, knowledge")

    print("\n--- Semantic search ---")
    results = vs.search("memory", "what architecture decisions were made")
    for r in results:
        print(f"  [{r['score']}] {r['text'][:80]}...")

    print("\n--- Search with filter ---")
    results = vs.search("tasks", "find email", filters={"status": "done"})
    for r in results:
        print(f"  [{r['score']}] {r['text'][:80]}...")

    print("\n--- Search across multiple collections ---")
    multi = vs.search_many(
        ["memory", "emails", "knowledge"], "GDPR compliance Germany", top_k=2
    )
    for col, res in multi.items():
        print(f"  {col}:")
        for r in res:
            print(f"    [{r['score']}] {r['text'][:70]}...")

    print("\n--- Full context for agent prompt ---")
    context = vs.get_context_for_prompt("What do I know about Arvana GmbH outreach?")
    print(context[:500] + "...")

    print("\n--- Update metadata ---")
    vs.update_metadata("emails", id4, {"status": "replied", "reply_date": "2026-03-20"})
    entry = vs.get("emails", id4)
    print(f"  Email status now: {entry['metadata'].get('status')}")

    print("\n--- AgentMemory high-level interface ---")
    mem = AgentMemory()
    mem.remember(
        "Jawad prefers direct communication with no flattery", tags=["user_pref"]
    )
    mem.remember_task(
        "Visited BizXpand contact page",
        status="done",
        result="email: info@bizxpand.de",
        url="https://bizxpand.de/contact",
    )
    context = mem.recall("what do I know about contacting German agencies")
    print(context[:400] + "...")

    print("\n--- Collection stats (after) ---")
    for name, stat in vs.stats().items():
        print(f"  {name}: {stat.get('points_count', 0)} points")

    print("\nDone.")
