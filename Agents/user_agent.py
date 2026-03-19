from os import getenv
from typing import Any

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.tools import StructuredTool
from langchain_google_genai import ChatGoogleGenerativeAI
from pymongo import MongoClient


class UserDataStore:
    """Read-only access to user key-value data in MongoDB."""

    def __init__(
        self,
        uri: str,
        database: str = "weeby",
        collection: str = "data",
    ):
        self.client = MongoClient(uri)
        self.db = self.client[database]
        self.collection = self.db[collection]

    @tool
    def get_value(self, key: str) -> dict:
        """Get a value by key from the `data` collection.

        The document format is dynamic. By convention, this tool looks for:
        - {"key": "<key>", "value": <any>}
        If `value` is absent, it returns the full document.
        """
        doc = self.collection.find_one({"key": key}, {"_id": 0})
        if not doc:
            return {"found": False, "key": key}

        if "value" in doc:
            return {"found": True, "key": key, "value": doc.get("value")}

        return {"found": True, "key": key, "document": doc}

    @tool
    def get_data(
        self, filters: dict | None = None, limit: int = 20
    ) -> list[dict[str, Any]]:
        """Read documents from the `data` collection with optional filters.

        This is read-only and supports dynamic schema.
        """
        query = filters or {}
        docs = self.collection.find(query, {"_id": 0}).limit(max(1, min(limit, 200)))
        return list(docs)

    @tool
    def list_keys(self, limit: int = 200) -> list[str]:
        """List available keys from the `data` collection."""
        docs = self.collection.find(
            {"key": {"$exists": True}}, {"_id": 0, "key": 1}
        ).limit(max(1, min(limit, 1000)))
        return [d.get("key") for d in docs if d.get("key")]


load_dotenv()

mongo_uri = getenv("MONGODB_URI", "mongodb://localhost:27017")
mongo_db = getenv("MONGODB_DB", "weeby")
mongo_collection = getenv("MONGODB_DATA_COLLECTION", "data")

api_key = getenv("GEMINI_API_KEY")
llm = ChatGoogleGenerativeAI(
    model=getenv("GEMINI_MODEL", "gemini-2.0-flash"),
    api_key=api_key,
    temperature=0.2,
)

user_data_store = UserDataStore(
    uri=mongo_uri,
    database=mongo_db,
    collection=mongo_collection,
)


def _rebind_structured_tool(tool_obj: object) -> object:
    if not isinstance(tool_obj, StructuredTool):
        return tool_obj

    raw_func = getattr(tool_obj, "func", None)
    if raw_func is None:
        return tool_obj

    bound_func = raw_func.__get__(user_data_store, user_data_store.__class__)
    return StructuredTool.from_function(
        func=bound_func,
        name=tool_obj.name,
        description=tool_obj.description,
        return_direct=getattr(tool_obj, "return_direct", False),
        infer_schema=True,
    )


tools = [
    user_data_store.get_value,
    user_data_store.get_data,
    user_data_store.list_keys,
]
tools = [_rebind_structured_tool(tool_obj) for tool_obj in tools]

user_agent = create_agent(
    model=llm,
    tools=tools,
    system_prompt=(
        "You are a read-only user data assistant. "
        "Use MongoDB tools to fetch user data from the `data` collection. "
        "Never write, update, or delete data. "
        "If data is missing, report it clearly."
    ),
)


if __name__ == "__main__":
    result = user_agent.invoke(
        {
            "messages": [
                {
                    "role": "user",
                    "content": "List available keys, then fetch value for key 'user_email'.",
                }
            ]
        }
    )
    print(result)
