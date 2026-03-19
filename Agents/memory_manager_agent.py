from Memory import KnowledgeGraph, VectorStore
from langchain.agents import create_agent
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.tools import StructuredTool
from dotenv import load_dotenv
from os import getenv
from utils import print_agent_result
from prompts import get_prompt_memory_manager

load_dotenv()
api_key = getenv("GEMINI_API_KEY")


vs = VectorStore(
    host=getenv("QDRANT_HOST", "localhost"), port=int(getenv("QDRANT_PORT", 6333))
)
kg = KnowledgeGraph(
    uri=getenv("NEO4J_URI", "bolt://localhost:7687"),
    user=getenv("NEO4J_USER", "neo4j"),
    password=getenv("NEO4J_PASSWORD", "password"),
)
tools = [
    vs.create_collection,
    vs.delete_collection,
    vs.list_collections,
    vs.embed,
    vs.embed_batch,
    vs.upsert,
    vs.upsert_batch,
    vs.search,
    vs.search_many,
    vs.get_context_for_prompt,
    vs.get,
    vs.list_recent,
    vs.update_metadata,
    vs.update_text,
    vs.delete,
    vs.delete_many,
    vs.delete_by_filter,
    vs.wipe_collection,
    vs.stats,
    kg.create_node,
    kg.read_node,
    kg.update_node,
    kg.delete_node,
    kg.list_nodes,
    kg.create_relationship,
    kg.read_relationships,
    kg.update_relationship,
    kg.delete_relationship,
    kg.store_memory,
    kg.read_memories,
    kg.delete_memory,
    kg.get_context,
    kg.search_nodes,
    kg.bulk_create_nodes,
    kg.wipe_all,
    kg.export_graph,
]


def _rebind_structured_tool(tool_obj: object) -> object:
    """Rebuild class tools with bound methods so Gemini schema has no `self` field."""
    if not isinstance(tool_obj, StructuredTool):  # if its not Tool
        return tool_obj

    raw_func = getattr(tool_obj, "func", None)  # extract function
    if raw_func is None:
        return tool_obj

    # name of class the function belongs to
    qualname = getattr(raw_func, "__qualname__", "")
    if qualname.startswith("VectorStore."):
        instance = vs
    elif qualname.startswith("KnowledgeGraph."):
        instance = kg
    else:
        return tool_obj

    bound_func = raw_func.__get__(instance, instance.__class__)

    return StructuredTool.from_function(
        func=bound_func,
        name=tool_obj.name,
        description=tool_obj.description,
        return_direct=getattr(tool_obj, "return_direct", False),
        infer_schema=True,
    )


tools = [_rebind_structured_tool(tool_obj) for tool_obj in tools]

llm = ChatGoogleGenerativeAI(
    model=getenv("GEMINI_MODEL", "gemini-2.0-flash"),
    api_key=api_key,
    temperature=0.7,
)

memory_manager_agent = create_agent(
    model=llm, tools=tools, system_prompt=get_prompt_memory_manager()
)

if __name__ == "__main__":
    result = memory_manager_agent.invoke(
        {
            "messages": [
                {
                    "role": "user",
                    "content": "Store a memory that I had a great meeting with Alice about the new project. Then retrieve recent memories about Alice and summarize them.",
                }
            ]
        }
    )
    print_agent_result(result)
