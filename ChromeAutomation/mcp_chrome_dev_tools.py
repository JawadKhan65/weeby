import asyncio
from langchain_mcp_adapters.client import MultiServerMCPClient


async def get_chrome_dev_tools():
    # Use the --browser-url flag to "hook" into your specific profile instance
    client = MultiServerMCPClient(
        {
            "chrome-devtools": {
                "command": "npx",
                "args": [
                    "-y",
                    "chrome-devtools-mcp@latest",
                    "--browser-url=http://127.0.0.1:9222",  # Connects to the profile you launched
                ],
                "transport": "stdio",
            }
        }
    )

    # The agent now has full access to the cookies/history of "Profile 1"
    tools = await client.get_tools()

    print(
        f"[log] Connected to profile via port 9222. Available tools: {[t.name for t in tools]}"
    )
    return tools


if __name__ == "__main__":
    asyncio.run(get_chrome_dev_tools())
