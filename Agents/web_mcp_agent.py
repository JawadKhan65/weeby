import asyncio
import os
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_openrouter import ChatOpenRouter
from utils import print_agent_result
from ChromeAutomation import get_chrome_dev_tools, launch_chrome_profile
from prompts import get_prompt_web_mcp

# Load environment variables from .env file
load_dotenv()
# Get the OpenRouter API key from environment variables
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")


async def main() -> None:
    llm = ChatOpenRouter(
        model="nvidia/nemotron-3-super-120b-a12b:free",
        api_key=OPENROUTER_API_KEY,
        temperature=0.7,
    )

    print("[log] Invoking the Internet Surfer Agent...")
    chrome_profile = os.getenv("CHROME_PROFILE", "MCPProfile")
    launch_chrome_profile(chrome_profile, debugging_port=9222)
    print(
        "[log] Chrome launched and connected to DevTools. Agent is now executing instructions..."
    )

    tools = await get_chrome_dev_tools()
    agent = create_agent(
        model=llm,
        tools=tools,
        system_prompt=get_prompt_web_mcp(),
    )
    print("[log] Agent created with access to Chrome DevTools. Executing task...")
    while True:
        query = input("Enter a search query for the agent (or 'exit' to quit): ")
        if query.lower() == "exit":
            print("[log] Exiting...")
            break
        result = await agent.ainvoke(
            {
                "messages": [
                    {
                        "role": "user",
                        "content": query,
                    }
                ]
            }
        )
        print_agent_result(result)


if __name__ == "__main__":
    asyncio.run(main())
