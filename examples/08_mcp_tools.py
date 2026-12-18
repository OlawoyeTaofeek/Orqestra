"""Give an agent the tools of an MCP server.

    python examples/08_mcp_tools.py

Needs OPENAI_API_KEY (or change the model). The server here is a small local program in examples/servers; any MCP
server works the same way, for example:

    oq.mcp.stdio("npx", ["-y", "@modelcontextprotocol/server-filesystem", "./docs"])
    oq.mcp.http("https://example.com/mcp", headers={"Authorization": f"Bearer {token}"})
"""

import sys
from pathlib import Path

import orqestra as oq

SERVER = Path(__file__).parent / "servers" / "shop_stock_server.py"


def main(llm: oq.LLM) -> None:
    stock = oq.mcp.stdio(sys.executable, [str(SERVER)], name="stock")  # started on first use
    agent = oq.Agent(
        llm,
        instructions="You answer questions about the shop's stock. Check with the stock tool; never guess. Be brief.",
        tools=[stock],
        model_settings={"max_tokens": 1500},
    )

    try:
        result = agent.run("Do you have rice, and how much?")
    finally:
        agent.close()  # stops the server program

    print("Tools from the MCP server:", ", ".join(e.call.name for e in result.executions))
    print("Answer:", result.text.strip())


if __name__ == "__main__":
    main(oq.LLM("openai:gpt-4o-mini"))
