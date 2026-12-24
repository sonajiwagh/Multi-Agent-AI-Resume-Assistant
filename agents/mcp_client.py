import json
import os


async def invoke_with_mcp(graph, state):

    mcp_servers_json = os.getenv("MCP_SERVERS_JSON", "").strip()

    if not mcp_servers_json:

        return await graph.ainvoke({
            **state,
            "mcp_tools": []
        })

    try:

        config = json.loads(mcp_servers_json)

    except json.JSONDecodeError as error:

        raise ValueError(
            "MCP_SERVERS_JSON must contain valid JSON."
        ) from error

    if (
        not isinstance(config, dict)
        or not isinstance(config.get("mcpServers"), dict)
        or not config["mcpServers"]
    ):

        raise ValueError(
            'MCP_SERVERS_JSON must contain a non-empty "mcpServers" object.'
        )

    from langchain.mcp import MCPAdapter

    async with MCPAdapter(config) as adapter:

        tools = await adapter.list_tools()

        if not tools:

            raise RuntimeError(
                "The configured MCP servers did not provide any tools."
            )

        return await graph.ainvoke({
            **state,
            "mcp_tools": tools
        })
