from langchain_core.messages import ToolMessage
from langchain_core.output_parsers import StrOutputParser


MAX_MCP_TOOL_ROUNDS = 5


async def generate_answer(prompt, values, llm, tools):

    messages = prompt.format_messages(**values)

    if not tools:

        return await (prompt | llm | StrOutputParser()).ainvoke(values)

    tools_by_name = {tool.name: tool for tool in tools}

    if len(tools_by_name) != len(tools):

        raise ValueError("MCP tool names must be unique.")

    model = llm.bind_tools(tools)

    for tool_round in range(MAX_MCP_TOOL_ROUNDS + 1):

        response = await model.ainvoke(messages)
        messages.append(response)

        if not response.tool_calls:

            return StrOutputParser().invoke(response)

        if tool_round == MAX_MCP_TOOL_ROUNDS:

            break

        for tool_call in response.tool_calls:

            tool = tools_by_name.get(tool_call["name"])

            if tool is None:

                raise ValueError(
                    f"The model requested an unknown MCP tool: "
                    f"{tool_call['name']}"
                )

            tool_result = await tool.ainvoke(tool_call["args"])

            messages.append(
                ToolMessage(
                    content=str(tool_result),
                    tool_call_id=tool_call["id"]
                )
            )

    raise RuntimeError(
        f"MCP tool call limit ({MAX_MCP_TOOL_ROUNDS}) reached."
    )
