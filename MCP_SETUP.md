# Connect MCP tools to the resume assistant

The app can connect to one or more trusted MCP servers. Their tools are
available to the resume, skills, and experience agents when those agents need
information beyond the uploaded resumes.

## Install

Install the project's regular dependencies, then the optional MCP integration:

```powershell
python -m pip install -r requirements.txt
python -m pip install -r requirements-mcp.txt
```

## Configure a server

Set `MCP_SERVERS_JSON` in the same environment used to launch Streamlit. For
example, to connect to a local MCP server using stdio:

```powershell
$env:MCP_SERVERS_JSON = '{"mcpServers":{"local-tools":{"command":"python","args":["C:\\tools\\my_mcp_server.py"]}}}'
streamlit run app.py
```

For a Streamable HTTP MCP server, use its MCP endpoint URL instead:

```powershell
$env:MCP_SERVERS_JSON = '{"mcpServers":{"my-tools":{"url":"http://localhost:8000/mcp"}}}'
streamlit run app.py
```

The value must be valid JSON with a non-empty `mcpServers` object. LangChain's
MCP adapter accepts standard server entries such as `command`/`args` for stdio
and `url` for Streamable HTTP. Add additional named entries to connect to
multiple servers.

Only configure MCP servers you trust. A stdio server runs as a subprocess with
the app user's permissions. Keep credentials out of source control and use
environment variables or local `.env` configuration for secrets.
