"""Smoke tests for the MCP tool wrappers.

We can't easily spin up a full MCP client/server pair in pytest, but we CAN
verify:
  - The server module imports cleanly (catches stupid syntax / import errors).
  - The registered tools / resource / prompt names match what we expect.
  - The FastMCP server object is wired up.

End-to-end correctness gets verified by running the server against Claude
Desktop or `mcp dev` interactively — see mcp/README.md.
"""
from __future__ import annotations


def test_server_imports_and_registers_expected_surface():
    from caselaw_mcp import server

    # FastMCP exposes a private list of tools; we test by name rather than
    # poking at internals more than necessary.
    tool_names = {t.name for t in server.mcp._tool_manager._tools.values()}
    assert tool_names == {"search_caselaw", "ask_caselaw", "rewrite_legal_query"}, tool_names

    prompt_names = {p.name for p in server.mcp._prompt_manager._prompts.values()}
    assert "legal_research" in prompt_names

    # The resource is templated, registered under the template manager.
    template_uris = {
        t.uri_template for t in server.mcp._resource_manager._templates.values()
    }
    assert any("caselaw://chunk/" in uri for uri in template_uris), template_uris


def test_tool_docstrings_present():
    """Every tool needs a good description — that's what Claude reads to decide
    when to call it. Missing docstrings = unusable tools."""
    from caselaw_mcp import server

    for tool in server.mcp._tool_manager._tools.values():
        assert tool.description, f"Tool {tool.name} has no description"
        assert len(tool.description) > 50, f"Tool {tool.name} description too short"
