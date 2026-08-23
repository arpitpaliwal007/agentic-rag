import pytest

from agentic_rag.agent.tools import (
    ToolRegistry,
    make_calculator_tool,
    make_sql_tool,
    safe_eval,
)


def test_calculator_evaluates_arithmetic():
    assert safe_eval("(14 * 0.9) / 3") == pytest.approx(4.2)
    assert safe_eval("sqrt(16) + round(2.6)") == pytest.approx(7.0)


@pytest.mark.parametrize(
    "expression",
    [
        "__import__('os').system('ls')",
        "open('/etc/passwd').read()",
        "[].__class__.__mro__",
        "9**9**9",
        "exec('x=1')",
    ],
)
def test_calculator_refuses_dangerous_input(expression):
    with pytest.raises((ValueError, SyntaxError)):
        safe_eval(expression)


def test_tool_wraps_errors_instead_of_raising():
    tool = make_calculator_tool()
    result = tool(expression="import os")
    assert result.error and not result.content


def test_sql_tool_blocks_writes(tmp_path):
    import sqlite3

    db = tmp_path / "t.db"
    connection = sqlite3.connect(db)
    connection.execute("create table t (a int)")
    connection.execute("insert into t values (1)")
    connection.commit()
    connection.close()

    tool = make_sql_tool(db)
    assert "a" in tool(query="select * from t").content
    assert tool(query="drop table t").error
    assert tool(query="update t set a = 2").error


def test_registry_exposes_openai_specs():
    registry = ToolRegistry([make_calculator_tool()])
    spec = registry.specs()[0].to_openai()
    assert spec["type"] == "function"
    assert spec["function"]["name"] == "calculator"
    assert "expression" in spec["function"]["parameters"]["properties"]


def test_search_tool_returns_chunks(retriever):
    from agentic_rag.agent.tools import make_search_tool

    result = make_search_tool(retriever)(query="cross encoder reranking")
    assert result.chunks
    assert "[S1]" in result.content
