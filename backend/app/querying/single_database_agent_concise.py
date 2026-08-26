from __future__ import annotations

import json
from fnmatch import fnmatch
from typing import Any, Callable

from ..errors import PipelineStageError
from ..mcp_runtime.client import LocalMcpClient
from ..model_client import ModelClient
from ..skills import SkillDefinition


class SingleDatabaseAgent:
    """让模型通过MCP工具完成单数据库查询。"""

    def __init__(
        self,
        model_client: ModelClient,
        mcp_client_factory: Callable[[dict[str, Any]], LocalMcpClient],
        skill: SkillDefinition,
        max_tool_calls: int = 3,
    ) -> None:
        self.model_client = model_client
        self.mcp_client_factory = mcp_client_factory
        self.skill = skill
        self.max_tool_calls = min(max_tool_calls, skill.max_tool_calls)

    def prepare(
        self,
        query: str,
        database: str,
        schema_graph: dict[str, Any],
        schema_context: str,
        retrieval: dict[str, Any],
        workspace: dict[str, Any],
        access_scope: dict[str, Any],
    ) -> dict[str, Any]:
        database_tool = f"query_{database}"
        mcp_client = self.mcp_client_factory(access_scope)

        # 每次请求都通过MCP tools/list获取当前工具定义。
        catalog = mcp_client.list_tools()
        tools = [
            tool
            for tool in catalog
            if any(fnmatch(tool["name"], pattern) for pattern in self.skill.allowed_tools)
            and (not tool["name"].startswith("query_") or tool["name"] == database_tool)
        ]
        tool_names = {tool["name"] for tool in tools}
        if database_tool not in tool_names:
            raise PipelineStageError(
                "mcp_tool_discovery",
                f"没有找到数据库工具：{database_tool}",
            )

        system = f"你是单数据库问数智能体。\n\n{self.skill.instructions}"

        observations: list[dict[str, Any]] = []
        tool_trace: list[dict[str, Any]] = []
        # 检索命中里的 keyword/vector/rerank 长文本只用于索引，发给模型会轻易超过本地
        # 14B 的上下文窗口。Schema 以 schema_text + 精简 schema_graph 为准。
        base_payload = {
            "query": query,
            "database": database,
            "schema_graph": self._compact_schema_graph(schema_graph),
            "retrieval": {
                "threshold": retrieval.get("threshold"),
                "selected_fields": [
                    self._compact_hit(hit) for hit in retrieval.get("hits", [])
                ],
                "low_confidence_candidates": retrieval.get(
                    "low_confidence_candidates", []
                ),
            },
            "confirmed_fields": workspace.get("schema_fields", []),
            "confirmed_parameters": workspace.get("confirmed_parameters", {}),
            "schema_text": schema_context,
            "mcp_tools": self._compact_tools(tools),
        }

        try:
            for call_index in range(1, self.max_tool_calls + 1):
                payload = {**base_payload, "tool_results": observations}
                decision = self.model_client.chat_json(
                    system,
                    json.dumps(payload, ensure_ascii=False),
                )

                action = str(decision.get("action") or "")
                if action not in self.skill.output_actions:
                    raise ValueError(f"Skill不允许输出动作：{action}")

                if action == "clarify":
                    clarification = decision.get("clarification")
                    if not isinstance(clarification, dict) or len(
                        clarification.get("options") or []
                    ) < 2:
                        raise ValueError("智能体返回的澄清信息不完整")
                    return {
                        "action": "clarify",
                        "clarification": clarification,
                        "tool_trace": tool_trace,
                    }

                if action != "call_tool":
                    raise ValueError("智能体必须返回call_tool或clarify")

                tool_name = str(decision.get("tool_name") or "")
                arguments = decision.get("arguments")
                if tool_name not in tool_names:
                    raise ValueError(f"智能体选择了未提供的MCP工具：{tool_name}")
                if not isinstance(arguments, dict):
                    raise ValueError("MCP工具参数必须是JSON对象")

                tool_result = mcp_client.call_tool(tool_name, arguments)
                trace = {
                    "call_index": call_index,
                    "tool": tool_name,
                    "arguments": arguments,
                    "result": tool_result,
                    "reason": str(decision.get("reason") or ""),
                }
                tool_trace.append(trace)

                if tool_name == database_tool:
                    return {
                        "action": "executed",
                        "execution": tool_result,
                        "tool_trace": tool_trace,
                        "source": "model_mcp",
                    }

                observations.append({"tool": tool_name, "result": tool_result})

            raise ValueError(f"MCP工具调用超过上限：{self.max_tool_calls}")
        except PipelineStageError:
            raise
        except (RuntimeError, KeyError, TypeError, ValueError) as exc:
            raise PipelineStageError("single_database_agent", str(exc)) from exc

    @staticmethod
    def _compact_hit(hit: dict[str, Any]) -> dict[str, Any]:
        keys = (
            "doc_id",
            "table_id",
            "table_label",
            "field_name",
            "field_label",
            "field_type",
            "field_description",
            "field_role",
            "score",
            "source",
        )
        return {key: hit[key] for key in keys if key in hit}

    @staticmethod
    def _compact_schema_graph(graph: dict[str, Any]) -> dict[str, Any]:
        return {
            "database": graph.get("database"),
            "tables": [
                {
                    "id": table.get("id"),
                    "name": table.get("name"),
                    "label": table.get("label"),
                    "description": table.get("description"),
                }
                for table in graph.get("tables", [])
            ],
            "fields": [
                {
                    "id": field.get("id"),
                    "table_id": field.get("table_id"),
                    "name": field.get("name"),
                    "sql_name": field.get("sql_name"),
                    "label": field.get("label"),
                    "type": field.get("type"),
                    "description": field.get("description"),
                }
                for field in graph.get("fields", [])
            ],
            "joins": graph.get("joins", []),
        }

    @staticmethod
    def _compact_tools(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [
            {
                "name": tool.get("name"),
                "description": tool.get("description"),
                "input_schema": tool.get("input_schema"),
            }
            for tool in tools
        ]
