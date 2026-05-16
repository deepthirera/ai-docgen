import json
import logging
from pathlib import Path
import yaml
from langchain.agents import AgentState, create_agent
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import StateGraph, START, END
from langgraph.types import interrupt, Command
from pydantic import BaseModel, Field
from ai_docgen.config import get_langsmith_handler, get_llm
from ai_docgen.prompts import INDEXER_SYSTEM_PROMPT, METADATA_EXTRACTION_PROMPT, OUTLINE_GENERATION_PROMPT, OUTLINE_REGENERATION_PROMPT
from ai_docgen.tools.indexer import get_repo_structure, index_repo, index_repos
from ai_docgen.tools.outline import Outline

logger = logging.getLogger(__name__)

_INDEXER_TOOLS = [get_repo_structure, index_repo, index_repos]


class DocState(AgentState):
    cwd: str
    doc_title: str
    doc_description: str
    repo_index: dict
    outline: dict

class DocMetadata(BaseModel):
    doc_title: str = Field(description="Output filename, e.g. 'architecture.md'")
    doc_description: str = Field(description="What the document should cover")

class DocGenerationAgent:
    def __init__(
        self,
        llm: BaseChatModel | None = None,
        checkpointer=None,
        cwd: str = "",
    ):
        self.llm = llm or get_llm()
        self.cwd = cwd
        self.repo_info_agent = create_agent(
            model=self.llm,
            tools=_INDEXER_TOOLS,
            system_prompt=f"Working directory: {cwd}\n\n{INDEXER_SYSTEM_PROMPT}",
            state_schema=DocState,
            checkpointer=checkpointer or MemorySaver(),
        )
        self.graph = self._build_graph()

    def build_run_config(self, thread_id: str) -> dict:
        return {"configurable": {"thread_id": thread_id}}
    
    async def extract_user_query(self, state: DocState):
        self._log_state(state, "_extract_doc_metadata_node")
        query = state["messages"][-1]
        result: DocMetadata = await self.llm.with_structured_output(DocMetadata).ainvoke([SystemMessage(content=METADATA_EXTRACTION_PROMPT), query])
        return { "doc_title": result.doc_title, "doc_description": result.doc_description }

    async def repo_info_agent_node(self, state: DocState, config: RunnableConfig) -> dict:
        self._log_state(state, "_repo_info_agent_node")
        last_message = state["messages"][-1]
        result = await self.repo_info_agent.ainvoke(
            {"messages": [last_message], "cwd": state.get("cwd", "")},
            config=config,
        )
        last = result["messages"][-1]
        parsed_index = self._extract_repo_index(result["messages"])
        return {"messages": [last], "repo_index": parsed_index}

    async def outline_node(self, state: DocState) -> dict:
        self._log_state(state, "_outline_node")
        existing = self._find_outline(state["cwd"])
        if existing["exists"]:
            outline = yaml.safe_load(existing["content"])

            prompt = (
                f"Document title: {state['doc_title']}\n"
                f"Document description: {state['doc_description']}\n\n"
                f"Repo index summary:\n{json.dumps(state['repo_index'], indent=2)}\n\n"
                f"Existing outline:\n{yaml.dump(outline, sort_keys=False)}"
            )
            result: Outline = await (
                self.llm.with_structured_output(Outline)
                .ainvoke([SystemMessage(content=OUTLINE_REGENERATION_PROMPT), HumanMessage(content=prompt)])
            )
            self._write_outline(state["cwd"], yaml.dump(result.model_dump(exclude_none=True), sort_keys=False))
        else:
            prompt = (
                f"Document title: {state['doc_title']}\n"
                f"Document description: {state['doc_description']}\n\n"
                f"Repo index summary:\n{json.dumps(state['repo_index'], indent=2)}"
            )
            result: Outline = await (
                self.llm.with_structured_output(Outline)
                .ainvoke([SystemMessage(content=OUTLINE_GENERATION_PROMPT), HumanMessage(content=prompt)])
            )
            self._write_outline(state["cwd"], yaml.dump(result.model_dump(exclude_none=True), sort_keys=False))
        msg1 = AIMessage(content=(
            f"Outline written to `.ai-docgen/outline.yaml` — "
            "Please review the descriptions and diagram flags, edit as needed, "
            "then let me know when you're ready to generate the document."
        ))
        interrupt(
            f"Outline written to `.ai-docgen/outline.yaml` — "
            "Edit the file, then reply 'ready' to continue."
        )

        #Resumes here
        refreshed = self._find_outline(state["cwd"])
        if refreshed["exists"]:
            refreshed_outline = yaml.safe_load(refreshed["content"])
            msg2 = AIMessage(content=("Outline confirmed. Starting document generation."))
            return {"outline": refreshed_outline, "messages": [msg1, msg2]}
        return {"outline": result.model_dump(exclude_none=True), "messages": [msg1]}

    @staticmethod
    def _find_outline(cwd: str | Path) -> dict:
        from ai_docgen.constants import outline_path
        path = outline_path(cwd)
        if path.exists():
            return {"exists": True, "path": str(path), "content": path.read_text()}
        return {"exists": False, "path": str(path)}

    @staticmethod
    def _write_outline(cwd: str | Path, content: str) -> Path:
        from ai_docgen.constants import outline_path
        path = outline_path(cwd)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
        return path

    def _build_graph(self):
        graph = StateGraph(DocState)
        graph.add_node("_extract_doc_metadata_node", self.extract_user_query)
        graph.add_node("_repo_info_agent_node", self.repo_info_agent_node)
        graph.add_node("_outline_node", self.outline_node)
        graph.set_entry_point("_extract_doc_metadata_node")
        graph.add_edge("_extract_doc_metadata_node", "_repo_info_agent_node")
        graph.add_edge("_repo_info_agent_node", "_outline_node")
        graph.add_edge("_outline_node", END)
        return graph.compile(checkpointer=MemorySaver())

    def _build_run_config(self, thread_id):
        cfg = {"thread_id": thread_id}
        cfg.setdefault("langgraph_user_id", "default")
        run_config: dict = {"configurable": cfg}

        handler = get_langsmith_handler(session_id=thread_id)
        if handler is not None:
            run_config["callbacks"] = [handler]

        return run_config

    async def ainvoke(self, query: str, *, thread_id: str) -> str:
        user_config = self._build_run_config(thread_id)
        state = await self.graph.aget_state(config=user_config)
        is_interrupted = bool(state.tasks)
        if is_interrupted:
          inp = Command(resume=query)
        else:
          inp = {
              "messages": [HumanMessage(content=query)],
              "cwd": self.cwd,
          }
        result = await self.graph.ainvoke(inp, config=user_config)
        interrupts = result.get("__interrupt__")
        if interrupts:
          return interrupts[0].value
        last = result["messages"][-1]
        return last.content if isinstance(last, AIMessage) else str(last)

    @staticmethod
    def _log_state(state: dict, node_name: str) -> None:
        msgs = state.get("messages", [])
        last = msgs[-1] if msgs else None
        last_preview = repr(last.content[:60]) if last and hasattr(last, "content") else "—"
        logger.debug(
            "[%s] cwd=%r  doc_title=%r  doc_description=%r  "
            "repo_index_keys=%s  messages=%d  last=%s",
            node_name,
            state.get("cwd", ""),
            state.get("doc_title", ""),
            state.get("doc_description", ""),
            list(state.get("repo_index", {}).keys()),
            len(msgs),
            last_preview,
        )

    @staticmethod
    def _extract_repo_index(messages: list) -> dict:
        for msg in reversed(messages):
            if isinstance(msg, ToolMessage) and msg.name in ("index_repo", "index_repos"):
                try:
                    return json.loads(msg.content)
                except (json.JSONDecodeError, AttributeError):
                    pass
        return {}