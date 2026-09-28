import json
import logging
from pathlib import Path
import yaml
from langchain.agents import AgentState, create_agent
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import StateGraph, END
from langgraph.types import interrupt, Command, Send
from pydantic import BaseModel, Field
from ai_docgen.config import get_langsmith_handler, get_llm
from ai_docgen.prompts import INDEXER_SYSTEM_PROMPT, METADATA_EXTRACTION_PROMPT, OUTLINE_GENERATION_PROMPT, OUTLINE_REGENERATION_PROMPT
from ai_docgen.tools.indexer import get_repo_structure, index_repo, index_repos
from ai_docgen.tools.outline import Outline
from typing import Annotated
import operator
from ai_docgen.agents.section import SectionGenerationAgent, SectionInput
from ai_docgen.constants import outline_path, intermediate_path, get_work_dir

logger = logging.getLogger(__name__)

_INDEXER_TOOLS = [get_repo_structure, index_repo, index_repos]


class DocState(AgentState):
    cwd: str
    doc_title: str
    doc_description: str
    length_constraint: str
    repo_index: dict
    outline: dict
    section_outputs: Annotated[list[dict], operator.add]

class DocMetadata(BaseModel):
    doc_title: str = Field(description="Output filename, e.g. 'architecture.md'")
    doc_description: str = Field(description="What the document should cover")
    length_constraint: str = Field(default="", description="Length or page constraint, e.g. 'one pager', '2 pages', or empty for full document")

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
        self.section_agent = SectionGenerationAgent(llm=self.llm)
        self.graph = self._build_graph()

    def build_run_config(self, thread_id: str) -> dict:
        return {"configurable": {"thread_id": thread_id}}
    
    async def extract_user_query(self, state: DocState):
        self._log_state(state, "_extract_doc_metadata_node")
        query = state["messages"][-1]
        result: DocMetadata = await self.llm.with_structured_output(DocMetadata).ainvoke([SystemMessage(content=METADATA_EXTRACTION_PROMPT), query])
        return {"doc_title": result.doc_title, "doc_description": result.doc_description, "length_constraint": result.length_constraint}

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
        doc_title = state["doc_title"]
        length_constraint = state.get("length_constraint", "")
        existing = self._find_outline(state["cwd"], doc_title)
        if existing["exists"]:
            outline = yaml.safe_load(existing["content"])
            prompt = (
                f"Document title: {doc_title}\n"
                f"Document description: {state['doc_description']}\n"
                f"Length constraint: {length_constraint}\n\n"
                f"Repo index summary:\n{json.dumps(state['repo_index'], indent=2)}\n\n"
                f"Existing outline:\n{yaml.dump(outline, sort_keys=False)}"
            )
            result: Outline = await (
                self.llm.with_structured_output(Outline)
                .ainvoke([SystemMessage(content=OUTLINE_REGENERATION_PROMPT), HumanMessage(content=prompt)])
            )
            self._write_outline(state["cwd"], yaml.dump(result.model_dump(exclude_none=True), sort_keys=False), doc_title)
        else:
            prompt = (
                f"Document title: {doc_title}\n"
                f"Document description: {state['doc_description']}\n"
                f"Length constraint: {length_constraint}\n\n"
                f"Repo index summary:\n{json.dumps(state['repo_index'], indent=2)}"
            )
            result: Outline = await (
                self.llm.with_structured_output(Outline)
                .ainvoke([SystemMessage(content=OUTLINE_GENERATION_PROMPT), HumanMessage(content=prompt)])
            )
            self._write_outline(state["cwd"], yaml.dump(result.model_dump(exclude_none=True), sort_keys=False), doc_title)
        outline_file = outline_path(state["cwd"], doc_title)
        relative = outline_file.relative_to(state["cwd"])
        msg1 = AIMessage(content=(
            f"Outline written to `{relative}` — "
            "Please review the descriptions and diagram flags, edit as needed, "
            "then let me know when you're ready to generate the document."
        ))
        interrupt(
            f"Outline written to `{relative}` — "
            "Edit the file, then reply 'ready' to continue."
        )

        #Resumes here
        refreshed = self._find_outline(state["cwd"], doc_title)
        if refreshed["exists"]:
            refreshed_outline = yaml.safe_load(refreshed["content"])
            msg2 = AIMessage(content=("Outline confirmed. Starting document generation."))
            return {"outline": refreshed_outline, "messages": [msg1, msg2]}
        return {"outline": result.model_dump(exclude_none=True), "messages": [msg1]}

    def route_sections(self, state: DocState):
        return [
          Send("_section_node", {
              "cwd": state["cwd"],
              "doc_title": state["doc_title"],
              "section_outline": s,
              "repo_index": state["repo_index"],
          })
          for s in state["outline"]["sections"]
      ]

    async def section_node(self, section_input: SectionInput, config: RunnableConfig) -> dict:
      return await self.section_agent.ainvoke(section_input, config)
    
    async def merge_node(self, state: DocState) -> dict:
        all_outputs = state['section_outputs']
        order_from_outline = [section['id'] for section in state['outline']['sections']]
        sorted_outputs = sorted(all_outputs, key = lambda section: order_from_outline.index(section['section_id']))
        content = "\n\n".join(o["content"] for o in sorted_outputs)
        out_path = intermediate_path(state["cwd"], state['doc_title'])
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(content)
        msg = AIMessage(content=f"Document written to `.ai-docgen/intermediate/document.md`.")
        return {"messages": [msg]}
    
    @staticmethod
    def _find_outline(cwd: str | Path, doc_title: str = "") -> dict:
        path = outline_path(cwd, doc_title)
        if path.exists():
            return {"exists": True, "path": str(path), "content": path.read_text()}
        return {"exists": False, "path": str(path)}

    @staticmethod
    def _write_outline(cwd: str | Path, content: str, doc_title: str = "") -> Path:
        path = outline_path(cwd, doc_title)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
        return path

    def _build_graph(self):
        graph = StateGraph(DocState)
        graph.add_node("_extract_doc_metadata_node", self.extract_user_query)
        graph.add_node("_repo_info_agent_node", self.repo_info_agent_node)
        graph.add_node("_outline_node", self.outline_node)
        graph.add_node("_section_node", self.section_node)
        graph.add_node("_merge_node", self.merge_node)

        graph.set_entry_point("_extract_doc_metadata_node")
        graph.add_edge("_extract_doc_metadata_node", "_repo_info_agent_node")
        graph.add_edge("_repo_info_agent_node", "_outline_node")
        graph.add_conditional_edges("_outline_node", self.route_sections, ["_section_node"])
        graph.add_edge("_section_node", "_merge_node")
        graph.add_edge("_merge_node", END)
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