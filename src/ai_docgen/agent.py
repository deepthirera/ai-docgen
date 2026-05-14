from langchain.agents import AgentState, create_agent
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import MemorySaver

from ai_docgen.config import get_llm
from ai_docgen.prompts import INDEXER_SYSTEM_PROMPT
from ai_docgen.tools.indexer import get_repo_structure, index_repo, index_repos

_INDEXER_TOOLS = [get_repo_structure, index_repo, index_repos]


class DocState(AgentState):
    cwd: str


class DocGenerationAgent:
    def __init__(
        self,
        llm: BaseChatModel | None = None,
        checkpointer=None,
        cwd: str = "",
    ):
        self.llm = llm or get_llm()
        self.cwd = cwd
        self._graph = create_agent(
            model=self.llm,
            tools=_INDEXER_TOOLS,
            system_prompt=f"Working directory: {cwd}\n\n{INDEXER_SYSTEM_PROMPT}",
            state_schema=DocState,
            checkpointer=checkpointer or MemorySaver(),
        )

    def _build_run_config(self, thread_id: str) -> dict:
        return {"configurable": {"thread_id": thread_id}}

    async def ainvoke(self, query: str, *, thread_id: str) -> str:
        result = await self._graph.ainvoke(
            {"messages": [HumanMessage(content=query)], "cwd": self.cwd},
            config=self._build_run_config(thread_id),
        )
        last = result["messages"][-1]
        return last.content if isinstance(last, AIMessage) else str(last)
