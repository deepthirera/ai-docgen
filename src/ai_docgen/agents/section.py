from typing import TypedDict
from langchain.agents import create_agent, AgentState
from langchain_core.messages import HumanMessage, SystemMessage
import json
from ai_docgen.tools.file_reader import read_file

_SECTION_TOOLS = [read_file]
SECTION_SYSTEM_PROMPT = """
You are a documentation creation agent. You are tasked with writing documentation for a specific section. You have access to
the repo index map and the actual repo itself. Use the available information to come up with a human style documentation for the section.
"""

class SectionInput(TypedDict):
    cwd: str
    doc_title: str
    section_outline: dict
    repo_index: dict

class SectionAgentState(AgentState):
    cwd: str  # so InjectedState("cwd") can resolve

class SectionGenerationAgent:
    def __init__(self, llm):
        self.agent = create_agent(
            model=llm,
            tools=_SECTION_TOOLS,
            system_prompt=SECTION_SYSTEM_PROMPT,
            state_schema=SectionAgentState,
        )

    async def ainvoke(self, state: SectionInput, config: dict):
        section = state["section_outline"]
        prompt = (
              f"Generate the '{section['heading']}' section.\n"
              f"Description: {section['description']}\n\n"
              f"Repo index:\n{json.dumps(state['repo_index'], indent=2)}"
          )
        
        result = await self.agent.ainvoke({"messages": [HumanMessage(content=prompt)], "cwd": state["cwd"]}, config=config)
        content = result["messages"][-1].content
        return {
            "section_outputs": [{"section_id": section["id"], "content": content}]
        }

