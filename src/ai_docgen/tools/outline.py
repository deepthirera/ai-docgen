"""Outline schema (Pydantic models for structured LLM output)."""

from typing import Literal

from pydantic import BaseModel, Field


class Section(BaseModel):
    id: str = Field(description="Kebab-case identifier, e.g. 'auth-flow'")
    heading: str = Field(description="Numbered section heading, e.g. '2. Authentication Flow'")
    description: str = Field(description="Detailed prompt for what this section should cover")
    diagram: bool = Field(default=False, description="True if a diagram would aid understanding")
    diagram_type: Literal["architecture", "sequence", "flow"] | None = Field(
        default=None, description="Required when diagram is true"
    )


class OutlineDocument(BaseModel):
    title: str = Field(description="Output filename, e.g. 'api-reference.md'")
    description: str = Field(description="One-sentence summary of what this document covers")


class Outline(BaseModel):
    document: OutlineDocument
    sections: list[Section]
