from abc import ABC, abstractmethod
from types import NoneType

from google.genai import Client
from pydantic_ai import Agent
from pydantic_ai.models.google import GoogleModel
from pydantic_ai.providers.google import GoogleProvider
from pydantic_ai.tools import Tool
from pydantic_ai.toolsets.abstract import AbstractToolset

from tracing import Telemetry


class BaseAgent[DepsT, OutputT](ABC):
    def __init__(self, api_key: str, telemetry: Telemetry):
        self._agent = Agent[DepsT, OutputT](
            name=self.name,
            model=GoogleModel(
                model_name="gemini-2.5-flash-lite",
                provider=GoogleProvider(
                    client=Client(api_key=api_key)
                ),
            ),
            output_type=self.output_type,
            deps_type=self.deps_type,
            instructions=self.system_prompt,
            output_retries=1,
            instrument=telemetry.instrumentation_settings,
            tools=self.tools,
            toolsets=self.toolsets,
        )

    @property
    @abstractmethod
    def name(self) -> str: ...

    @property
    @abstractmethod
    def system_prompt(self) -> str: ...

    @property
    @abstractmethod
    def output_type(self) -> type: ...

    @property
    def deps_type(self) -> type:
        return NoneType

    @property
    def agent(self) -> Agent[DepsT, OutputT]:
        return self._agent

    @property
    def tools(self) -> list[Tool[DepsT]]:
        return []

    @property
    def toolsets(self) -> list[AbstractToolset[DepsT]]:
        return []
