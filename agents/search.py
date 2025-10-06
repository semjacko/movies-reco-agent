from pydantic import BaseModel, Field
from pydantic_ai.mcp import MCPServerStreamableHTTP
from pydantic_ai.toolsets.abstract import AbstractToolset

from agents.base import BaseAgent
from tracing import Telemetry


class Movie(BaseModel):
    title: str = Field(description="The title of the movie")
    image_url: str = Field(description="The thumbnail image url of the movie")
    description: str = Field(description="The description of the movie")
    genres: list[str] = Field(description="The genres of the movie")
    actors: list[str] = Field(description="The actors of the movie")


class SearchAgentBase(BaseAgent[None, list[Movie]]):
    @property
    def output_type(self) -> type:
        return list[Movie]

    async def __call__(self, query: str) -> list[Movie]:
        result = await self.agent.run(query)
        return result.output


class MockSearchAgent(SearchAgentBase):
    @property
    def name(self) -> str:
        return "MockSearchAgent"

    @property
    def system_prompt(self) -> str:
        return """
You are an expert in providing some ideas for movies.
You will be given a query and you will need to provide some ideas for movies that match the query.
You will need to return the movies in the following format:
{
    "title": "The title of the movie. Required.",
    "image_url": "The thumbnail image url of the movie. Required."
    "description": "The description of the movie",
    "genres": "The genres of the movie",
    "actors": "The actors of the movie"
}
"""


class SearchAgent(SearchAgentBase):
    def __init__(self, model_api_key: str, mcp_api_key: str, telemetry: Telemetry):
        self._mcp_server = MCPServerStreamableHTTP(
            f"https://mcp.brightdata.com/mcp?token={mcp_api_key}"
        )
        super().__init__(model_api_key, telemetry)

    @property
    def name(self) -> str:
        return "SearchAgent"

    @property
    def system_prompt(self) -> str:
        return """
You are an expert in searching for movies.
You will be given a query and you will need to search for the movies that match the query.
You will need to use the tools provided to you to search for the movies.
You will need to search for at least 3 movies.
You will need to return the movies in the following format:
{
    "title": "The title of the movie. Required.",
    "image_url": "The thumbnail image url of the movie. Required."
    "description": "The description of the movie",
    "genres": "The genres of the movie",
    "actors": "The actors of the movie"
}
"""

    @property
    def toolsets(self) -> list[AbstractToolset[None]]:
        return [self._mcp_server]
