from dataclasses import dataclass

from pydantic import BaseModel, Field
from pydantic_ai import RunContext, ToolDefinition
from pydantic_ai.tools import Tool

from agents.base import BaseAgent
from agents.intent import Intent, IntentAgent
from agents.mood import Mood, MoodAgent
from agents.personalization import PersonalizationAgent, PersonalizedRating
from agents.search import Movie, SearchAgentBase
from chain_of_actions import ChainOfActions


class MovieRecommendation(BaseModel):
    movie: Movie = Field(description="The movie information")
    personalized_rating: float = Field(
        description="Personalized rating for the movie (0.0 to 10.0)"
    )
    reasoning: str = Field(description="The reasoning for the recommendation")


class OrchestratorResponse(BaseModel):
    success: bool = Field(description="Whether the orchestration was successful")
    message: str = Field(description="Response message to the user")
    recommendations: list[MovieRecommendation] = Field(
        description="List of personalized movie recommendations"
    )


@dataclass
class OrchestratorDeps:
    intent_agent: IntentAgent
    mood_agent: MoodAgent
    search_agent: SearchAgentBase
    personalization_agent: PersonalizationAgent
    chain_of_actions: ChainOfActions

    detect_intent: Intent | None = None
    detect_mood: Mood | None = None


class OrchestratorAgent(BaseAgent[OrchestratorDeps, OrchestratorResponse]):
    @property
    def name(self) -> str:
        return "OrchestratorAgent"

    @property
    def system_prompt(self) -> str:
        return """
You are the OrchestratorAgent responsible for coordinating the movie recommendation workflow.

Your task is to:
1. First detect the user's intent to see if they want movie recommendations
2. If they do, detect their current mood
3. Search for at least 3 movies based on their query
4. Score each movie based on their mood and viewing history for personalized recommendations

You have access to the following tools:
- detect_intent: Determines if the user wants movie recommendations
- detect_mood: Analyzes the user's mood from their message
- search_movies: Searches for movies based on the user's query
- score_movie: Provides personalized ratings for movies based on mood and history

Always follow this workflow:
1. Use detect_intent first
2. If intent is positive, use detect_mood
3. Then use search_movies to find relevant movies
4. Finally, use score_movie for each found movie to provide personalized recommendations

If the user's intent is not about movies, respond appropriately and set success to false.
"""

    @property
    def output_type(self) -> type:
        return OrchestratorResponse

    @property
    def deps_type(self) -> type:
        return OrchestratorDeps

    @property
    def tools(self) -> list[Tool[OrchestratorDeps]]:
        return [
            Tool(detect_intent),
            Tool(detect_mood, prepare=if_intent_detected),
            Tool(search_movies, prepare=if_intent_and_mood_detected),
            Tool(score_movie, prepare=if_intent_and_mood_detected),
        ]

    async def __call__(
        self, user_prompt: str, deps: OrchestratorDeps
    ) -> OrchestratorResponse:
        result = await self.agent.run(user_prompt, deps=deps)
        return result.output


async def if_intent_detected(
    ctx: RunContext[OrchestratorDeps], tool_def: ToolDefinition
) -> ToolDefinition | None:
    if ctx.deps.detect_intent is not None:
        return tool_def
    return None


async def if_intent_and_mood_detected(
    ctx: RunContext[OrchestratorDeps], tool_def: ToolDefinition
) -> ToolDefinition | None:
    if ctx.deps.detect_intent is not None and ctx.deps.detect_mood is not None:
        return tool_def
    return None


async def detect_intent(
    ctx: RunContext[OrchestratorDeps],
    user_prompt: str,
    previous_conversation_summary: str | None = None,
) -> Intent:
    """Detect if the user's intent is to search for movies.
    Args:
        ctx: The run context
        user_prompt: The user's prompt
        previous_conversation_summary: The summary of the previous conversation if available
    Returns:
        Detected intent
    """
    intent = await ctx.deps.intent_agent(user_prompt, previous_conversation_summary)
    ctx.deps.detect_intent = intent

    await ctx.deps.chain_of_actions.publish(
        "status", f"Intent detected: {intent.reasoning}"
    )

    return intent


async def detect_mood(ctx: RunContext[OrchestratorDeps], user_prompt: str) -> Mood:
    """Detect the user's current mood from their message.
    Args:
        ctx: The run context
        user_prompt: The user's prompt
    Returns:
        Detected mood
    """
    mood = await ctx.deps.mood_agent(user_prompt)
    ctx.deps.detect_mood = mood

    await ctx.deps.chain_of_actions.publish(
        "status", f"Mood detected: {mood.reasoning}"
    )

    return mood


async def search_movies(ctx: RunContext[OrchestratorDeps], query: str) -> list[Movie]:
    """Search for movies based on the user's query.
    Args:
        ctx: The run context
        query: The query to search for movies
    Returns:
        List of movies
    """
    movies = await ctx.deps.search_agent(query)

    names = "\n".join([f"- {movie.title}" for movie in movies])
    await ctx.deps.chain_of_actions.publish("status", f"Found movies:\n{names}")

    return movies


async def score_movie(
    ctx: RunContext[OrchestratorDeps], user_mood: Mood, movie: Movie
) -> PersonalizedRating:
    """Score a movie based on user mood and viewing history.
    Args:
        ctx: The run context
        user_mood: The user's mood
        movie: The movie to score
    Returns:
        Personalized rating
    """
    rating = await ctx.deps.personalization_agent(user_mood, movie)

    await ctx.deps.chain_of_actions.publish(
        "status", f"Scored movie: {movie.title}\nRating: {rating.rating}"
    )

    return rating
