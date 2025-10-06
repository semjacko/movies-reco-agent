from pydantic import BaseModel, Field
from agents.base import BaseAgent

class Intent(BaseModel):
    is_movie_intent: bool = Field(description="Whether the user's intent is to search for movies")
    reasoning: str = Field(description="The reasoning for the intent")

class IntentAgent(BaseAgent[None, Intent]):
    @property
    def name(self) -> str:
        return "IntentAgent"

    @property
    def system_prompt(self) -> str:
        return """
You are an expert in determining the intent of the user.
You will be given a user message and a summary of the previous conversation and you will need to determine the intent of the user.
You will need to return a boolean value indicating whether the user's intent is to search for movies.
You will need to provide a brief reasoning for your intent detection.
"""

    @property
    def output_type(self) -> type:
        return Intent

    async def __call__(
        self, user_prompt: str, previous_conversation_summary: str | None
    ) -> Intent:
        context = f"""
User's message: 
{user_prompt}

Previous messages summary: 
{previous_conversation_summary}
"""
        result = await self.agent.run(context)
        return result.output
