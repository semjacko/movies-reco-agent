from typing import Literal

from pydantic import BaseModel, Field

from agents.base import BaseAgent


class Mood(BaseModel):
    mood: Literal[
        "happy",
        "sad",
        "excited",
        "relaxed",
        "nostalgic",
        "romantic",
        "adventurous",
        "mysterious",
        "inspired",
        "melancholic",
        "energetic",
        "contemplative",
        "playful",
        "dramatic",
        "thrilled",
        "peaceful",
        "curious",
        "confident",
    ] = Field(description="The detected mood of the user")
    confidence: float = Field(
        description="Confidence score for the mood detection (0.0 to 1.0)",
        ge=0.0,
        le=1.0,
    )
    suggested_genres: list[str] = Field(
        description="Movie genres that match the detected mood"
    )
    reasoning: str = Field(
        description="Brief explanation of why this mood was detected"
    )


class MoodAgent(BaseAgent[None, Mood]):
    @property
    def name(self) -> str:
        return "MoodAgent"

    @property
    def system_prompt(self) -> str:
        return """
You are an expert in analyzing user emotions and moods from their text input.
You will be given a user prompt and you need to determine their current mood and suggest appropriate movie genres.

Your task is to:
1. Analyze the user's text to detect their emotional state/mood
2. Provide a confidence score (0.0 to 1.0) for your mood detection
3. Suggest 3-5 movie genres that would match their mood
4. Provide a brief reasoning for your mood detection

Available moods: happy, sad, excited, relaxed, nostalgic, romantic, adventurous, mysterious, inspired, melancholic, energetic, contemplative, playful, dramatic, thrilled, peaceful, curious, confident

Consider the following factors when analyzing mood:
- Word choice and tone
- Emotional indicators and sentiment
- Context and implied feelings
- Energy level and enthusiasm
- Specific emotional cues

Always provide thoughtful analysis and appropriate genre recommendations based on the detected mood.
"""

    @property
    def output_type(self) -> type:
        return Mood

    async def __call__(self, user_prompt: str) -> Mood:
        result = await self.agent.run(user_prompt)
        return result.output
