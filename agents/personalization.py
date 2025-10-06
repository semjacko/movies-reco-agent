from pydantic import BaseModel, Field
from pydantic_ai.tools import Tool

from agents.base import BaseAgent
from agents.mood import Mood
from agents.search import Movie


class PersonalizedRating(BaseModel):
    rating: float = Field(
        description="Personalized rating for the movie (0.0 to 10.0)", ge=0.0, le=10.0
    )
    reasoning: str = Field(
        description="Explanation of why this rating was given based on mood and viewing history"
    )
    mood_alignment: float = Field(
        description="How well the movie aligns with the user's current mood (0.0 to 1.0)",
        ge=0.0,
        le=1.0,
    )
    genre_preference_score: float = Field(
        description="Score based on user's genre preferences from viewing history (0.0 to 1.0)",
        ge=0.0,
        le=1.0,
    )


class PersonalizationAgent(BaseAgent[None, PersonalizedRating]):
    @property
    def name(self) -> str:
        return "PersonalizationAgent"

    @property
    def system_prompt(self) -> str:
        return """
You are an expert in providing personalized movie recommendations based on user mood and viewing history.

Your task is to:
1. Analyze the user's current mood and how well the given movie matches it
2. Consider the user's viewing history to understand their genre preferences
3. Provide a personalized rating (0.0 to 10.0) for the movie
4. Provide a brief reasoning for your assessment

Consider these factors:
- Mood alignment: How well does the movie's tone/genre match the user's current mood?
- Genre preferences: Based on viewing history, does the user typically enjoy this type of movie?
- Actor preferences: Does the user have a history of watching movies with these actors?
- Overall viewing patterns: What types of movies does the user gravitate toward?

Use the get_recently_watched_movies tool to understand the user's viewing history and preferences.

Provide thoughtful analysis that considers both the immediate mood match and long-term viewing patterns.
"""

    @property
    def output_type(self) -> type:
        return PersonalizedRating

    @property
    def tools(self) -> list[Tool]:
        return [Tool(get_recently_watched_movies)]

    async def __call__(self, user_mood: Mood, movie: Movie) -> PersonalizedRating:
        context = f"""
User's current mood: {user_mood.mood} (confidence: {user_mood.confidence})
Mood reasoning: {user_mood.reasoning}
Suggested genres for mood: {", ".join(user_mood.suggested_genres)}

Movie to rate:
- Title: {movie.title}
- Genres: {", ".join(movie.genres)}
- Actors: {", ".join(movie.actors)}
- Description: {movie.description}

Please analyze this movie and provide a personalized rating based on the user's mood and viewing history.
"""
        result = await self.agent.run(context)
        return result.output


def get_recently_watched_movies() -> list[dict]:
    """Returns a list of user's recently watched movies."""
    return [
        {
            "title": "The Dark Knight",
            "genres": ["Action", "Crime", "Drama"],
            "actors": ["Christian Bale", "Heath Ledger", "Aaron Eckhart"],
            "description": "A superhero movie about a superhero who fights crime.",
        },
        {
            "title": "Inception",
            "genres": ["Action", "Sci-Fi", "Thriller"],
            "actors": ["Leonardo DiCaprio", "Marion Cotillard", "Tom Hardy"],
            "description": "A sci-fi movie about a man who dreams of stealing dreams.",
        },
        {
            "title": "The Shawshank Redemption",
            "genres": ["Drama"],
            "actors": ["Tim Robbins", "Morgan Freeman", "Bob Gunton"],
            "description": "A drama movie about a man who is wrongfully convicted and spends 20 years in prison.",
        },
        {
            "title": "Pulp Fiction",
            "genres": ["Crime", "Drama"],
            "actors": ["John Travolta", "Samuel L. Jackson", "Uma Thurman"],
            "description": "A crime movie about a man who is a hitman.",
        },
        {
            "title": "The Matrix",
            "genres": ["Action", "Sci-Fi"],
            "actors": [
                "Keanu Reeves",
                "Laurence Fishburne",
                "Carrie-Anne Moss",
            ],
            "description": "A sci-fi movie about a man who is a hacker.",
        },
    ]
