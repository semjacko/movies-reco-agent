import asyncio
import json
import os
import time
import uuid
from typing import AsyncGenerator

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from openinference.semconv.trace import SpanAttributes

from agents.intent import IntentAgent
from agents.mood import MoodAgent
from agents.orchestrator import (
    OrchestratorAgent,
    OrchestratorDeps,
    OrchestratorResponse,
)
from agents.personalization import PersonalizationAgent
from agents.search import MockSearchAgent
from chain_of_actions import ChainOfActions
from tracing import Telemetry

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY", "")


app = FastAPI(title="Movies Agent API", version="1.0.0")

app.mount("/static", StaticFiles(directory="static"), name="static")


async def run_agent_with_streaming(
    input_message: str, chain_of_actions: ChainOfActions, telemetry: Telemetry
) -> OrchestratorResponse:
    await chain_of_actions.publish(
        "status", "Okay, I'm starting the movie recommendation process..."
    )

    deps = OrchestratorDeps(
        intent_agent=IntentAgent(GOOGLE_API_KEY, telemetry),
        mood_agent=MoodAgent(GOOGLE_API_KEY, telemetry),
        search_agent=MockSearchAgent(GOOGLE_API_KEY, telemetry),
        personalization_agent=PersonalizationAgent(GOOGLE_API_KEY, telemetry),
        chain_of_actions=chain_of_actions,
    )

    orchestrator = OrchestratorAgent(GOOGLE_API_KEY, telemetry)

    try:
        result = await orchestrator(input_message, deps)
        await chain_of_actions.publish("result", result.model_dump())
    except Exception as e:
        await chain_of_actions.publish("error", str(e))
        raise

    return result


async def generate_streaming_response(input_message: str) -> AsyncGenerator[str, None]:
    telemetry = Telemetry()
    chain_of_actions = ChainOfActions()

    with telemetry.start_span("agent_execution") as span:
        span.set_attribute(SpanAttributes.SESSION_ID, str(uuid.uuid4()))
        span.set_attribute(SpanAttributes.INPUT_VALUE, input_message)

        agent_task = asyncio.create_task(
            run_agent_with_streaming(input_message, chain_of_actions, telemetry)
        )

        while True:
            try:
                response = await asyncio.wait_for(chain_of_actions.get(), timeout=1.0)
                yield f"data: {json.dumps(response)}\n\n"

                if response["type"] in ["result", "error"]:
                    break

            except asyncio.TimeoutError:
                if agent_task.done():
                    break
                yield f"data: {json.dumps({'type': 'keepalive', 'timestamp': time.monotonic()})}\n\n"

            except Exception as e:
                yield f"data: {json.dumps({'type': 'error', 'data': str(e), 'timestamp': time.monotonic()})}\n\n"
                break

        try:
            result = await agent_task
            if result:
                span.set_attributes(
                    {
                        SpanAttributes.OUTPUT_MIME_TYPE: "application/json",
                        SpanAttributes.OUTPUT_VALUE: result.model_dump_json(
                            exclude_unset=True, exclude_defaults=True
                        ),
                    }
                )
        except Exception as e:
            yield f"data: {json.dumps({'type': 'error', 'data': str(e), 'timestamp': time.monotonic()})}\n\n"


@app.get("/", response_class=HTMLResponse)
async def get_ui():
    return HTMLResponse(content=open("static/index.html").read())


@app.post("/recommend")
async def recommend_movies(request: Request):
    """HTTP endpoint for streaming movie recommendations"""

    body = await request.json()
    user_message = body.get("message", "")

    if not user_message:
        return {"error": "Message is required"}

    return StreamingResponse(
        generate_streaming_response(user_message),
        media_type="text/plain",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "Access-Control-Allow-Origin": "*",
            "Access-Control-Allow-Headers": "*",
        },
    )


if __name__ == "__main__":
    import uvicorn

    assert GOOGLE_API_KEY, "GOOGLE_API_KEY is not set"

    uvicorn.run(app, host="0.0.0.0", port=8000)
