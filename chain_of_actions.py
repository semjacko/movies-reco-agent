import asyncio
import time
from typing import Literal

_type = Literal["status", "result", "error"]


class ChainOfActions:
    def __init__(self):
        self._output_queue: asyncio.Queue[dict] = asyncio.Queue()

    async def publish(self, typ: _type, action: str | dict) -> None:
        await self._output_queue.put(
            {
                "type": typ,
                "data": action,
                "timestamp": time.monotonic(),
            }
        )

    async def get(self) -> dict:
        return await self._output_queue.get()
