"""The HTTP server's ORJSON route class (entrypoints/http_server.py) on a streamed response."""

from typing import List

from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse
from fastapi.testclient import TestClient
from pydantic import BaseModel

from decoupled_engine.srt.entrypoints.http_server import ORJSONRoute


class _Body(BaseModel):
    prompt: List[int]


def _app():
    app = FastAPI()
    app.router.route_class = ORJSONRoute

    @app.post("/stream")
    async def stream(body: _Body, raw_request: Request):
        async def chunks():
            # What the request still holds while its response streams.
            yield f"{len(body.prompt)} {'_json' in raw_request.__dict__}".encode()

        return StreamingResponse(chunks())

    @app.post("/echo")
    async def echo(raw_request: Request):
        return {"n": len((await raw_request.json())["prompt"])}

    return app


def test_a_streamed_response_does_not_keep_the_parsed_body():
    client = TestClient(_app())
    r = client.post("/stream", json={"prompt": list(range(50_000))})
    assert r.status_code == 200
    n, held = r.text.split()
    assert n == "50000"
    assert held == "False", "the streamed response still held the parsed request body"


def test_an_endpoint_still_reads_the_parsed_body():
    client = TestClient(_app())
    r = client.post("/echo", json={"prompt": [1, 2, 3]})
    assert r.status_code == 200 and r.json() == {"n": 3}
