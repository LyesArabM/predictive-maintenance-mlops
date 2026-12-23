import asyncio

from mcp import Client

from mcp_server import server


def test_predict_tool(monkeypatch):
    sent = {}

    def fake_api(method, path, **kwargs):
        sent.update(kwargs["json"])
        return {"flagged": True}

    monkeypatch.setattr(server, "call_api", fake_api)
    args = {
        "type": "L",
        "air_temperature_k": 300,
        "process_temperature_k": 310,
        "rotational_speed_rpm": 1400,
        "torque_nm": 60,
        "tool_wear_min": 220,
    }

    async def run():
        async with Client(server.mcp) as client:
            return await client.call_tool("predict_failure", args)

    assert not asyncio.run(run()).is_error
    assert sent == args
