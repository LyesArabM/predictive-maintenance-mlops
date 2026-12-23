import os
from typing import Annotated, Literal

import httpx
from mcp.server.fastmcp import FastMCP
from pydantic import Field

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")
MCP_HOST = os.getenv("MCP_HOST", "127.0.0.1")
MCP_PORT = int(os.getenv("MCP_PORT", "8001"))

mcp = FastMCP(
    "predictive-maintenance",
    host=MCP_HOST,
    port=MCP_PORT,
    stateless_http=True,
)


def call_api(method: str, path: str, **kwargs) -> dict:
    response = httpx.request(method, f"{API_URL}{path}", timeout=10, **kwargs)
    response.raise_for_status()
    return response.json()


@mcp.tool()
def predict_failure(
    type: Annotated[Literal["L", "M", "H"], Field(description="Product quality type")],
    air_temperature_k: Annotated[float, Field(ge=290, le=310, description="Air temperature in kelvin")],
    process_temperature_k: Annotated[float, Field(ge=300, le=320, description="Process temperature in kelvin")],
    rotational_speed_rpm: Annotated[float, Field(ge=1000, le=3000, description="Rotational speed in rpm")],
    torque_nm: Annotated[float, Field(ge=0, le=100, description="Torque in newton-metres")],
    tool_wear_min: Annotated[float, Field(ge=0, le=300, description="Tool wear in minutes")],
) -> dict:
    """Estimate whether one machine operating reading corresponds to a failure.

    This is not a forecast of future failures. The model is trained on synthetic data.
    """
    return call_api("POST", "/v1/predict", json=locals())


@mcp.tool()
def get_model_info() -> dict:
    """Return the model version, decision threshold and training metrics."""
    return call_api("GET", "/v1/model/info")


if __name__ == "__main__":
    mcp.run(transport="streamable-http")