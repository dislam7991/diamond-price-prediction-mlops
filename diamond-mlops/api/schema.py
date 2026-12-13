"""Serving validates one cleaned diamond; training also validates whole datasets."""

from typing import Annotated, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

PositiveNumber = Annotated[float, Field(gt=0, allow_inf_nan=False, strict=True)]


class Diamond(BaseModel):
    model_config = ConfigDict(extra="forbid")

    carat: PositiveNumber
    cut: Literal["Fair", "Good", "Very Good", "Premium", "Ideal"]
    color: Literal["J", "I", "H", "G", "F", "E", "D"]
    clarity: Literal["I1", "SI2", "SI1", "VS2", "VS1", "VVS2", "VVS1", "IF"]
    depth: PositiveNumber
    table: PositiveNumber
    x: PositiveNumber
    y: PositiveNumber
    z: PositiveNumber


class Prediction(BaseModel):
    prediction_id: UUID
    model_version: str
    prediction: Annotated[float, Field(allow_inf_nan=False)]


class ModelInfo(BaseModel):
    model_name: str
    model_version: str
    alias: str
    run_id: str
    source: Literal["registry", "local"]


class Health(BaseModel):
    status: Literal["ready"]
    model_version: str


class Liveness(BaseModel):
    status: Literal["alive"]
