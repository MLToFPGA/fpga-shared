from __future__ import annotations

import json
from enum import StrEnum
from pathlib import Path

import yaml
from pydantic import BaseModel, Field, model_validator


class PipelineStrategy(StrEnum):
    Latency = "Latency"
    Resource = "Resource"
    ResourceUnrolled = "Resource_Unrolled"
    DistributedArithmetic = "Distributed_Arithmetic"


class IOType(StrEnum):
    IO_PARALLEL = "io_parallel"
    IO_STREAM = "io_stream"


class OptimizerConfig(BaseModel):
    target_architecture: str
    max_size: int
    pipeline_strategy: PipelineStrategy = PipelineStrategy.Latency
    io_type: IOType = IOType.IO_PARALLEL
    reuse_factor: int = Field(
        default=1,
        ge=1,
        description="MAC unit reuse factor; higher = smaller area, lower throughput",
    )
    pruning_sparsity: float = Field(
        default=0.0,
        ge=0.0,
        lt=1.0,
        description="Target weight sparsity from 0 (none) to <1 (fraction pruned)",
    )
    bits: int = Field(
        default=16,
        ge=1,
        description="Total bitwidth for fixed-point quantization "
        + "(ignored if bitwidth is not int)",
    )
    integer_bits: int = Field(
        default=6,
        ge=0,
        description=(
            "Number of integer bits for fixed-point quantization "
            + "(ignored if bitwidth is not int)"
        ),
    )

    @model_validator(mode="after")
    def check_bits(self) -> OptimizerConfig:
        if self.integer_bits >= self.bits:
            raise ValueError(
                f"integer_bits ({self.integer_bits}) must be less than bits "
                + f"({self.bits})"
            )
        return self


class ModelConfig(BaseModel):
    optimizer_config: OptimizerConfig

    @classmethod
    def from_file(cls, path: str | Path) -> ModelConfig:
        path = Path(path)
        with path.open() as f:
            match path.suffix:
                case ".yaml" | ".yml":
                    data = yaml.safe_load(f)
                case ".json":
                    data = json.load(f)
                case _:
                    raise ValueError(
                        f"Unsupported config format: {path.suffix!r} "
                        + "(expected .yaml, .yml, or .json)"
                    )
        return cls.model_validate(data)