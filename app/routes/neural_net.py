"""
Neural network training for the XOR problem - single-layer vs. multi-layer.

This demonstrates the foundational story of neural networks. In 1958, Frank
Rosenblatt built the Perceptron - a single-layer network that could learn simple
classifications. In 1969, Minsky and Papert proved it couldn't solve XOR (exclusive
or), triggering the first "AI winter."

The breakthrough came in 1986 when Rumelhart, Hinton, and Williams described
backpropagation - a method for training multi-layer networks.
See https://www.nature.com/articles/323533a0

Direct port of src/routes/neural-net/{index,train,serialize}.ts.

SSE event flow:
1. "epoch" x ~50 - loss values during training (throttled to ~50 updates)
2. "done" - architecture, predictions for all 4 XOR inputs, and verdict
"""

from __future__ import annotations

import asyncio
import json
import math
import random
from pathlib import Path
from typing import Any

from fastapi import APIRouter
from fastapi.responses import StreamingResponse

from app.schemas import NeuralNetRequest
from app.sse import sse_response_generator

router = APIRouter()

DATA_DIR = Path(__file__).resolve().parent.parent.parent / ".data"

XOR_INPUTS = [[0, 0], [0, 1], [1, 0], [1, 1]]
XOR_TARGETS = [0, 1, 1, 0]


def sigmoid(x: float) -> float:
    """Squashes any number into the range (0, 1)."""
    return 1 / (1 + math.exp(-x))


def sigmoid_deriv(s: float) -> float:
    """Derivative of sigmoid, taking the sigmoid OUTPUT (not raw input)."""
    return s * (1 - s)


def rand_weight() -> float:
    """Random weight in [-1, 1]."""
    return random.random() * 2 - 1


async def save_network(network: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(network, indent=2) + "\n")


async def train_single_layer(epochs: int):
    """
    Trains a single-layer perceptron on XOR. This will FAIL.

    A single-layer perceptron can only learn linearly separable problems. XOR
    isn't linearly separable, so loss gets stuck around 0.25 and predictions
    hover near 0.5 (random guessing).

    Architecture: 2 inputs -> 1 output (sigmoid), gradient descent with MSE loss.
    Yields epoch results at ~50 intervals, then a final result dict.
    """
    w1 = rand_weight()
    w2 = rand_weight()
    bias = 0.0
    lr = 1.0

    step = max(1, epochs // 50)

    for epoch in range(epochs + 1):
        total_loss = 0.0

        for i in range(4):
            x1, x2 = XOR_INPUTS[i]
            target = XOR_TARGETS[i]

            output = sigmoid(x1 * w1 + x2 * w2 + bias)
            error = output - target
            total_loss += error * error

            delta = error * sigmoid_deriv(output)
            w1 -= lr * delta * x1
            w2 -= lr * delta * x2
            bias -= lr * delta

        loss = total_loss / 4

        if epoch % step == 0 or epoch == epochs:
            yield {"epoch": epoch, "loss": round(loss, 6)}
            await asyncio.sleep(0)

    weights = {"type": "single-layer", "w1": w1, "w2": w2, "bias": bias}

    predictions = []
    for i, inp in enumerate(XOR_INPUTS):
        actual = round(sigmoid(inp[0] * w1 + inp[1] * w2 + bias), 2)
        predictions.append({"input": inp, "expected": XOR_TARGETS[i], "actual": actual})

    success = all(abs(p["actual"] - p["expected"]) < 0.1 for p in predictions)

    yield {
        "architecture": "Single-Layer Perceptron (2 -> 1)",
        "predictions": predictions,
        "verdict": (
            "SUCCESS - network learned XOR"
            if success
            else "FAILED - loss stuck, predictions are random guesses"
        ),
        "weights": weights,
    }


async def train_multi_layer(epochs: int):
    """
    Trains a multi-layer network on XOR using backpropagation. This SUCCEEDS.

    Architecture: 2 inputs -> 4 hidden (sigmoid) -> 1 output (sigmoid).
    Yields epoch results at ~50 intervals, then a final result dict.
    """
    hidden_n = 4
    lr = 1.0

    # Weights: input (2) -> hidden (4)
    w1 = [[rand_weight() for _ in range(hidden_n)] for _ in range(2)]
    b1 = [0.0] * hidden_n

    # Weights: hidden (4) -> output (1)
    w2 = [rand_weight() for _ in range(hidden_n)]
    b2 = 0.0

    step = max(1, epochs // 50)

    for epoch in range(epochs + 1):
        total_loss = 0.0

        for i in range(4):
            x1, x2 = XOR_INPUTS[i]
            target = XOR_TARGETS[i]

            # Forward: input -> hidden
            hidden = [sigmoid(x1 * w1[0][j] + x2 * w1[1][j] + b1[j]) for j in range(hidden_n)]

            # Forward: hidden -> output
            s = b2 + sum(hidden[j] * w2[j] for j in range(hidden_n))
            output = sigmoid(s)

            error = output - target
            total_loss += error * error

            # Backward: output layer
            output_delta = error * sigmoid_deriv(output)

            # Backward: hidden layer
            hidden_delta = [output_delta * w2[j] * sigmoid_deriv(hidden[j]) for j in range(hidden_n)]

            # Update: hidden -> output weights
            for j in range(hidden_n):
                w2[j] -= lr * output_delta * hidden[j]
            b2 -= lr * output_delta

            # Update: input -> hidden weights
            inputs = [x1, x2]
            for j in range(hidden_n):
                for k in range(2):
                    w1[k][j] -= lr * hidden_delta[j] * inputs[k]
                b1[j] -= lr * hidden_delta[j]

        loss = total_loss / 4

        if epoch % step == 0 or epoch == epochs:
            yield {"epoch": epoch, "loss": round(loss, 6)}
            await asyncio.sleep(0)

    weights = {"type": "multi-layer", "w1": w1, "b1": b1, "w2": w2, "b2": b2}

    predictions = []
    for i, inp in enumerate(XOR_INPUTS):
        x1, x2 = inp
        hidden = [sigmoid(x1 * w1[0][j] + x2 * w1[1][j] + b1[j]) for j in range(hidden_n)]
        s = b2 + sum(hidden[j] * w2[j] for j in range(hidden_n))
        actual = round(sigmoid(s), 2)
        predictions.append({"input": inp, "expected": XOR_TARGETS[i], "actual": actual})

    success = all(abs(p["actual"] - p["expected"]) < 0.1 for p in predictions)

    yield {
        "architecture": "Multi-Layer Network (2 -> 4 -> 1)",
        "predictions": predictions,
        "verdict": (
            "SUCCESS - network learned XOR via backpropagation"
            if success
            else "FAILED - network did not converge, try more epochs"
        ),
        "weights": weights,
    }


def _is_train_result(value: dict[str, Any]) -> bool:
    return "predictions" in value


@router.post("/neural-net")
async def neural_net(body: NeuralNetRequest) -> StreamingResponse:
    trainer = train_single_layer(body.epochs) if body.mode == "single-layer" else train_multi_layer(body.epochs)

    async def produce(emit) -> None:
        async for result in trainer:
            if _is_train_result(result):
                await save_network(result["weights"], DATA_DIR / f"{body.mode}-weights.json")
                payload = {k: v for k, v in result.items() if k != "weights"}
                await emit(payload, "done")
            else:
                await emit(result, "epoch", 0.02)

    return StreamingResponse(sse_response_generator(produce), media_type="text/event-stream")
