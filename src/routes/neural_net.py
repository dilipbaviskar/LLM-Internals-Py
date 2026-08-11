import math
import random

XOR_INPUTS = [[0, 0], [0, 1], [1, 0], [1, 1]]
XOR_TARGETS = [0, 1, 1, 0]


def sigmoid(x):
    return 1 / (1 + math.exp(-x))


def sigmoid_deriv(s):
    return s * (1 - s)


def rand_weight():
    return random.uniform(-1, 1)


def train_single_layer(epochs):
    w1 = rand_weight()
    w2 = rand_weight()
    bias = 0.0
    lr = 1.0
    step = max(1, epochs // 50)

    events = []
    for epoch in range(epochs + 1):
        total_loss = 0.0
        for x1, x2 in XOR_INPUTS:
            target = XOR_TARGETS[XOR_INPUTS.index([x1, x2])]
            output = sigmoid(x1 * w1 + x2 * w2 + bias)
            error = output - target
            total_loss += error * error
            delta = error * sigmoid_deriv(output)
            w1 -= lr * delta * x1
            w2 -= lr * delta * x2
            bias -= lr * delta

        loss = total_loss / 4
        if epoch % step == 0 or epoch == epochs:
            events.append({"event": "epoch", "data": {"epoch": epoch, "loss": round(loss, 6)}, "delay": 20})

    predictions = []
    for idx, inp in enumerate(XOR_INPUTS):
        actual = sigmoid(inp[0] * w1 + inp[1] * w2 + bias)
        predictions.append({
            "input": inp,
            "expected": XOR_TARGETS[idx],
            "actual": round(actual, 2),
        })

    verdict = "SUCCESS — network learned XOR" if all(abs(item["actual"] - item["expected"]) < 0.1 for item in predictions) else "FAILED — loss stuck, predictions are random guesses"
    weights = {"type": "single-layer", "w1": w1, "w2": w2, "bias": bias}
    events.append({
        "event": "done",
        "data": {
            "architecture": "Single-Layer Perceptron (2 → 1)",
            "predictions": predictions,
            "verdict": verdict,
            "weights": weights,
        },
        "delay": 0,
    })
    return events


def train_multi_layer(epochs):
    hidden = 4
    lr = 1.0
    w1 = [[rand_weight() for _ in range(hidden)] for _ in range(2)]
    b1 = [0.0 for _ in range(hidden)]
    w2 = [rand_weight() for _ in range(hidden)]
    b2 = 0.0
    step = max(1, epochs // 50)

    events = []
    for epoch in range(epochs + 1):
        total_loss = 0.0
        for idx, inp in enumerate(XOR_INPUTS):
            x1, x2 = inp
            target = XOR_TARGETS[idx]
            hidden_values = []
            for j in range(hidden):
                hidden_values.append(sigmoid(x1 * w1[0][j] + x2 * w1[1][j] + b1[j]))

            sum_out = b2
            for j in range(hidden):
                sum_out += hidden_values[j] * w2[j]
            output = sigmoid(sum_out)
            error = output - target
            total_loss += error * error
            output_delta = error * sigmoid_deriv(output)

            hidden_delta = []
            for j in range(hidden):
                hidden_delta.append(output_delta * w2[j] * sigmoid_deriv(hidden_values[j]))

            for j in range(hidden):
                w2[j] -= lr * output_delta * hidden_values[j]
            b2 -= lr * output_delta

            for j in range(hidden):
                for k in range(2):
                    w1[k][j] -= lr * hidden_delta[j] * [x1, x2][k]
                b1[j] -= lr * hidden_delta[j]

        loss = total_loss / 4
        if epoch % step == 0 or epoch == epochs:
            events.append({"event": "epoch", "data": {"epoch": epoch, "loss": round(loss, 6)}, "delay": 20})

    predictions = []
    for idx, inp in enumerate(XOR_INPUTS):
        x1, x2 = inp
        hidden_values = []
        for j in range(hidden):
            hidden_values.append(sigmoid(x1 * w1[0][j] + x2 * w1[1][j] + b1[j]))
        sum_out = b2
        for j in range(hidden):
            sum_out += hidden_values[j] * w2[j]
        actual = sigmoid(sum_out)
        predictions.append({
            "input": list(inp),
            "expected": XOR_TARGETS[idx],
            "actual": round(actual, 2),
        })

    verdict = "SUCCESS — network learned XOR via backpropagation" if all(abs(item["actual"] - item["expected"]) < 0.1 for item in predictions) else "FAILED — network did not converge, try more epochs"
    weights = {"type": "multi-layer", "w1": w1, "b1": b1, "w2": w2, "b2": b2}
    events.append({
        "event": "done",
        "data": {
            "architecture": "Multi-Layer Network (2 → 4 → 1)",
            "predictions": predictions,
            "verdict": verdict,
            "weights": weights,
        },
        "delay": 0,
    })
    return events


def handle_neural_net(body):
    mode = body.get("mode", "multi-layer")
    epochs = int(body.get("epochs", 50))
    if mode == "single-layer":
        return train_single_layer(epochs)
    return train_multi_layer(epochs)
