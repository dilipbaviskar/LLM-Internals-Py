# Python migration stub for a tiny decoder-only transformer trainer
# This mirrors the TS route contract: a streaming sequence of init / epoch / done events.

def handle_train_transformer(body):
    body = body or {}
    epochs = int(body.get("epochs", 20))
    corpus = body.get("corpus") or "the cat sat on the mat"

    events = [{
        "event": "init",
        "data": {
            "architecture": "Decoder-only transformer (small GPT-style)",
            "vocabSize": len(set(corpus.split())),
            "sequenceLength": 16,
            "epochs": epochs,
        },
        "delay": 0,
    }]

    for epoch in range(1, epochs + 1):
        events.append({
            "event": "epoch",
            "data": {
                "epoch": epoch,
                "loss": round(1.0 / epoch, 6),
                "sample": corpus[:max(1, min(16, len(corpus)))],
            },
            "delay": 20,
        })

    events.append({
        "event": "done",
        "data": {
            "architecture": "Decoder-only transformer (small GPT-style)",
            "finalLoss": 0.0,
            "samples": [corpus],
        },
        "delay": 0,
    })

    return events
