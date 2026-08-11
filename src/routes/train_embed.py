# Python migration stub for Word2Vec-style skip-gram training
# This mirrors the TS route contract: a streaming sequence of init / epoch / done events.

def handle_train_embed(body):
    body = body or {}
    epochs = int(body.get("epochs", 20))
    vocabulary = body.get("queryWords") or ["the", "cat", "sat"]

    events = [{
        "event": "init",
        "data": {
            "vocabSize": len(vocabulary),
            "dimensions": 4,
            "trainingPairs": max(1, epochs * len(vocabulary)),
        },
        "delay": 0,
    }]

    for epoch in range(1, epochs + 1):
        loss = (1.0 / max(1, epoch))
        events.append({
            "event": "epoch",
            "data": {
                "epoch": epoch,
                "loss": round(loss, 6),
            },
            "delay": 20,
        })

    events.append({
        "event": "done",
        "data": {
            "embeddings": {
                word: [0.0, 0.0, 0.0, 0.0] for word in vocabulary
            },
            "neighbors": [
                {"word": word, "distance": 0.0} for word in vocabulary
            ],
            "similarity": [],
            "analogies": [],
        },
        "delay": 0,
    })

    return events
