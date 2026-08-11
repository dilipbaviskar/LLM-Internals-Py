import json
import time

class SSEEmitter:
    def __init__(self, output_stream):
        self.output_stream = output_stream

    def emit(self, payload, event_name: str, delay_ms: int = 0):
        line = json.dumps(payload)
        self.output_stream.write(f"event: {event_name}\ndata: {line}\n\n".encode("utf-8"))
        self.output_stream.flush()
        if delay_ms:
            time.sleep(delay_ms / 1000)
