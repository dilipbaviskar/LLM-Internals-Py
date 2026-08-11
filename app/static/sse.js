// Client-side SSE reader — POSTs a request and reads the streaming response,
// parsing "data:" lines as JSON and calling onEvent for each one.
// Mirrors src/client/lib/sse.ts ("json" mode).

export async function readSSE({ endpoint, body, onEvent, onOpen }) {
  const response = await fetch(endpoint, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });

  if (!response.ok) {
    let error = `Request failed (${response.status})`;
    try {
      const data = await response.json();
      if (data?.detail) {
        error = Array.isArray(data.detail)
          ? data.detail.map((d) => d.msg).join(", ")
          : String(data.detail);
      }
    } catch {
      // ignore parse failure, use default message
    }
    return { ok: false, error };
  }

  onOpen?.();

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;

    buffer += decoder.decode(value, { stream: true });
    const lines = buffer.split("\n");
    buffer = lines.pop();

    for (const line of lines) {
      if (line.startsWith("event:")) continue;
      if (line.startsWith("data: ")) {
        try {
          onEvent(JSON.parse(line.slice(6)));
        } catch {
          // ignore malformed frame
        }
      }
    }
  }

  return { ok: true };
}
