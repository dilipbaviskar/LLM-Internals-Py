const routeMeta = {
  'simple-chat': {
    title: 'Simple Chat',
    endpoint: '/simple-chat',
    panel: 'simple-chat-form',
    buildPayload: () => ({ message: document.getElementById('message-input').value || '' }),
  },
  'bpe-tokenize': {
    title: 'BPE Tokenizer',
    endpoint: '/bpe-tokenize',
    panel: 'bpe-form',
    buildPayload: () => ({ message: document.getElementById('bpe-input').value || '' }),
  },
  'neural-net': {
    title: 'Neural Net',
    endpoint: '/neural-net',
    panel: 'neural-form',
    buildPayload: () => ({
      mode: document.getElementById('neural-mode').value,
      epochs: Number(document.getElementById('neural-epochs').value || 50),
    }),
  },
  'train-embed': {
    title: 'Embedding Train',
    endpoint: '/train-embed',
    panel: 'embed-form',
    buildPayload: () => ({
      epochs: Number(document.getElementById('embed-epochs').value || 20),
      queryWords: (document.getElementById('embed-words').value || 'the cat sat')
        .trim()
        .split(/\s+/)
        .filter(Boolean),
    }),
  },
  'train-transformer': {
    title: 'Transformer Train',
    endpoint: '/train-transformer',
    panel: 'transformer-form',
    buildPayload: () => ({
      epochs: Number(document.getElementById('transformer-epochs').value || 20),
      corpus: document.getElementById('transformer-corpus').value || 'the cat sat on the mat',
    }),
  }
};

let currentRoute = 'simple-chat';

function selectRoute(name) {
  currentRoute = name;
  document.getElementById('route-title').textContent = routeMeta[name].title;
  document.getElementById('panel-title').textContent = name === 'simple-chat' ? 'Prompt' : routeMeta[name].title;

  document.querySelectorAll('[data-route]').forEach((el) => {
    el.classList.toggle('active', el.dataset.route === name);
  });

  document.querySelectorAll('.route-form').forEach((el) => {
    el.classList.toggle('hidden', el.id !== routeMeta[name].panel);
    el.classList.toggle('visible', el.id === routeMeta[name].panel);
  });

  clearLog();
}

function clearLog() {
  const log = document.getElementById('event-log');
  log.innerHTML = '<div class="empty-state">No events yet</div>';
}

async function runRoute() {
  const meta = routeMeta[currentRoute];
  const log = document.getElementById('event-log');

  clearLog();

  const response = await fetch(`http://127.0.0.1:8000${meta.endpoint}`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(meta.buildPayload())
  });

  if (!response.ok || !response.body) {
    log.innerHTML = `<div class="event-row error"><div class="event-name">error</div><div class="event-body">HTTP ${response.status}</div></div>`;
    return;
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = '';

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;

    buffer += decoder.decode(value, { stream: true });
    const parts = buffer.split('\n\n');
    buffer = parts.pop() || '';

    for (const part of parts) {
      const eventLines = part.split('\n');
      const eventName = eventLines.find(line => line.startsWith('event:'))?.replace('event:', '').trim();
      const dataLine = eventLines.find(line => line.startsWith('data:'))?.replace('data:', '').trim();

      if (!eventName) continue;

      let payload = '{}';
      if (dataLine) {
        try {
          payload = JSON.parse(dataLine);
        } catch (e) {
          payload = dataLine;
        }
      }

      const row = document.createElement('div');
      row.className = `event-row ${eventName === 'error' ? 'error' : ''}`;
      row.innerHTML = `<div class="event-name">${eventName}</div><div class="event-body">${JSON.stringify(payload, null, 2)}</div>`;
      log.appendChild(row);
    }
  }
}

function bindEvents() {
  document.querySelectorAll('[data-route]').forEach((button) => {
    button.addEventListener('click', () => {
      selectRoute(button.dataset.route);
    });
  });

  document.getElementById('run-button').addEventListener('click', async () => {
    await runRoute();
  });

  document.getElementById('clear-button').addEventListener('click', clearLog);
}

function init() {
  bindEvents();
  clearLog();
}

init();
