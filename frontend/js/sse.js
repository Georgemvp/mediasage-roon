/** Resilient SSE stream reader with named AbortControllers, CRLF normalization, and drop protection. */

const _controllers = new Map();

export function abortStream(name) {
    const prev = _controllers.get(name);
    if (prev) {
        prev.abort();
        _controllers.delete(name);
    }
}

export function abortAllStreams() {
    for (const ctrl of _controllers.values()) {
        ctrl.abort();
    }
    _controllers.clear();
}

export async function readSseStream(name, url, body, { onEvent, onError, onComplete } = {}) {
    abortStream(name);
    const controller = new AbortController();
    _controllers.set(name, controller);

    let finished = false;
    const finishError = (msg) => {
        if (finished) return;
        finished = true;
        if (onError) onError(msg);
    };
    const finishComplete = (data) => {
        if (finished) return;
        finished = true;
        if (onComplete) onComplete(data);
    };

    try {
        const res = await fetch(url, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(body),
            signal: controller.signal,
        });
        if (!res.ok) {
            let detail = `HTTP ${res.status}`;
            try {
                const errJson = await res.json();
                detail = errJson?.detail || errJson?.message || detail;
            } catch {
                // ignore
            }
            finishError(detail);
            return;
        }
        if (!res.body) {
            finishError('Streaming is not supported by this browser.');
            return;
        }

        const reader = res.body.getReader();
        const decoder = new TextDecoder();
        let buffer = '';
        let currentEvent = '';
        let dataLines = [];

        const dispatch = () => {
            if (!dataLines.length) {
                currentEvent = '';
                return;
            }
            const raw = dataLines.join('\n');
            const ev = (currentEvent || 'message').trim();
            currentEvent = '';
            dataLines = [];
            let payload = raw;
            try {
                payload = JSON.parse(raw);
            } catch {
                // keep raw string
            }
            if (ev === 'error') {
                const msg = (payload && typeof payload === 'object' && payload.message) ? payload.message : String(payload);
                finishError(msg || 'Stream error');
                try { reader.cancel(); } catch { /* ignore */ }
                return;
            }
            if (onEvent) onEvent(ev, payload);
            if (ev === 'complete') {
                finishComplete(payload);
            }
        };

        while (true) {
            const { done, value } = await reader.read();
            if (done) break;
            buffer += decoder.decode(value, { stream: true });
            const lines = buffer.split(/\r?\n/);
            buffer = lines.pop() ?? '';
            for (const line of lines) {
                if (finished) break;
                if (line.startsWith(':')) continue;
                if (line === '') {
                    dispatch();
                } else if (line.startsWith('event:')) {
                    currentEvent = line.slice(6).trim();
                } else if (line.startsWith('data:')) {
                    dataLines.push(line.slice(5).replace(/^ /, ''));
                }
            }
            if (finished) break;
        }
        if (!finished && dataLines.length) {
            dispatch();
        }
        if (!finished) {
            finishError('Connection closed before the stream finished. Please try again.');
        }
    } catch (err) {
        if (err && err.name === 'AbortError') {
            return; // intentional cancel
        }
        finishError(err?.message || 'Network error while streaming');
    } finally {
        if (_controllers.get(name) === controller) {
            _controllers.delete(name);
        }
    }
}
