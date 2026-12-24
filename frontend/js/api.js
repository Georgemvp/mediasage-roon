/** Shared API, escaping, and utility helpers (ES module, zero build step). */

export function escapeHtml(str) {
    if (str === null || str === undefined) return '';
    return String(str)
        .replace(/&/g, '&amp;')
        .replace(/</g, '&lt;')
        .replace(/>/g, '&gt;')
        .replace(/"/g, '&quot;')
        .replace(/'/g, '&#39;');
}

export function safeArtUrl(url) {
    if (!url || typeof url !== 'string') return '';
    const trimmed = url.trim();
    if (trimmed.startsWith('/')) return trimmed;
    try {
        const parsed = new URL(trimmed, window.location.origin);
        if (parsed.protocol === 'http:' || parsed.protocol === 'https:') {
            return parsed.href;
        }
    } catch {
        return '';
    }
    return '';
}

export async function apiCall(path, options = {}) {
    const { timeout = 30000, ...fetchOpts } = options;
    const controller = new AbortController();
    const externalSignal = fetchOpts.signal;
    if (externalSignal) {
        if (externalSignal.aborted) {
            controller.abort();
        } else {
            externalSignal.addEventListener('abort', () => controller.abort(), { once: true });
        }
    }
    const timer = timeout > 0 ? setTimeout(() => controller.abort(), timeout) : null;
    try {
        const headers = { ...(fetchOpts.headers || {}) };
        if (fetchOpts.body && !headers['Content-Type']) {
            headers['Content-Type'] = 'application/json';
        }
        const res = await fetch(path, { ...fetchOpts, headers, signal: controller.signal });
        if (!res.ok) {
            let detail = `HTTP ${res.status}`;
            try {
                const body = await res.json();
                detail = body?.detail || body?.error || body?.message || detail;
            } catch {
                // ignore non-JSON error body
            }
            const err = new Error(detail);
            err.status = res.status;
            throw err;
        }
        if (res.status === 204 || res.headers.get('content-length') === '0') {
            return null;
        }
        const ct = res.headers.get('content-type') || '';
        if (ct.includes('application/json')) {
            return await res.json();
        }
        return await res.text();
    } finally {
        if (timer) clearTimeout(timer);
    }
}

export function debounce(fn, delayMs = 200) {
    let timer = null;
    return (...args) => {
        if (timer) clearTimeout(timer);
        timer = setTimeout(() => fn(...args), delayMs);
    };
}
