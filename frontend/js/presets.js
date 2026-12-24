/** Saved prompt & filter presets bar (GET/POST/DELETE /api/presets). */

import { apiCall, escapeHtml } from './api.js';

export async function renderPresetsBar(container, { onApply, onToast } = {}) {
    if (!container) return;
    try {
        const data = await apiCall('/api/presets');
        const presets = data?.presets || [];
        if (!presets.length) {
            container.innerHTML = '';
            return;
        }
        container.innerHTML = `
            <span class="presets-label">Presets:</span>
            ${presets.map((p) => `
                <span class="preset-chip">
                    <button type="button" class="prompt-pill" data-preset-apply="${escapeHtml(p.id)}">${escapeHtml(p.name)}</button>
                    <button type="button" class="preset-delete" data-preset-del="${escapeHtml(p.id)}" aria-label="Delete preset ${escapeHtml(p.name)}">&times;</button>
                </span>
            `).join('')}
        `;
        container.onclick = async (e) => {
            const apply = e.target.closest('[data-preset-apply]');
            if (apply) {
                const found = presets.find((p) => p.id === apply.dataset.presetApply);
                if (found && onApply) onApply(found);
                return;
            }
            const del = e.target.closest('[data-preset-del]');
            if (del) {
                try {
                    await apiCall(`/api/presets/${encodeURIComponent(del.dataset.presetDel)}`, { method: 'DELETE' });
                    if (onToast) onToast('Preset verwijderd', 'success');
                    renderPresetsBar(container, { onApply, onToast });
                } catch (err) {
                    if (onToast) onToast(err.message, 'error');
                }
            }
        };
    } catch {
        container.innerHTML = '';
    }
}

export async function promptAndSavePreset(prompt, filters, { onSaved, onToast } = {}) {
    if (!prompt || !prompt.trim()) {
        if (onToast) onToast('Vul eerst een prompt in', 'error');
        return;
    }
    const name = window.prompt('Naam voor deze preset:', prompt.trim().slice(0, 32));
    if (!name || !name.trim()) return;
    try {
        await apiCall('/api/presets', {
            method: 'POST',
            body: JSON.stringify({ name: name.trim(), prompt: prompt.trim(), filters: filters || {} }),
        });
        if (onToast) onToast('Preset opgeslagen', 'success');
        if (onSaved) onSaved();
    } catch (err) {
        if (onToast) onToast(err.message, 'error');
    }
}
