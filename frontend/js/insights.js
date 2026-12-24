/** Smaak & Inzichten modal: Taste AUC sparkline, A/B wave vs smooth, ListenBrainz/Roon stats, ideas, manual sync. */

import { apiCall, escapeHtml } from './api.js';

let _onToast = () => {};
let _onUsePrompt = () => {};

export function initInsights({ onToast, onUsePrompt } = {}) {
    if (onToast) _onToast = onToast;
    if (onUsePrompt) _onUsePrompt = onUsePrompt;
    if (!document.getElementById('insights-modal')) {
        const modal = document.createElement('div');
        modal.id = 'insights-modal';
        modal.className = 'modal-overlay hidden';
        modal.setAttribute('role', 'dialog');
        modal.setAttribute('aria-modal', 'true');
        modal.setAttribute('aria-labelledby', 'insights-modal-title');
        modal.innerHTML = `
            <div class="modal-card modal-card--wide">
                <button class="modal-close" type="button" data-insights-close aria-label="Close">&times;</button>
                <h2 id="insights-modal-title">Smaak &amp; Inzichten</h2>
                <div id="insights-body" class="insights-body"><div class="spinner"></div></div>
            </div>
        `;
        document.body.appendChild(modal);
        modal.addEventListener('click', async (e) => {
            if (e.target === modal || e.target.closest('[data-insights-close]')) {
                modal.classList.add('hidden');
                return;
            }
            const idea = e.target.closest('[data-idea-prompt]');
            if (idea) {
                modal.classList.add('hidden');
                _onUsePrompt(idea.dataset.ideaPrompt);
                return;
            }
            if (e.target.closest('[data-sync-moods]')) {
                try {
                    await apiCall('/api/moods/sync', { method: 'POST' });
                    _onToast('Mood-sync gestart op de achtergrond', 'success');
                } catch (err) {
                    _onToast(err.message, 'error');
                }
                return;
            }
            if (e.target.closest('[data-import-audio]')) {
                try {
                    await apiCall('/api/audio/import', { method: 'POST' });
                    _onToast('Audio-import gestart op de achtergrond', 'success');
                } catch (err) {
                    _onToast(err.message, 'error');
                }
            }
        });
    }
    document.addEventListener('keydown', (e) => {
        if (e.key === 'Escape') {
            const modal = document.getElementById('insights-modal');
            if (modal && !modal.classList.contains('hidden')) modal.classList.add('hidden');
        }
    });
}

function sparklineSvg(history) {
    if (!Array.isArray(history) || history.length < 2) return '';
    const vals = history.map((h) => Number(h.auc)).filter((v) => Number.isFinite(v));
    if (vals.length < 2) return '';
    const min = Math.min(...vals, 0.5);
    const max = Math.max(...vals, 0.9);
    const span = Math.max(0.05, max - min);
    const w = 220;
    const h = 44;
    const pts = vals.map((v, i) => {
        const x = (i / (vals.length - 1)) * w;
        const y = h - ((v - min) / span) * (h - 6) - 3;
        return `${x.toFixed(1)},${y.toFixed(1)}`;
    }).join(' ');
    return `<svg viewBox="0 0 ${w} ${h}" class="sparkline-svg" aria-label="Taste AUC trend"><polyline fill="none" stroke="var(--accent)" stroke-width="2" points="${pts}"/></svg>`;
}

export async function openInsightsModal() {
    initInsights();
    const modal = document.getElementById('insights-modal');
    const body = document.getElementById('insights-body');
    modal.classList.remove('hidden');
    body.innerHTML = '<div class="spinner"></div>';
    try {
        const [health, ins, ideas] = await Promise.all([
            apiCall('/api/health'),
            apiCall('/api/insights?days=30'),
            apiCall('/api/listening/ideas').catch(() => ({})),
        ]);
        const taste = health?.taste || {};
        const listening = health?.listening || {};
        const recs = listening.recommendations || {};
        const roonPlays = listening.roon_plays?.last_7_days || {};
        const shapes = ins?.skips?.shape || {};
        const findings = Array.isArray(ins?.findings) ? ins.findings : [];
        const ideaArtists = [
            ...(ideas?.moment || []).map((a) => ({ label: `Nu vaak: ${a}`, prompt: `Muziek in de geest van ${a}, passend bij dit moment.` })),
            ...(ideas?.repeat || []).map((a) => ({ label: `On repeat: ${a}`, prompt: `Meer zoals ${a}, maar met frisse verrassingen.` })),
            ...(ideas?.forgotten || []).map((a) => ({ label: `Lang niet gehoord: ${a}`, prompt: `Herontdek ${a} en verwante artiesten.` })),
        ].slice(0, 9);

        body.innerHTML = `
            <div class="insights-grid">
                <div class="insights-card">
                    <h3>Smaakmodel</h3>
                    <p class="insights-big">${taste.auc ? `AUC ${taste.auc}` : 'Nog niet getraind'}</p>
                    <p class="filter-hint">${taste.positives || 0} positieve tracks · nieuw AUC: ${taste.auc_new ?? '—'}</p>
                    ${sparklineSvg(taste.history)}
                </div>
                <div class="insights-card">
                    <h3>Luisterdata (7 dagen)</h3>
                    <p class="filter-hint">ListenBrainz: ${listening.listens ?? 0} listens (${listening.last_7_days ?? 0} recent)</p>
                    <p class="filter-hint">Roon: ${roonPlays.completed ?? 0} afgeluisterd · ${roonPlays.skipped ?? 0} geskipt</p>
                    <p class="filter-hint">LB recs: ${recs.cf_matched ?? 0}/${recs.cf_total ?? 0} CF · ${recs.explore_matched ?? 0}/${recs.explore_total ?? 0} Explore</p>
                </div>
                <div class="insights-card">
                    <h3>A/B Energielijn (30d)</h3>
                    <p class="filter-hint">Wave skip-rate: ${shapes.wave?.rate != null ? `${Math.round(shapes.wave.rate * 100)}% (n=${shapes.wave.n})` : '—'}</p>
                    <p class="filter-hint">Smooth skip-rate: ${shapes.smooth?.rate != null ? `${Math.round(shapes.smooth.rate * 100)}% (n=${shapes.smooth.n})` : '—'}</p>
                    <p class="filter-hint">Runs: ${ins?.runs ?? 0} · Feedback joined: ${ins?.feedback_joined ?? 0}</p>
                </div>
            </div>
            ${findings.length ? `<div class="insights-section"><h3>Opvallende patronen</h3><ul>${findings.slice(0, 4).map((f) => `<li>${escapeHtml(f.dimension)}: <strong>${escapeHtml(f.group)}</strong> (${Math.round(f.skip_rate * 100)}% vs ${Math.round(f.others * 100)}%, n=${f.n})</li>`).join('')}</ul></div>` : ''}
            ${ideaArtists.length ? `<div class="insights-section"><h3>Ideeën uit je luisterhistorie</h3><div class="chip-container">${ideaArtists.map((it) => `<button type="button" class="prompt-pill" data-idea-prompt="${escapeHtml(it.prompt)}">${escapeHtml(it.label)}</button>`).join('')}</div></div>` : ''}
            <div class="insights-actions">
                <button type="button" class="btn btn-secondary btn-sm" data-sync-moods>Sync Plex Moods</button>
                <button type="button" class="btn btn-secondary btn-sm" data-import-audio>Importeer Audio-analyse</button>
            </div>
        `;
    } catch (err) {
        body.innerHTML = `<p class="filter-hint">${escapeHtml(err.message)}</p>`;
    }
}

export async function renderPromptIdeasBar(container) {
    if (!container) return;
    try {
        const data = await apiCall('/api/listening/ideas');
        const items = [
            ...(data?.moment || []).slice(0, 2).map((a) => ({ label: `Nu: ${a}`, prompt: `Muziek in de sfeer van ${a}, passend bij dit moment.` })),
            ...(data?.repeat || []).slice(0, 2).map((a) => ({ label: `Repeat: ${a}`, prompt: `Meer zoals ${a} en verwante artiesten.` })),
            ...(data?.forgotten || []).slice(0, 2).map((a) => ({ label: `Herontdek: ${a}`, prompt: `Herontdek ${a} en vergelijkbare albums.` })),
        ];
        if (!items.length) {
            container.innerHTML = '';
            return;
        }
        container.innerHTML = items.map((it) =>
            `<button type="button" class="prompt-pill prompt-pill--idea" data-idea-prompt="${escapeHtml(it.prompt)}">${escapeHtml(it.label)}</button>`
        ).join('');
    } catch {
        container.innerHTML = '';
    }
}
