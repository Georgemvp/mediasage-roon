/** Enhanced schedules panel: Dagdeelmix, Ontdekkingsmix, Tracks drawer, History drawer, Edit & Roon play. */

import { apiCall, escapeHtml } from './api.js';
import { openRoonPicker, isRoonConnected } from './roon.js';

let _onToast = () => {};
let _onRefreshList = () => {};

export function initSchedulesPanel({ onToast, onRefreshList } = {}) {
    if (onToast) _onToast = onToast;
    if (onRefreshList) _onRefreshList = onRefreshList;
}

export function formatScheduleFrequency(s) {
    if (s.frequency === 'dayparts') return 'Elk dagdeel (05/11/17/23u)';
    const days = ['maandag', 'dinsdag', 'woensdag', 'donderdag', 'vrijdag', 'zaterdag', 'zondag'];
    const hh = String(s.hour ?? 0).padStart(2, '0') + ':00';
    if (s.frequency === 'weekly') return `Elke ${days[s.weekday] || 'week'} om ${hh}`;
    return `Elke dag om ${hh}`;
}

export function renderSpecialMixesMount(container) {
    if (!container) return;
    let panel = container.querySelector('#special-mixes-panel');
    if (!panel) {
        panel = document.createElement('div');
        panel.id = 'special-mixes-panel';
        panel.className = 'special-mixes-panel';
        container.prepend(panel);
    }
    loadSpecialMixes(panel);
}

async function loadSpecialMixes(panel) {
    try {
        const [dp, disc] = await Promise.all([apiCall('/api/dayparts'), apiCall('/api/discovery')]);
        const coming = dp?.coming ? `${dp.coming.label || dp.coming.daypart || ''}` : '';
        const history = Array.isArray(disc?.history) ? disc.history : [];
        const latest = history[0]?.description || 'Nog geen eerdere hoeken';
        panel.innerHTML = `
            <div class="special-mix-card">
                <div class="special-mix-head">
                    <strong>Dagdeelmix</strong>
                    <span class="meta-pill">${escapeHtml(coming || 'automatisch')}</span>
                </div>
                <p class="filter-hint">Één meebewegende playlist die elk dagdeel vers gevuld wordt (weer + seizoen).</p>
                <button type="button" class="btn btn-secondary btn-sm" data-create-daypart ${dp?.state?.running ? 'disabled' : ''}>
                    ${dp?.state?.running ? 'Bezig...' : 'Maak Dagdeelmix'}
                </button>
            </div>
            <div class="special-mix-card">
                <div class="special-mix-head">
                    <strong>Ontdekkingsmix</strong>
                    <span class="meta-pill">wekelijks</span>
                </div>
                <p class="filter-hint">Laatste klankhoek: ${escapeHtml(latest.slice(0, 120))}</p>
                <button type="button" class="btn btn-secondary btn-sm" data-create-discovery ${disc?.state?.running ? 'disabled' : ''}>
                    ${disc?.state?.running ? 'Bezig...' : 'Maak Ontdekkingsmix'}
                </button>
            </div>
        `;
        panel.onclick = async (e) => {
            if (e.target.closest('[data-create-daypart]')) {
                try {
                    await apiCall('/api/dayparts/playlist', { method: 'POST', body: JSON.stringify({}) });
                    _onToast('Dagdeelmix wordt aangemaakt...', 'success');
                    loadSpecialMixes(panel);
                } catch (err) {
                    _onToast(err.message, 'error');
                }
            } else if (e.target.closest('[data-create-discovery]')) {
                try {
                    await apiCall('/api/discovery/playlist', { method: 'POST', body: JSON.stringify({}) });
                    _onToast('Ontdekkingsmix wordt aangemaakt...', 'success');
                    loadSpecialMixes(panel);
                } catch (err) {
                    _onToast(err.message, 'error');
                }
            }
        };
    } catch {
        panel.innerHTML = '';
    }
}

export function buildScheduleExtraActions(s) {
    const roonBtn = isRoonConnected()
        ? `<button type="button" class="btn btn-secondary btn-sm" data-sched-roon="${escapeHtml(s.id)}" data-sched-title="${escapeHtml(s.playlist_title)}">Roon</button>`
        : '';
    return `
        ${roonBtn}
        <button type="button" class="btn btn-secondary btn-sm" data-sched-tracks="${escapeHtml(s.id)}">Tracks</button>
        <button type="button" class="btn btn-secondary btn-sm" data-sched-history="${escapeHtml(s.id)}">Historie</button>
        <button type="button" class="btn btn-secondary btn-sm" data-sched-cover="${escapeHtml(s.id)}">Cover</button>
        <button type="button" class="btn btn-secondary btn-sm" data-sched-del-all="${escapeHtml(s.id)}">Verwijder alles</button>
    `;
}

export async function handleScheduleExtraClick(target, rowEl) {
    const roon = target.closest('[data-sched-roon]');
    if (roon) {
        openRoonPicker({ schedule_id: roon.dataset.schedRoon, title: roon.dataset.schedTitle });
        return true;
    }
    const coverBtn = target.closest('[data-sched-cover]');
    if (coverBtn) {
        try {
            await apiCall(`/api/schedules/${encodeURIComponent(coverBtn.dataset.schedCover)}/cover`, { method: 'POST' });
            _onToast('Cover vernieuwd', 'success');
        } catch (err) {
            _onToast(err.message, 'error');
        }
        return true;
    }
    const delAll = target.closest('[data-sched-del-all]');
    if (delAll) {
        if (!window.confirm('Schedule én de playlist in Plex/Roon verwijderen?')) return true;
        try {
            await apiCall(`/api/schedules/${encodeURIComponent(delAll.dataset.schedDelAll)}?delete_playlist=true`, {
                method: 'DELETE',
            });
            _onToast('Schedule en playlist verwijderd', 'success');
            _onRefreshList();
        } catch (err) {
            _onToast(err.message, 'error');
        }
        return true;
    }
    const tracksBtn = target.closest('[data-sched-tracks]');
    if (tracksBtn && rowEl) {
        toggleDrawer(rowEl, 'tracks', tracksBtn.dataset.schedTracks);
        return true;
    }
    const histBtn = target.closest('[data-sched-history]');
    if (histBtn && rowEl) {
        toggleDrawer(rowEl, 'history', histBtn.dataset.schedHistory);
        return true;
    }
    return false;
}

async function toggleDrawer(rowEl, kind, scheduleId) {
    let drawer = rowEl.querySelector('.schedule-drawer');
    if (drawer && drawer.dataset.kind === kind) {
        drawer.remove();
        return;
    }
    if (drawer) drawer.remove();
    drawer = document.createElement('div');
    drawer.className = 'schedule-drawer';
    drawer.dataset.kind = kind;
    drawer.innerHTML = '<div class="filter-hint">Laden...</div>';
    rowEl.appendChild(drawer);

    try {
        if (kind === 'history') {
            const data = await apiCall(`/api/schedules/${encodeURIComponent(scheduleId)}/history`);
            const runs = data?.runs || [];
            if (!runs.length) {
                drawer.innerHTML = '<p class="filter-hint">Nog geen runs vastgelegd.</p>';
                return;
            }
            drawer.innerHTML = runs.slice(0, 10).map((r) => `
                <div class="drawer-row">
                    <span>${escapeHtml((r.run_at || '').slice(0, 16).replace('T', ' '))}</span>
                    <span>${escapeHtml(r.label || '')}</span>
                    <span>${r.duration_s ? `${Math.round(r.duration_s)}s` : ''}</span>
                    <span>${r.cost ? `$${Number(r.cost).toFixed(4)}` : ''}</span>
                </div>`).join('');
        } else {
            const data = await apiCall(`/api/schedules/${encodeURIComponent(scheduleId)}/tracks`);
            const tracks = data?.tracks || [];
            if (!tracks.length) {
                drawer.innerHTML = '<p class="filter-hint">Geen tracks in deze playlist.</p>';
                return;
            }
            drawer.innerHTML = `<div class="filter-hint">Energieboog: ${escapeHtml(data.arc || 'none')}</div>` +
                tracks.map((t) => {
                    const badges = [
                        t.bpm ? `${t.bpm} bpm` : '',
                        t.camelot || '',
                        t.energy !== null && t.energy !== undefined ? `E:${Math.round(t.energy * 100)}` : '',
                        t.heard ? 'Gehoord' : '',
                        t.skipped ? 'Geskipt' : '',
                        t.banned ? 'Geband' : '',
                        t.favourite ? '★' : '',
                    ].filter(Boolean).map((b) => `<span class="sound-badge">${escapeHtml(b)}</span>`).join('');
                    return `
                        <div class="drawer-row drawer-row--track">
                            <div class="drawer-track-main">
                                <span class="drawer-track-badges">${badges}</span>
                                <span class="drawer-track-reason">${escapeHtml(t.reason || '')}</span>
                            </div>
                            <div class="drawer-track-votes">
                                <button type="button" class="btn-icon-sm" data-fb-vote="up" data-fb-rk="${escapeHtml(t.rating_key)}" data-fb-sched="${escapeHtml(scheduleId)}" aria-label="Thumbs up">&#128077;</button>
                                <button type="button" class="btn-icon-sm" data-fb-vote="down" data-fb-rk="${escapeHtml(t.rating_key)}" data-fb-sched="${escapeHtml(scheduleId)}" aria-label="Thumbs down">&#128078;</button>
                            </div>
                        </div>`;
                }).join('');
            drawer.onclick = async (e) => {
                const voteBtn = e.target.closest('[data-fb-vote]');
                if (!voteBtn) return;
                try {
                    await apiCall('/api/feedback', {
                        method: 'POST',
                        body: JSON.stringify({
                            rating_key: voteBtn.dataset.fbRk,
                            vote: voteBtn.dataset.fbVote,
                            schedule_id: voteBtn.dataset.fbSched,
                        }),
                    });
                    _onToast(voteBtn.dataset.fbVote === 'up' ? 'Gemarkeerd als favoriet' : 'Geband uit deze mix', 'success');
                } catch (err) {
                    _onToast(err.message, 'error');
                }
            };
        }
    } catch (err) {
        drawer.innerHTML = `<p class="filter-hint">${escapeHtml(err.message)}</p>`;
    }
}
