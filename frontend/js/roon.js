/** Roon Now Playing bar, transport/volume controls, and "Play on Roon" zone picker. */

import { apiCall, escapeHtml, safeArtUrl } from './api.js';

let _pollTimer = null;
let _roonStatus = null;
let _onToast = () => {};
let _onSeedFromTrack = () => {};
let _pickerContext = null;

export function initRoon({ onToast, onSeedFromTrack } = {}) {
    if (onToast) _onToast = onToast;
    if (onSeedFromTrack) _onSeedFromTrack = onSeedFromTrack;
    ensureRoonUi();
    refreshRoonBar();
    if (_pollTimer) clearInterval(_pollTimer);
    _pollTimer = setInterval(() => {
        if (!document.hidden) refreshRoonBar();
    }, 10000);
}

export function getRoonStatus() {
    return _roonStatus;
}

export function isRoonConnected() {
    return _roonStatus?.status === 'connected' && Array.isArray(_roonStatus.zones) && _roonStatus.zones.length > 0;
}

function ensureRoonUi() {
    if (!document.getElementById('roon-now-bar')) {
        const bar = document.createElement('section');
        bar.id = 'roon-now-bar';
        bar.className = 'roon-now-bar hidden';
        bar.setAttribute('aria-label', 'Roon Now Playing');
        const main = document.getElementById('main-content');
        if (main && main.parentNode) {
            main.parentNode.insertBefore(bar, main);
        }
    }
    if (!document.getElementById('roon-picker-modal')) {
        const modal = document.createElement('div');
        modal.id = 'roon-picker-modal';
        modal.className = 'modal-overlay hidden';
        modal.setAttribute('role', 'dialog');
        modal.setAttribute('aria-modal', 'true');
        modal.setAttribute('aria-labelledby', 'roon-picker-title');
        modal.innerHTML = `
            <div class="modal-card">
                <button class="modal-close" type="button" data-roon-close aria-label="Close">&times;</button>
                <h2 id="roon-picker-title">Speel af op Roon</h2>
                <p id="roon-picker-subtitle" class="play-choice-description"></p>
                <label class="checkbox-label roon-shuffle-row" id="roon-shuffle-wrap">
                    <input type="checkbox" id="roon-picker-shuffle">
                    <span>Shuffle</span>
                </label>
                <div id="roon-picker-zones" class="client-list" role="listbox" aria-label="Roon zones"></div>
                <p id="roon-picker-hint" class="filter-hint hidden"></p>
            </div>
        `;
        document.body.appendChild(modal);
        modal.addEventListener('click', (e) => {
            if (e.target === modal || e.target.closest('[data-roon-close]')) {
                closeRoonPicker();
                return;
            }
            const btn = e.target.closest('[data-roon-zone-id]');
            if (btn) playSelectedZone(btn.dataset.roonZoneId);
        });
    }
    document.addEventListener('keydown', (e) => {
        if (e.key === 'Escape') {
            const modal = document.getElementById('roon-picker-modal');
            if (modal && !modal.classList.contains('hidden')) closeRoonPicker();
        }
    });
}

export function closeRoonPicker() {
    const modal = document.getElementById('roon-picker-modal');
    if (modal) modal.classList.add('hidden');
    _pickerContext = null;
}

export async function openRoonPicker(ctx) {
    ensureRoonUi();
    _pickerContext = ctx;
    const modal = document.getElementById('roon-picker-modal');
    const sub = document.getElementById('roon-picker-subtitle');
    const list = document.getElementById('roon-picker-zones');
    const hint = document.getElementById('roon-picker-hint');
    const shuffleWrap = document.getElementById('roon-shuffle-wrap');
    sub.textContent = ctx.label || ctx.title || ctx.album || 'Kies een Roon-zone';
    shuffleWrap.classList.toggle('hidden', Boolean(ctx.album || ctx.trackTitle));
    list.innerHTML = '<div class="spinner"></div>';
    hint.classList.add('hidden');
    modal.classList.remove('hidden');

    try {
        _roonStatus = await apiCall('/api/roon');
        if (!_roonStatus?.zones?.length) {
            list.innerHTML = '';
            hint.textContent = _roonStatus?.hint || 'Geen Roon-zones beschikbaar (is Roon verbonden?).';
            hint.classList.remove('hidden');
            return;
        }
        list.innerHTML = _roonStatus.zones.map((z) => {
            const dot = z.state === 'playing' ? 'playing' : '';
            const meta = z.now_playing ? escapeHtml(z.now_playing) : escapeHtml(z.state || 'idle');
            return `
                <button type="button" class="client-item" role="option" data-roon-zone-id="${escapeHtml(z.id)}">
                    <span class="client-hint-dot ${dot}"></span>
                    <span class="client-item-info">
                        <span class="client-item-name">${escapeHtml(z.name)}</span>
                        <span class="client-item-meta">${meta}</span>
                    </span>
                </button>`;
        }).join('');
    } catch (err) {
        list.innerHTML = '';
        hint.textContent = err.message || 'Kon Roon-status niet ophalen.';
        hint.classList.remove('hidden');
    }
}

async function playSelectedZone(zoneId) {
    if (!_pickerContext) return;
    const ctx = _pickerContext;
    const shuffle = Boolean(document.getElementById('roon-picker-shuffle')?.checked);
    try {
        if (ctx.album || ctx.trackTitle) {
            await apiCall('/api/roon/play-album', {
                method: 'POST',
                body: JSON.stringify({
                    zone_id: zoneId,
                    artist: ctx.artist || '',
                    album: ctx.album || '',
                    title: ctx.trackTitle || '',
                }),
            });
        } else {
            await apiCall('/api/roon/play', {
                method: 'POST',
                body: JSON.stringify({
                    zone_id: zoneId,
                    schedule_id: ctx.schedule_id || null,
                    title: ctx.title || null,
                    shuffle,
                }),
            });
        }
        closeRoonPicker();
        _onToast(`Gestart op Roon: ${ctx.title || ctx.album || ctx.trackTitle}`, 'success');
        setTimeout(refreshRoonBar, 1200);
    } catch (err) {
        _onToast(err.message || 'Afspelen op Roon mislukt', 'error');
    }
}

export async function refreshRoonBar() {
    const bar = document.getElementById('roon-now-bar');
    if (!bar) return;
    try {
        const [st, now] = await Promise.all([apiCall('/api/roon'), apiCall('/api/roon/now')]);
        _roonStatus = st;
        document.dispatchEvent(new CustomEvent('mediasage:roon-status', { detail: st }));
        const zones = now?.zones || [];
        const active = zones[0];
        if (!active || st?.status !== 'connected') {
            bar.classList.add('hidden');
            return;
        }
        const art = active.album_key ? safeArtUrl(`/api/art/${encodeURIComponent(active.album_key)}`) : '';
        const muted = active.volume?.is_muted;
        const playing = active.state === 'playing';
        bar.classList.remove('hidden');
        bar.innerHTML = `
            <div class="roon-now-inner">
                ${art ? `<img src="${escapeHtml(art)}" alt="" width="36" height="36" loading="lazy" decoding="async" class="roon-now-art">` : '<span class="roon-now-art roon-now-art--empty" aria-hidden="true">&#9835;</span>'}
                <div class="roon-now-meta">
                    <span class="roon-now-title">${escapeHtml(active.title)}</span>
                    <span class="roon-now-sub">${escapeHtml(active.artist)} · ${escapeHtml(active.zone)}</span>
                </div>
                <div class="roon-now-controls">
                    <button type="button" class="btn-icon-sm" data-roon-act="previous" data-zone="${escapeHtml(active.zone_id)}" aria-label="Previous track">&#9198;</button>
                    <button type="button" class="btn-icon-sm" data-roon-act="playpause" data-zone="${escapeHtml(active.zone_id)}" aria-label="${playing ? 'Pause' : 'Play'}">${playing ? '&#10074;&#10074;' : '&#9654;'}</button>
                    <button type="button" class="btn-icon-sm" data-roon-act="next" data-zone="${escapeHtml(active.zone_id)}" aria-label="Next track">&#9197;</button>
                    ${active.volume ? `<button type="button" class="btn-icon-sm" data-roon-vol="${muted ? 'unmute' : 'mute'}" data-zone="${escapeHtml(active.zone_id)}" aria-label="${muted ? 'Unmute' : 'Mute'}">${muted ? '&#128263;' : '&#128266;'}</button>` : ''}
                    ${active.rating_key ? `<button type="button" class="btn btn-secondary btn-sm" data-roon-seed="1" data-rk="${escapeHtml(active.rating_key)}" data-title="${escapeHtml(active.title)}" data-artist="${escapeHtml(active.artist)}" data-album="${escapeHtml(active.album)}">Meer zoals dit</button>` : ''}
                </div>
            </div>
        `;
        bar.onclick = async (e) => {
            const act = e.target.closest('[data-roon-act]');
            if (act) {
                try {
                    await apiCall('/api/roon/control', {
                        method: 'POST',
                        body: JSON.stringify({ zone_id: act.dataset.zone, action: act.dataset.roonAct }),
                    });
                    setTimeout(refreshRoonBar, 500);
                } catch (err) {
                    _onToast(err.message, 'error');
                }
                return;
            }
            const vol = e.target.closest('[data-roon-vol]');
            if (vol) {
                try {
                    await apiCall('/api/roon/volume', {
                        method: 'POST',
                        body: JSON.stringify({ zone_id: vol.dataset.zone, how: vol.dataset.roonVol }),
                    });
                    setTimeout(refreshRoonBar, 400);
                } catch (err) {
                    _onToast(err.message, 'error');
                }
                return;
            }
            const seed = e.target.closest('[data-roon-seed]');
            if (seed) {
                _onSeedFromTrack({
                    rating_key: seed.dataset.rk,
                    title: seed.dataset.title,
                    artist: seed.dataset.artist,
                    album: seed.dataset.album,
                });
            }
        };
    } catch {
        bar.classList.add('hidden');
    }
}
