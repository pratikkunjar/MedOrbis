/**
 * MedOrbis Client-Side History Store
 * Single boundary for all per-user session history reads/writes in localStorage.
 * Designed so it can later be replaced by a backend GET /sessions adapter
 * without changing any UI component code.
 */
(function (global) {
    'use strict';

    var KEY_PREFIX = 'medorbis.history.v1.';
    var MAX_SESSIONS_PER_USER = 40;

    function getStorage() {
        try {
            if (typeof global !== 'undefined' && global.localStorage) {
                var probe = '__medorbis_probe__';
                global.localStorage.setItem(probe, '1');
                global.localStorage.removeItem(probe);
                return global.localStorage;
            }
        } catch (_) {
            return null;
        }
        return null;
    }

    function storageKey(userId) {
        var safeId = String(userId || 'anonymous').replace(/[^a-zA-Z0-9._-]/g, '_');
        return KEY_PREFIX + safeId;
    }

    function readRaw(userId) {
        var store = getStorage();
        if (!store) return [];
        try {
            var raw = store.getItem(storageKey(userId));
            if (!raw) return [];
            var parsed = JSON.parse(raw);
            return Array.isArray(parsed) ? parsed : [];
        } catch (_) {
            return [];
        }
    }

    function writeRaw(userId, items) {
        var store = getStorage();
        if (!store) return false;
        try {
            var trimmed = Array.isArray(items) ? items.slice(0, MAX_SESSIONS_PER_USER) : [];
            store.setItem(storageKey(userId), JSON.stringify(trimmed));
            return true;
        } catch (_) {
            return false;
        }
    }

    function listSessions(userId) {
        var items = readRaw(userId);
        return items.slice().sort(function (a, b) {
            var ta = Date.parse((a && (a.updated_at || a.created_at)) || '') || 0;
            var tb = Date.parse((b && (b.updated_at || b.created_at)) || '') || 0;
            return tb - ta;
        });
    }

    function getSession(userId, sessionId) {
        if (!sessionId) return null;
        var items = readRaw(userId);
        for (var i = 0; i < items.length; i++) {
            if (items[i] && items[i].session_id === sessionId) {
                return items[i];
            }
        }
        return null;
    }

    function saveSession(userId, record) {
        if (!record || !record.session_id) return null;
        var items = readRaw(userId);
        var now = new Date().toISOString();
        var existingIdx = -1;
        for (var i = 0; i < items.length; i++) {
            if (items[i] && items[i].session_id === record.session_id) {
                existingIdx = i;
                break;
            }
        }
        var existing = existingIdx >= 0 ? items[existingIdx] : {};
        var merged = {
            session_id: String(record.session_id),
            file_name: record.file_name || existing.file_name || 'medical-report.txt',
            report_excerpt: record.report_excerpt !== undefined ? record.report_excerpt : (existing.report_excerpt || ''),
            consensus: record.consensus !== undefined ? record.consensus : (existing.consensus || ''),
            agents: record.agents || existing.agents || {},
            failed_agents: record.failed_agents || existing.failed_agents || {},
            messages: Array.isArray(record.messages) ? record.messages : (Array.isArray(existing.messages) ? existing.messages : []),
            status: record.status || existing.status || 'completed',
            created_at: existing.created_at || record.created_at || now,
            updated_at: now
        };
        if (existingIdx >= 0) {
            items.splice(existingIdx, 1);
        }
        items.unshift(merged);
        writeRaw(userId, items);
        return merged;
    }

    function appendMessages(userId, sessionId, newMessages) {
        if (!sessionId || !Array.isArray(newMessages) || !newMessages.length) return null;
        var existing = getSession(userId, sessionId);
        if (!existing) return null;
        var nextMessages = (existing.messages || []).concat(newMessages);
        return saveSession(userId, {
            session_id: sessionId,
            messages: nextMessages
        });
    }

    function deleteSession(userId, sessionId) {
        if (!sessionId) return false;
        var items = readRaw(userId);
        var next = items.filter(function (item) {
            return item && item.session_id !== sessionId;
        });
        return writeRaw(userId, next);
    }

    function clearUserHistory(userId) {
        var store = getStorage();
        if (!store) return false;
        try {
            store.removeItem(storageKey(userId));
            return true;
        } catch (_) {
            return false;
        }
    }

    if (typeof global !== 'undefined') {
        global.MedOrbisHistory = {
            isStorageAvailable: function () { return !!getStorage(); },
            listSessions: listSessions,
            getSession: getSession,
            saveSession: saveSession,
            appendMessages: appendMessages,
            deleteSession: deleteSession,
            clearUserHistory: clearUserHistory
        };
    }
})(typeof window !== 'undefined' ? window : globalThis);
