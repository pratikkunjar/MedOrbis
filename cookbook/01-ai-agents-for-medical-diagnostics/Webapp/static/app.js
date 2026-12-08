/**
 * MedOrbis — Clinical Decision Support Frontend Application
 * Preserves existing /analyze NDJSON stream, /chat, /download_log/{session_id},
 * /auth/* contracts and Node VM test compatibility.
 */

const dropzone = document.getElementById('dropzone');
const fileInput = document.getElementById('file-input');
const chatContainer = document.getElementById('chat-container');
const chatInput = document.getElementById('chat-input');
const chatBtn = document.getElementById('chat-btn');
const chatUi = document.getElementById('chat-ui');
const logCont = document.getElementById('log-container');

let session = "";

// ============================================================================
// Safe Storage & Auth State Helpers (guarded for Node VM compatibility)
// ============================================================================
const AUTH_TOKEN_KEY = 'medorbis.auth.token';
const AUTH_USER_KEY = 'medorbis.auth.user';
const THEME_KEY = 'medorbis.theme';

const appState = {
    currentView: 'landing',
    authMode: 'login',
    token: '',
    user: null,
    activeAnalysis: null,
    chatMessages: [],
    currentFileName: '',
    currentReportText: '',
    analysisStartedAt: 0,
    elapsedTimer: null
};

function safeStorageGet(key) {
    try {
        if (typeof localStorage !== 'undefined' && localStorage) {
            return localStorage.getItem(key);
        }
    } catch (_) {
        return null;
    }
    return null;
}

function safeStorageSet(key, value) {
    try {
        if (typeof localStorage !== 'undefined' && localStorage) {
            localStorage.setItem(key, value);
            return true;
        }
    } catch (_) {
        return false;
    }
    return false;
}

function safeStorageRemove(key) {
    try {
        if (typeof localStorage !== 'undefined' && localStorage) {
            localStorage.removeItem(key);
            return true;
        }
    } catch (_) {
        return false;
    }
    return false;
}

function loadSavedAuth() {
    const token = safeStorageGet(AUTH_TOKEN_KEY) || '';
    let user = null;
    try {
        const rawUser = safeStorageGet(AUTH_USER_KEY);
        if (rawUser) user = JSON.parse(rawUser);
    } catch (_) {
        user = null;
    }
    appState.token = token;
    appState.user = user && user.id ? user : null;
}

function saveAuthSession(token, user) {
    appState.token = token || '';
    appState.user = user || null;
    if (appState.token && appState.user) {
        safeStorageSet(AUTH_TOKEN_KEY, appState.token);
        safeStorageSet(AUTH_USER_KEY, JSON.stringify(appState.user));
    } else {
        safeStorageRemove(AUTH_TOKEN_KEY);
        safeStorageRemove(AUTH_USER_KEY);
    }
    updateAuthUI();
}

function getAuthHeaders() {
    if (!appState.token) {
        loadSavedAuth();
    }
    if (appState.token) {
        return { Authorization: `Bearer ${appState.token}` };
    }
    return {};
}

function currentUserId() {
    return (appState.user && appState.user.id) ? String(appState.user.id) : 'guest';
}

// ============================================================================
// Global ESC Reset & Zoom Controls
// ============================================================================
if (typeof window !== 'undefined' && typeof window.addEventListener === 'function') {
    window.addEventListener('keydown', e => {
        if (e.key === 'Escape' && appState.currentView === 'analysis') {
            resetToUploadView();
        }
    });
}

const zoomInBtn = document.getElementById('zoom-in');
const zoomOutBtn = document.getElementById('zoom-out');
const canvasEl = document.querySelector('.canvas');
const downloadLogBtn = document.getElementById('download-log-btn');

function getCanvasScale() {
    if (!canvasEl || typeof window === 'undefined' || !window.getComputedStyle) return 1;
    const transform = window.getComputedStyle(canvasEl).getPropertyValue('transform');
    if (transform && transform !== 'none') {
        const matrix = transform.match(/^matrix\((.+)\)$/);
        if (matrix) return parseFloat(matrix[1].split(', ')[0]);
    }
    return 1;
}

let currentScale = getCanvasScale();

if (zoomInBtn && canvasEl) {
    zoomInBtn.addEventListener('click', () => {
        currentScale = Math.min(1.6, +(currentScale + 0.1).toFixed(2));
        canvasEl.style.transform = `scale(${currentScale})`;
    });
}

if (zoomOutBtn && canvasEl) {
    zoomOutBtn.addEventListener('click', () => {
        currentScale = Math.max(0.55, +(currentScale - 0.1).toFixed(2));
        canvasEl.style.transform = `scale(${currentScale})`;
    });
}

// ============================================================================
// Formatting & Bubble Helpers
// ============================================================================
function formatRichText(text) {
    const escaped = String(text === undefined || text === null ? '' : text)
        .replace(/&/g, '&amp;')
        .replace(/</g, '&lt;')
        .replace(/>/g, '&gt;');
    return escaped
        .replace(/\*\*(.*?)\*\*/g, '<b>$1</b>')
        .replace(/\*(.*?)\*/g, '<i>$1</i>')
        .replace(/\n/g, '<br>');
}

function addBubble(text, type = "system") {
    if (!chatContainer) return;
    const b = document.createElement('div');
    b.className = `bubble ${type}`;
    b.innerHTML = formatRichText(text);
    chatContainer.appendChild(b);
    chatContainer.scrollTop = chatContainer.scrollHeight;
}

// ============================================================================
// Authenticated Trace Log Download (Blob)
// ============================================================================
async function downloadComplianceTrace(targetSessionId) {
    const sid = targetSessionId || session;
    if (!sid) return;
    try {
        const fetchOpts = {};
        const headers = getAuthHeaders();
        if (Object.keys(headers).length > 0) {
            fetchOpts.headers = headers;
        }
        const res = await fetch(`/download_log/${encodeURIComponent(sid)}`, fetchOpts);
        if (!res.ok) {
            let msg = `Download failed (${res.status}).`;
            try {
                const errJson = await res.json();
                if (errJson && errJson.error) msg = errJson.error;
            } catch (_) {
                // Ignore JSON parse error
            }
            if (res.status === 401) {
                msg = 'Sign in required to download this compliance trace.';
            }
            addBubble(msg, 'system');
            return;
        }
        const blob = await res.blob();
        if (typeof URL !== 'undefined' && typeof URL.createObjectURL === 'function' && typeof document.body !== 'undefined') {
            const url = URL.createObjectURL(blob);
            const a = document.createElement('a');
            a.href = url;
            a.download = `medorbis_trace_${sid}.txt`;
            document.body.appendChild(a);
            a.click();
            a.remove();
            setTimeout(() => URL.revokeObjectURL(url), 1000);
        }
    } catch (err) {
        addBubble('Could not download compliance trace log. Please try again.', 'system');
    }
}

if (downloadLogBtn) {
    downloadLogBtn.addEventListener('click', () => {
        downloadComplianceTrace(session);
    });
}

// ============================================================================
// Pipeline Node & Progress State Helpers
// ============================================================================
function setProcessing(selector, isActive) {
    const elements = document.querySelectorAll(selector);
    elements.forEach(el => {
        isActive ? el.classList.add('processing') : el.classList.remove('processing');
    });
}

function getAgentNodeId(role) {
    const normalized = String(role || "").toLowerCase();
    if (normalized.includes("cardio")) return "n-cardio";
    if (normalized.includes("psych")) return "n-psych";
    if (normalized.includes("pulmo")) return "n-pulmo";
    if (normalized.includes("neuro")) return "n-neuro";
    return "";
}

function setChatEnabled(enabled) {
    if (chatInput) chatInput.disabled = !enabled;
    if (chatBtn) chatBtn.disabled = !enabled;
    if (chatUi) {
        chatUi.style.display = enabled ? 'flex' : 'none';
    }
    const viewInput = document.getElementById('chat-view-input');
    const viewBtn = document.getElementById('chat-view-send-btn');
    if (viewInput) viewInput.disabled = !enabled;
    if (viewBtn) viewBtn.disabled = !enabled;
}

function updateRailProgress(stage) {
    const steps = {
        upload: document.getElementById('rail-step-upload'),
        specialists: document.getElementById('rail-step-specialists'),
        synthesis: document.getElementById('rail-step-synthesis'),
        ready: document.getElementById('rail-step-ready')
    };
    const labelEl = document.getElementById('analysis-status-label');
    const order = ['upload', 'specialists', 'synthesis', 'ready'];
    const idx = order.indexOf(stage);

    order.forEach((key, i) => {
        const el = steps[key];
        if (!el) return;
        el.classList.remove('is-active', 'is-done');
        if (idx > i || (stage === 'ready' && key === 'ready')) {
            el.classList.add('is-done');
        } else if (idx === i) {
            el.classList.add('is-active');
        }
    });

    if (labelEl) {
        const labels = {
            upload: 'Report queued',
            specialists: 'Specialists reading in parallel',
            synthesis: 'Multidisciplinary synthesis active',
            ready: 'Synthesis complete'
        };
        labelEl.textContent = labels[stage] || 'Awaiting report';
    }
}

function setStreamCaption(text) {
    const caption = document.getElementById('stream-live-caption');
    if (caption) {
        caption.textContent = text;
    }
}

function stopElapsedTimer() {
    if (appState.elapsedTimer) {
        clearInterval(appState.elapsedTimer);
        appState.elapsedTimer = null;
    }
}

function startElapsedTimer() {
    stopElapsedTimer();
    appState.analysisStartedAt = Date.now();
    const el = document.getElementById('stream-elapsed');
    if (el) el.textContent = '0s';
    if (typeof setInterval === 'function') {
        appState.elapsedTimer = setInterval(() => {
            const target = document.getElementById('stream-elapsed');
            if (target) {
                const secs = Math.floor((Date.now() - appState.analysisStartedAt) / 1000);
                target.textContent = `${secs}s`;
            }
        }, 1000);
    }
}

function resetWorkflowUI() {
    session = "";
    stopElapsedTimer();
    setChatEnabled(false);
    if (downloadLogBtn) downloadLogBtn.classList.add('hidden');
    if (chatContainer) chatContainer.innerHTML = "";
    const postActions = document.getElementById('analysis-post-actions');
    if (postActions) postActions.classList.add('hidden');

    document.querySelectorAll('.agent').forEach(el => {
        el.classList.remove('processing', 'done', 'failed');
        delete el.dataset.result;
        delete el.dataset.error;
    });
    const llmNode = document.getElementById('n-llm');
    if (llmNode) llmNode.classList.remove('processing', 'done', 'failed');
    const finalNode = document.getElementById('n-final');
    if (finalNode) {
        finalNode.classList.remove('done', 'failed');
        finalNode.style.opacity = '0.5';
    }
    const workingText = document.getElementById('working-text');
    if (workingText) workingText.classList.remove('active');
    document.querySelectorAll('.phase1, .phase2').forEach(el => el.classList.remove('active'));
    updateRailProgress('upload');
    setStreamCaption('Ready for stream events', false);
}

function resetToUploadView() {
    resetWorkflowUI();
    if (fileInput) fileInput.value = "";
    if (logCont) {
        logCont.classList.remove('active');
    }
    if (dropzone) dropzone.style.display = 'flex';
    const docNode = document.getElementById('n-doc');
    if (docNode) docNode.classList.add('pulse');
    navigateTo('upload');
}

function showUploadAnotherReportButton() {
    if (document.getElementById('retry-upload-btn')) {
        return;
    }
    if (!chatContainer) return;
    const retryBtn = document.createElement('button');
    retryBtn.id = 'retry-upload-btn';
    retryBtn.type = 'button';
    retryBtn.className = 'download-btn';
    retryBtn.textContent = 'Upload Another Report';
    retryBtn.addEventListener('click', () => {
        resetWorkflowUI();
        if (fileInput) fileInput.value = "";
        if (logCont) {
            logCont.classList.remove('active');
            logCont.style.display = 'none';
        }
        if (dropzone) dropzone.style.display = 'flex';
        const docNode = document.getElementById('n-doc');
        if (docNode) docNode.classList.add('pulse');
        if (typeof window !== 'undefined' && window.location && 'hash' in window.location) {
            navigateTo('upload');
        }
    });
    chatContainer.appendChild(retryBtn);
    chatContainer.scrollTop = chatContainer.scrollHeight;
}

function handleAnalysisFailure(errorMessage) {
    session = "";
    stopElapsedTimer();
    setChatEnabled(false);
    if (downloadLogBtn) downloadLogBtn.classList.add('hidden');
    if (fileInput) fileInput.value = "";
    setProcessing('.agent', false);
    setProcessing('#n-llm', false);
    const workingText = document.getElementById('working-text');
    if (workingText) workingText.classList.remove('active');
    document.querySelectorAll('.phase1, .phase2').forEach(el => el.classList.remove('active'));
    if (logCont) logCont.classList.add('active');
    setStreamCaption('Analysis halted', false);
    addBubble(errorMessage, "system");
    showUploadAnotherReportButton();
}

// ============================================================================
// Upload & Client-side .txt Validation
// ============================================================================
function showUploadError(msg) {
    const banner = document.getElementById('upload-error-banner');
    const text = document.getElementById('upload-error-text');
    if (banner && text) {
        text.textContent = msg;
        banner.classList.remove('hidden');
    }
}

function clearUploadError() {
    const banner = document.getElementById('upload-error-banner');
    if (banner) banner.classList.add('hidden');
}

function isSupportedTextFile(file) {
    if (!file || !file.name) return true; // Allows minimal mock objects if unnamed
    return /\.txt$/i.test(String(file.name).trim());
}

function renderReportSnippet(text, fileName) {
    const pill = document.getElementById('analysis-file-pill');
    if (pill) pill.textContent = fileName || 'report.txt';

    const snippetEl = document.getElementById('analysis-report-snippet');
    if (!snippetEl) return;
    const lines = String(text || '').split(/\r?\n/).filter(l => l.trim().length > 0).slice(0, 12);
    if (!lines.length) {
        snippetEl.textContent = 'Streaming uploaded clinical report...';
        return;
    }
    snippetEl.innerHTML = lines.map((line, i) => {
        const safe = formatRichText(line);
        return i < 3 ? `<span class="hl-line">${safe}</span>` : `<div>${safe}</div>`;
    }).join('');
}

if (dropzone && fileInput) {
    dropzone.addEventListener('click', () => fileInput.click());
    dropzone.addEventListener('keydown', e => {
        if (e.key === 'Enter' || e.key === ' ') {
            e.preventDefault();
            fileInput.click();
        }
    });
    dropzone.addEventListener('dragover', e => {
        e.preventDefault();
        dropzone.classList.add('dragover');
    });
    dropzone.addEventListener('dragleave', () => dropzone.classList.remove('dragover'));
    dropzone.addEventListener('drop', e => {
        e.preventDefault();
        dropzone.classList.remove('dragover');
        if (e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files.length) {
            handleSelectedFile(e.dataTransfer.files[0]);
        }
    });
    fileInput.addEventListener('change', e => {
        if (e.target && e.target.files && e.target.files.length) {
            handleSelectedFile(e.target.files[0]);
        }
    });
}

function handleSelectedFile(file) {
    clearUploadError();
    if (!isSupportedTextFile(file)) {
        showUploadError(`"${file.name}" is not supported yet. Please upload a plain-text (.txt) medical report.`);
        if (fileInput) fileInput.value = '';
        return;
    }
    if (!appState.token) {
        showUploadError('Please sign in or create an account before analyzing a medical report.');
        const warn = document.getElementById('upload-auth-warning');
        if (warn) warn.classList.remove('hidden');
        return;
    }
    if (file && typeof file.text === 'function') {
        file.text().then(content => {
            appState.currentReportText = content;
            const previewBox = document.getElementById('upload-preview-box');
            const previewName = document.getElementById('upload-preview-filename');
            const previewSize = document.getElementById('upload-preview-size');
            const previewPre = document.getElementById('upload-preview-pre');
            if (previewBox && previewName && previewSize && previewPre) {
                previewName.textContent = file.name;
                previewSize.textContent = `${Math.max(1, Math.round((file.size || content.length) / 1024))} KB`;
                previewPre.textContent = content.slice(0, 1400);
                previewBox.classList.remove('hidden');
            }
            renderReportSnippet(content, file.name);
        }).catch(() => {});
    }
    handleFile(file);
}

// ============================================================================
// Core Streaming Analysis Handler (Node-harness compatible)
// ============================================================================
async function handleFile(file) {
    if (!isSupportedTextFile(file)) {
        showUploadError(`"${file.name}" is not supported yet. Please upload a plain-text (.txt) report.`);
        return;
    }

    appState.currentFileName = (file && file.name) ? file.name : 'medical-report.txt';
    if (typeof window !== 'undefined' && window.location && 'hash' in window.location) {
        navigateTo('analysis');
    }

    const docNode = document.getElementById('n-doc');
    if (docNode) docNode.classList.remove('pulse');
    if (dropzone) dropzone.style.display = 'none';
    if (logCont) logCont.style.display = 'flex';
    resetWorkflowUI();
    startElapsedTimer();
    updateRailProgress('specialists');
    setStreamCaption('Dispatching report to four parallel specialists', true);

    if (file && typeof file.text === 'function' && !appState.currentReportText) {
        try {
            appState.currentReportText = await file.text();
            renderReportSnippet(appState.currentReportText, appState.currentFileName);
        } catch (_) {}
    } else if (appState.currentReportText) {
        renderReportSnippet(appState.currentReportText, appState.currentFileName);
    }

    document.querySelectorAll('.phase1').forEach(el => el.classList.add('active'));
    document.querySelectorAll('.phase1 animateMotion').forEach(anim => anim.beginElement());

    const fd = new FormData();
    fd.append("file", file);

    let consensusData = null;
    let streamError = null;
    const specialistResults = {};
    const specialistFailures = {};

    function handleStreamEvent(data) {
        if (data.type === "session_started") {
            session = data.session_id || "";
        } else if (data.type === "agent_started" || data.type === "agent_processing") {
            const nodeId = getAgentNodeId(data.role);
            if (nodeId) {
                const el = document.getElementById(nodeId);
                if (el) {
                    el.classList.remove('done', 'failed');
                    el.classList.add('processing');
                }
            }
            const wt = document.getElementById('working-text');
            if (wt) wt.classList.add('active');
        } else if (data.type === "agent_done") {
            const nodeId = getAgentNodeId(data.role);
            if (nodeId) {
                const el = document.getElementById(nodeId);
                if (el) {
                    el.classList.remove('processing', 'failed');
                    el.classList.add('done');
                    el.dataset.result = data.result;
                }
            }
            if (data.role) {
                specialistResults[data.role] = data.result || "";
            }
        } else if (data.type === "agent_failed") {
            const nodeId = getAgentNodeId(data.role);
            if (nodeId) {
                const el = document.getElementById(nodeId);
                if (el) {
                    el.classList.remove('processing', 'done');
                    el.classList.add('failed');
                    el.dataset.error = data.error || "Specialist execution failed.";
                }
            }
            if (data.role) {
                specialistFailures[data.role] = data.error || "Specialist unavailable.";
            }
        } else if (data.type === "aggregator_started") {
            document.querySelectorAll('.phase1').forEach(el => el.classList.remove('active'));
            const wt = document.getElementById('working-text');
            if (wt) wt.classList.remove('active');
            document.querySelectorAll('.phase2').forEach(el => el.classList.add('active'));
            document.querySelectorAll('.phase2 animateMotion').forEach(anim => anim.beginElement());
            setProcessing('#n-llm', true);
            updateRailProgress('synthesis');
            setStreamCaption('Multidisciplinary team synthesizing specialist notes', true);
        } else if (data.type === "consensus") {
            consensusData = data;
            session = data.session_id || "";
        } else if (data.type === "error") {
            session = "";
            streamError = data;
        }
    }

    try {
        const fetchOpts = { method: 'POST', body: fd };
        const headers = getAuthHeaders();
        if (Object.keys(headers).length > 0) {
            fetchOpts.headers = headers;
        }
        const res = await fetch('/analyze', fetchOpts);
        if (!res.ok) {
            let errMsg = `Request failed with status ${res.status}.`;
            try {
                const errBody = await res.json();
                if (errBody && errBody.error) errMsg = errBody.error;
            } catch (_) {
                // Ignore JSON parse fallback
            }
            if (res.status === 401) {
                errMsg = 'Authentication required. Please sign in to analyze reports.';
            }
            throw new Error(errMsg);
        }

        const reader = res.body.getReader();
        const decoder = new TextDecoder();
        let buffer = "";

        while (true) {
            const { value, done } = await reader.read();
            if (done) break;

            buffer += decoder.decode(value, { stream: true });
            let boundary = buffer.indexOf('\n');

            while (boundary !== -1) {
                const chunk = buffer.slice(0, boundary).trim();
                buffer = buffer.slice(boundary + 1);
                boundary = buffer.indexOf('\n');

                if (chunk) {
                    handleStreamEvent(JSON.parse(chunk));
                }
            }
        }

        const trailing = buffer.trim();
        if (trailing) {
            handleStreamEvent(JSON.parse(trailing));
        }

        if (streamError) {
            const llmNode = document.getElementById('n-llm');
            if (llmNode) llmNode.classList.add('failed');
            handleAnalysisFailure(`Analysis stopped: ${streamError.error}`);
            return;
        }

        if (!consensusData || !consensusData.consensus || !session) {
            handleAnalysisFailure("Analysis ended without a consensus report. Please check backend logs.");
            return;
        }

        stopElapsedTimer();
        setProcessing('.agent', false);
        setProcessing('#n-llm', false);
        const wt = document.getElementById('working-text');
        if (wt) wt.classList.remove('active');
        document.querySelectorAll('.phase1, .phase2').forEach(el => el.classList.remove('active'));
        if (logCont) logCont.classList.add('active');

        const llmNode = document.getElementById('n-llm');
        if (llmNode) llmNode.classList.add('done');
        const finalNode = document.getElementById('n-final');
        if (finalNode) {
            finalNode.style.opacity = '1';
            finalNode.classList.add('done');
        }

        updateRailProgress('ready');
        setStreamCaption('Synthesis complete · Report ready', false);

        const failedMap = consensusData.failed_agents || specialistFailures || {};
        const failedNames = Object.keys(failedMap);
        if (failedNames.length > 0) {
            addBubble(
                `Partial specialist failure (${failedNames.join(', ')} unavailable). Consensus was generated from completed specialists.`,
                "system"
            );
        }

        addBubble(consensusData.consensus, "team");
        setChatEnabled(true);
        if (downloadLogBtn) downloadLogBtn.classList.remove('hidden');
        const postActions = document.getElementById('analysis-post-actions');
        if (postActions) postActions.classList.remove('hidden');
        if (chatContainer) chatContainer.scrollTop = 0;

        // Persist in client-side per-user browser history and hydrate Report & Chat views
        const record = {
            session_id: session,
            file_name: appState.currentFileName,
            report_excerpt: (appState.currentReportText || '').slice(0, 320),
            consensus: consensusData.consensus,
            agents: specialistResults,
            failed_agents: failedMap,
            messages: [{ role: 'assistant', content: consensusData.consensus, timestamp: new Date().toISOString() }],
            status: failedNames.length ? 'partial' : 'completed'
        };
        if (typeof window !== 'undefined' && window.MedOrbisHistory) {
            const saved = window.MedOrbisHistory.saveSession(currentUserId(), record);
            setActiveAnalysis(saved || record);
        } else {
            setActiveAnalysis(record);
        }
        renderDashboardAndHistory();

    } catch (e) {
        handleAnalysisFailure(e && e.message ? e.message : "Connection error. Please try again.");
        console.error(e);
    }
}

// ============================================================================
// Specialist Node Inspection Tooltip
// ============================================================================
const tooltip = document.getElementById('tooltip');
let tooltipTimeout;

document.querySelectorAll('.agent').forEach(node => {
    node.addEventListener('mouseenter', () => {
        if (!tooltip) return;
        clearTimeout(tooltipTimeout);

        const isDone = node.classList.contains('done') && node.dataset.result;
        const isFailed = node.classList.contains('failed') && node.dataset.error;

        if (isDone || isFailed) {
            const title = (node.innerText || node.id || 'Specialist').trim().split('\n')[0];
            const heading = isDone ? `${title} Notes:` : `${title} Error:`;
            const bodyText = isDone ? node.dataset.result : node.dataset.error;

            tooltip.innerHTML = `<div class="tooltip-title">${formatRichText(heading)}</div><div class="tooltip-content">${formatRichText(bodyText)}</div>`;
            tooltip.classList.add('visible');

            const rect = node.getBoundingClientRect();
            const tooltipHeight = tooltip.offsetHeight || 200;
            const windowHeight = window.innerHeight || 900;

            let topPosition = rect.top;
            if (topPosition + tooltipHeight > windowHeight - 20) {
                topPosition = windowHeight - tooltipHeight - 20;
            }
            if (topPosition < 20) {
                topPosition = 20;
            }

            let leftPosition = rect.right + 20;
            const tipWidth = tooltip.offsetWidth || 340;
            if (leftPosition + tipWidth > (window.innerWidth || 1200) - 20) {
                leftPosition = rect.left - tipWidth - 20;
                if (leftPosition < 10) {
                    leftPosition = Math.max(10, ((window.innerWidth || 1200) / 2) - (tipWidth / 2));
                    topPosition = rect.bottom + 15;
                }
            }

            tooltip.style.left = leftPosition + 'px';
            tooltip.style.top = topPosition + 'px';
        }
    });

    node.addEventListener('mouseleave', () => {
        if (!tooltip) return;
        tooltipTimeout = setTimeout(() => {
            tooltip.classList.remove('visible');
        }, 250);
    });

    node.addEventListener('wheel', (e) => {
        if (tooltip && tooltip.classList.contains('visible')) {
            const content = tooltip.querySelector('.tooltip-content');
            if (content) {
                content.scrollTop += e.deltaY;
                e.preventDefault();
            }
        }
    }, { passive: false });
});

if (tooltip) {
    tooltip.addEventListener('mouseenter', () => {
        clearTimeout(tooltipTimeout);
    });

    tooltip.addEventListener('mouseleave', () => {
        tooltipTimeout = setTimeout(() => {
            tooltip.classList.remove('visible');
        }, 250);
    });
}

// ============================================================================
// Follow-up Chat (Shared between #analysis quick console & #chat view)
// ============================================================================
async function sendChatText(rawMessage) {
    const msg = String(rawMessage || '').trim();
    if (!msg) return;
    if (!session || (chatInput && chatInput.disabled)) {
        addBubble("Please upload and analyze a medical report first.", "system");
        return;
    }

    addBubble(msg, "user");
    appendChatViewMessage({ role: 'user', content: msg });

    const thinkingId = Date.now();
    addBubble("Team is reviewing...", `system thinking-${thinkingId}`);
    setChatViewThinking(true);

    try {
        const fetchOpts = {
            method: 'POST',
            body: new URLSearchParams({ session_id: session, message: msg })
        };
        const headers = getAuthHeaders();
        if (Object.keys(headers).length > 0) {
            fetchOpts.headers = headers;
        }
        const res = await fetch('/chat', fetchOpts);
        const data = await res.json();

        const thinkingEl = document.querySelector(`.thinking-${thinkingId}`);
        if (thinkingEl) thinkingEl.remove();
        setChatViewThinking(false);

        if (!res.ok || data.error) {
            const errTxt = res.status === 401
                ? 'Please sign in to send follow-up questions.'
                : (data.error || "The team is currently unavailable.");
            addBubble(errTxt, "system");
            appendChatViewMessage({ role: 'system', content: errTxt });
            return;
        }

        addBubble(data.reply, "team");
        appendChatViewMessage({ role: 'assistant', content: data.reply });

        if (typeof window !== 'undefined' && window.MedOrbisHistory) {
            const updated = window.MedOrbisHistory.appendMessages(currentUserId(), session, [
                { role: 'user', content: msg, timestamp: new Date().toISOString() },
                { role: 'assistant', content: data.reply, timestamp: new Date().toISOString() }
            ]);
            if (updated) appState.activeAnalysis = updated;
        }
    } catch (e) {
        const thinkingEl = document.querySelector(`.thinking-${thinkingId}`);
        if (thinkingEl) thinkingEl.remove();
        setChatViewThinking(false);
        addBubble("The team is currently unavailable.", "system");
        appendChatViewMessage({ role: 'system', content: "The team is currently unavailable." });
    }
}

async function sendMessage() {
    if (!chatInput) return;
    const msg = chatInput.value.trim();
    if (!msg) {
        return;
    }
    if (!session || chatInput.disabled) {
        addBubble("Please upload and analyze a medical report first.", "system");
        return;
    }
    chatInput.value = "";
    await sendChatText(msg);
}

if (chatBtn) chatBtn.addEventListener('click', sendMessage);
if (chatInput) {
    chatInput.addEventListener('keypress', e => {
        if (e.key === 'Enter') sendMessage();
    });
}

// ============================================================================
// Report & Chat View Hydration
// ============================================================================
function extractConsensusSections(consensusText) {
    const raw = String(consensusText || '').trim();
    const lines = raw.split(/\r?\n/);
    const agreements = [];
    const disagreements = [];
    let mode = '';

    for (const line of lines) {
        const clean = line.trim();
        if (!clean) continue;
        const lower = clean.toLowerCase();
        if (/^#{1,4}\s*/.test(clean) || /^\*\*.*\*\*$/.test(clean) || clean.endsWith(':')) {
            if (lower.includes('agree') || lower.includes('consensus') || lower.includes('shared')) {
                mode = 'agree';
                continue;
            }
            if (lower.includes('disagree') || lower.includes('conflict') || lower.includes('uncertain') || lower.includes('limitation') || lower.includes('gap') || lower.includes('question')) {
                mode = 'disagree';
                continue;
            }
            if (lower.includes('recommend') || lower.includes('summary') || lower.includes('plan')) {
                mode = '';
                continue;
            }
        }
        if (/^[-*•\d.]+\s+/.test(clean)) {
            const bullet = clean.replace(/^[-*•\d.]+\s+/, '').trim();
            if (mode === 'agree') agreements.push(bullet);
            else if (mode === 'disagree') disagreements.push(bullet);
        }
    }

    return {
        agreements: agreements.slice(0, 6),
        disagreements: disagreements.slice(0, 6)
    };
}

function getSpecialistAccentClass(role) {
    const r = String(role || '').toLowerCase();
    if (r.includes('cardio')) return 'spec-dot--cardio';
    if (r.includes('psych')) return 'spec-dot--psych';
    if (r.includes('pulmo')) return 'spec-dot--pulmo';
    return 'spec-dot--neuro';
}

function setActiveAnalysis(record) {
    appState.activeAnalysis = record || null;
    if (record && record.session_id) {
        session = record.session_id;
        appState.chatMessages = Array.isArray(record.messages) ? record.messages.slice() : [];
        setChatEnabled(true);
    } else {
        appState.chatMessages = [];
    }
    renderReportView();
    renderChatView();
}

function stripHeadingWrappers(line) {
    return line
        .replace(/^#{1,6}\s*/, '')
        .replace(/^\*{1,2}(.*)\*{1,2}$/, '$1')
        .trim();
}

function formatFinalSummaryHtml(text) {
    const raw = String(text === undefined || text === null ? '' : text).trim();
    if (!raw) return '';

    const lines = raw.split(/\r?\n/);
    const out = [];
    let inSection = false;
    let inConcern = false;
    let inList = false;

    const closeList = () => {
        if (inList) {
            out.push('</ul>');
            inList = false;
        }
    };
    const closeConcern = () => {
        closeList();
        if (inConcern) {
            out.push('</div>');
            inConcern = false;
        }
    };
    const closeSection = () => {
        closeConcern();
        if (inSection) {
            out.push('</section>');
            inSection = false;
        }
    };

    const sectionHeadingRe = /^(?:#{1,6}\s*)?(?:\*{1,2})?([1-5])\.\s+(.+?)(?:\*{1,2})?$/;
    const concernHeadingRe = /^(?:[-*•]\s+)?(?:#{1,6}\s*)?(?:\*{1,2})?(Concern\s+[1-4]\b[\s:\-\u2013\u2014]*.*?)(?:\*{1,2})?$/i;

    for (const rawLine of lines) {
        const trimmed = rawLine.trim();
        if (!trimmed) {
            closeList();
            continue;
        }

        const secMatch = trimmed.match(sectionHeadingRe);
        if (secMatch && !/^concern\s+[1-4]/i.test(secMatch[2])) {
            closeSection();
            const headingText = stripHeadingWrappers(trimmed);
            out.push('<section class="fs-section">');
            out.push(`<h3 class="fs-section-heading">${formatRichText(headingText)}</h3>`);
            inSection = true;
            continue;
        }

        const concernMatch = trimmed.match(concernHeadingRe);
        if (concernMatch) {
            closeConcern();
            const cleanConcern = stripHeadingWrappers(concernMatch[1]);
            out.push('<div class="fs-concern-card">');
            out.push(`<h4 class="fs-concern-heading">${formatRichText(cleanConcern)}</h4>`);
            inConcern = true;
            continue;
        }

        if (/^[-*•]\s+/.test(trimmed)) {
            if (!inList) {
                out.push('<ul class="fs-list">');
                inList = true;
            }
            const itemText = trimmed.replace(/^[-*•]\s+/, '');
            const labelMatch = itemText.match(/^(?:\*{1,2})?([^:*\n]{2,65}?)(?:\*{1,2})?:\s+(.+)$/);
            if (labelMatch) {
                out.push(
                    `<li><strong class="fs-sublabel">${formatRichText(labelMatch[1])}:</strong> ${formatRichText(labelMatch[2])}</li>`
                );
            } else {
                out.push(`<li>${formatRichText(itemText)}</li>`);
            }
            continue;
        }

        closeList();

        if (/^#{1,6}\s+/.test(trimmed) || (/^\*\*[^*]+\*\*:?$/.test(trimmed) && trimmed.length <= 90)) {
            out.push(`<h5 class="fs-subheading">${formatRichText(stripHeadingWrappers(trimmed))}</h5>`);
            continue;
        }

        const inlineLabelMatch = trimmed.match(/^(?:\*{1,2})?([A-Z][^:\n]{2,55})(?:\*{1,2})?:\s+(.+)$/);
        if (inlineLabelMatch) {
            out.push(
                `<p class="fs-paragraph"><strong class="fs-sublabel">${formatRichText(inlineLabelMatch[1])}:</strong> ${formatRichText(inlineLabelMatch[2])}</p>`
            );
            continue;
        }

        out.push(`<p class="fs-paragraph">${formatRichText(trimmed)}</p>`);
    }

    closeSection();
    return out.join('');
}

function renderReportView() {
    const emptyEl = document.getElementById('report-empty-state');
    const wrapEl = document.getElementById('report-content-wrap');
    const dlBtn = document.getElementById('report-download-btn');
    const railDlBtn = document.getElementById('report-rail-download-btn');
    if (!emptyEl || !wrapEl) return;

    const record = appState.activeAnalysis;
    if (!record || !record.consensus) {
        emptyEl.classList.remove('hidden');
        wrapEl.classList.add('hidden');
        if (dlBtn) dlBtn.disabled = true;
        if (railDlBtn) railDlBtn.disabled = true;
        return;
    }

    emptyEl.classList.add('hidden');
    wrapEl.classList.remove('hidden');
    if (dlBtn) dlBtn.disabled = false;
    if (railDlBtn) railDlBtn.disabled = false;

    const metaLabel = document.getElementById('report-meta-label');
    const heading = document.getElementById('report-heading');
    if (metaLabel) {
        const dt = record.updated_at ? new Date(record.updated_at).toLocaleString() : 'Active session';
        metaLabel.textContent = `${record.file_name || 'medical-report.txt'} · ${dt}`;
    }
    if (heading) heading.textContent = 'Final Multidisciplinary Report';

    const finalBody = document.getElementById('report-final-body');
    if (finalBody) finalBody.innerHTML = formatFinalSummaryHtml(record.consensus);

    const parsed = extractConsensusSections(record.consensus);
    const agreeList = document.getElementById('report-agreements-list');
    const disagreeList = document.getElementById('report-disagreements-list');

    if (agreeList) {
        const items = parsed.agreements.length
            ? parsed.agreements
            : ['See the Final Doctor synthesis above for consolidated multidisciplinary alignment across available specialists.'];
        agreeList.innerHTML = items.map(item => `<li>${formatRichText(item)}</li>`).join('');
    }
    if (disagreeList) {
        const failedNames = Object.keys(record.failed_agents || {});
        const items = parsed.disagreements.length ? parsed.disagreements.slice() : [];
        if (failedNames.length) {
            items.unshift(`Unavailable specialist(s): ${failedNames.join(', ')}.`);
        }
        if (!items.length) {
            items.push('Inspect individual specialist notes below for domain-specific caveats or open clinical questions.');
        }
        disagreeList.innerHTML = items.map(item => `<li>${formatRichText(item)}</li>`).join('');
    }

    const specList = document.getElementById('report-specialists-list');
    if (specList) {
        const roles = ['Cardiologist', 'Psychologist', 'Pulmonologist', 'Neurologist'];
        const agents = record.agents || {};
        const failed = record.failed_agents || {};
        const blocks = [];

        roles.forEach((role, idx) => {
            const content = agents[role];
            const err = failed[role];
            if (!content && !err) return;
            const statusText = err ? 'Unavailable' : 'Completed';
            const statusClass = err ? 'is-err' : 'is-ok';
            blocks.push(
                `<details class="specialist-detail"${idx === 0 ? ' open' : ''}>` +
                `<summary>` +
                `<span>${role}</span>` +
                `<span class="status-pill ${statusClass}">${statusText}</span>` +
                `</summary>` +
                `<div class="specialist-detail-body">${formatRichText(content || err)}</div>` +
                `</details>`
            );
        });

        specList.innerHTML = blocks.length
            ? blocks.join('')
            : '<div class="banner-note">Individual specialist notes were summarized into the main report.</div>';
    }
}

function renderChatView() {
    const emptyBanner = document.getElementById('chat-empty-banner');
    const chip = document.getElementById('chat-context-chip');
    const titleEl = document.getElementById('chat-sidebar-title');
    const excerptEl = document.getElementById('chat-sidebar-excerpt');
    const specsEl = document.getElementById('chat-sidebar-specialists');
    const threadEl = document.getElementById('chat-view-thread');
    const countEl = document.getElementById('chat-turn-count');
    const viewInput = document.getElementById('chat-view-input');
    const viewBtn = document.getElementById('chat-view-send-btn');

    const record = appState.activeAnalysis;
    const active = !!(record && record.session_id);

    if (emptyBanner) emptyBanner.classList.toggle('hidden', active);
    if (viewInput) viewInput.disabled = !active;
    if (viewBtn) viewBtn.disabled = !active;

    if (!active) {
        if (chip) chip.textContent = 'Using this analysis: None selected';
        if (titleEl) titleEl.textContent = 'No analysis loaded';
        if (excerptEl) excerptEl.textContent = 'Complete an analysis or open one from History to chat with the team.';
        if (specsEl) specsEl.innerHTML = '';
        if (threadEl) threadEl.innerHTML = '';
        if (countEl) countEl.textContent = '0 messages';
        return;
    }

    const dt = record.updated_at ? new Date(record.updated_at).toLocaleDateString() : 'Today';
    if (chip) chip.textContent = `Using this analysis: ${record.file_name || 'medical-report.txt'} · ${dt}`;
    if (titleEl) titleEl.textContent = record.file_name || 'medical-report.txt';
    if (excerptEl) excerptEl.textContent = (record.consensus || '').slice(0, 260) + ((record.consensus || '').length > 260 ? '...' : '');
    if (specsEl) {
        const agents = record.agents || {};
        specsEl.innerHTML = Object.keys(agents).map(role =>
            `<div style="font-size:0.875rem; color:var(--text-secondary);">${formatRichText(role)}</div>`
        ).join('');
    }

    if (threadEl) {
        threadEl.innerHTML = appState.chatMessages.map(m => {
            const cls = m.role === 'user' ? 'user' : (m.role === 'system' ? 'system' : 'team');
            return `<div class="bubble ${cls}">${formatRichText(m.content)}</div>`;
        }).join('');
        threadEl.scrollTop = threadEl.scrollHeight;
    }
    if (countEl) {
        const n = appState.chatMessages.length;
        countEl.textContent = `${n} ${n === 1 ? 'message' : 'messages'}`;
    }
}

function appendChatViewMessage(msgObj) {
    appState.chatMessages.push(msgObj);
    const threadEl = document.getElementById('chat-view-thread');
    const countEl = document.getElementById('chat-turn-count');
    if (threadEl) {
        const div = document.createElement('div');
        div.className = `bubble ${msgObj.role === 'user' ? 'user' : (msgObj.role === 'system' ? 'system' : 'team')}`;
        div.innerHTML = formatRichText(msgObj.content);
        threadEl.appendChild(div);
        threadEl.scrollTop = threadEl.scrollHeight;
    }
    if (countEl) {
        const n = appState.chatMessages.length;
        countEl.textContent = `${n} ${n === 1 ? 'message' : 'messages'}`;
    }
}

function setChatViewThinking(isThinking) {
    const threadEl = document.getElementById('chat-view-thread');
    if (!threadEl) return;
    const existing = document.getElementById('chat-view-thinking-bubble');
    if (existing) existing.remove();
    if (isThinking) {
        const b = document.createElement('div');
        b.id = 'chat-view-thinking-bubble';
        b.className = 'bubble system';
        b.textContent = 'Multidisciplinary team is preparing a response...';
        threadEl.appendChild(b);
        threadEl.scrollTop = threadEl.scrollHeight;
    }
}

// ============================================================================
// Dashboard & History Renderers
// ============================================================================
function renderHistoryRow(item) {
    const dt = item.updated_at ? new Date(item.updated_at).toLocaleString() : 'Saved locally';
    const excerpt = String(item.consensus || item.report_excerpt || '').replace(/\s+/g, ' ').slice(0, 120);
    return (
        `<div class="history-row">` +
        `<div class="history-row-meta">` +
        `<div class="history-row-title">${formatRichText(item.file_name || 'medical-report.txt')}</div>` +
        `<div class="history-row-sub">${formatRichText(dt)} &middot; ${formatRichText(excerpt)}${excerpt.length >= 120 ? '...' : ''}</div>` +
        `</div>` +
        `<div class="history-row-actions">` +
        `<button type="button" class="btn btn-ghost btn-sm" data-open-report="${item.session_id}">Open Report</button>` +
        `<button type="button" class="btn btn-primary btn-sm" data-open-chat="${item.session_id}">Chat</button>` +
        `</div>` +
        `</div>`
    );
}

function attachHistoryActionHandlers(container) {
    if (!container) return;
    container.querySelectorAll('[data-open-report]').forEach(btn => {
        btn.addEventListener('click', () => {
            const sid = btn.getAttribute('data-open-report');
            const rec = window.MedOrbisHistory ? window.MedOrbisHistory.getSession(currentUserId(), sid) : null;
            if (rec) {
                setActiveAnalysis(rec);
                navigateTo('report');
            }
        });
    });
    container.querySelectorAll('[data-open-chat]').forEach(btn => {
        btn.addEventListener('click', () => {
            const sid = btn.getAttribute('data-open-chat');
            const rec = window.MedOrbisHistory ? window.MedOrbisHistory.getSession(currentUserId(), sid) : null;
            if (rec) {
                setActiveAnalysis(rec);
                navigateTo('chat');
            }
        });
    });
}

function renderDashboardAndHistory() {
    if (typeof window === 'undefined' || !window.MedOrbisHistory) return;
    const sessions = window.MedOrbisHistory.listSessions(currentUserId());
    const recentEl = document.getElementById('dashboard-recent-list');
    const fullEl = document.getElementById('history-full-list');

    if (recentEl) {
        if (!sessions.length) {
            recentEl.innerHTML =
                `<div class="empty-state">` +
                `<span class="mono-label">No Recent Sessions</span>` +
                `<h3>Your workspace is clear</h3>` +
                `<p class="muted-copy">Upload a plain-text medical report to run your first multidisciplinary review.</p>` +
                `<a href="#upload" class="btn btn-primary btn-sm">Upload Report</a>` +
                `</div>`;
        } else {
            recentEl.innerHTML = sessions.slice(0, 5).map(renderHistoryRow).join('');
            attachHistoryActionHandlers(recentEl);
        }
    }

    if (fullEl) {
        const searchInput = document.getElementById('history-search-input');
        const q = searchInput ? searchInput.value.trim().toLowerCase() : '';
        const filtered = q
            ? sessions.filter(s =>
                String(s.file_name || '').toLowerCase().includes(q) ||
                String(s.consensus || '').toLowerCase().includes(q))
            : sessions;

        if (!filtered.length) {
            fullEl.innerHTML =
                `<div class="empty-state">` +
                `<span class="mono-label">History</span>` +
                `<h3>${q ? 'No matching analyses' : 'No saved browser history yet'}</h3>` +
                `<p class="muted-copy">${q ? 'Try clearing your search filter.' : 'Completed analyses in this browser appear here for quick review and follow-up chat.'}</p>` +
                `</div>`;
        } else {
            fullEl.innerHTML = filtered.map(renderHistoryRow).join('');
            attachHistoryActionHandlers(fullEl);
        }
    }
}

// ============================================================================
// Authentication UI & Handlers (/auth/login, /auth/register, /auth/google)
// ============================================================================
function setAuthStatus(message, isError = false) {
    const banner = document.getElementById('auth-status-banner');
    const txt = document.getElementById('auth-status-text');
    if (!banner || !txt) return;
    txt.textContent = message;
    banner.classList.remove('hidden', 'is-error', 'is-ok');
    banner.classList.add(isError ? 'is-error' : 'is-ok');
}

function clearAuthStatus() {
    const banner = document.getElementById('auth-status-banner');
    if (banner) banner.classList.add('hidden');
}

function setAuthTab(mode) {
    appState.authMode = mode === 'register' ? 'register' : 'login';
    const loginTab = document.getElementById('auth-tab-login');
    const regTab = document.getElementById('auth-tab-register');
    const submitBtn = document.getElementById('auth-submit-btn');
    const pwInput = document.getElementById('auth-password');

    if (loginTab) {
        loginTab.classList.toggle('is-active', appState.authMode === 'login');
        loginTab.setAttribute('aria-selected', appState.authMode === 'login' ? 'true' : 'false');
    }
    if (regTab) {
        regTab.classList.toggle('is-active', appState.authMode === 'register');
        regTab.setAttribute('aria-selected', appState.authMode === 'register' ? 'true' : 'false');
    }
    if (submitBtn) {
        submitBtn.textContent = appState.authMode === 'register' ? 'Create account & Sign in' : 'Sign in';
    }
    if (pwInput) {
        pwInput.setAttribute('autocomplete', appState.authMode === 'register' ? 'new-password' : 'current-password');
    }
    clearAuthStatus();
}

function updateAuthUI() {
    const loggedIn = !!(appState.token && appState.user);
    const userPill = document.getElementById('header-user-pill');
    const userEmail = document.getElementById('header-user-email');
    const authBtn = document.getElementById('header-auth-btn');
    const logoutBtn = document.getElementById('header-logout-btn');
    const uploadWarn = document.getElementById('upload-auth-warning');
    const dashGreeting = document.getElementById('dashboard-greeting');
    const dashAuthText = document.getElementById('dashboard-auth-text');

    if (userPill) userPill.classList.toggle('hidden', !loggedIn);
    if (userEmail) userEmail.textContent = loggedIn ? (appState.user.email || 'Signed in') : '';
    if (authBtn) authBtn.classList.toggle('hidden', loggedIn);
    if (logoutBtn) logoutBtn.classList.toggle('hidden', !loggedIn);
    if (uploadWarn) uploadWarn.classList.toggle('hidden', loggedIn);

    if (dashGreeting) {
        dashGreeting.textContent = loggedIn ? `Workspace · ${appState.user.email}` : 'Clinical Workspace';
    }
    if (dashAuthText) {
        dashAuthText.textContent = loggedIn
            ? `Signed in as ${appState.user.email}. Browser history is scoped to your account.`
            : 'Sign in to run authenticated analyses and scope browser history to your user ID.';
    }
    renderDashboardAndHistory();
}

async function handleAuthSubmit(e) {
    e.preventDefault();
    clearAuthStatus();
    const emailEl = document.getElementById('auth-email');
    const pwEl = document.getElementById('auth-password');
    const submitBtn = document.getElementById('auth-submit-btn');
    if (!emailEl || !pwEl) return;

    const email = emailEl.value.trim();
    const password = pwEl.value;
    if (!email || !password) {
        setAuthStatus('Please enter both email and password.', true);
        return;
    }

    if (submitBtn) submitBtn.disabled = true;
    try {
        if (appState.authMode === 'register') {
            const regRes = await fetch('/auth/register', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ email, password })
            });
            const regBody = await regRes.json().catch(() => ({}));
            if (!regRes.ok) {
                setAuthStatus(regBody.error || `Registration failed (${regRes.status}).`, true);
                return;
            }
        }

        const loginRes = await fetch('/auth/login', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ email, password })
        });
        const loginBody = await loginRes.json().catch(() => ({}));
        if (!loginRes.ok || !loginBody.access_token) {
            setAuthStatus(loginBody.error || `Sign in failed (${loginRes.status}).`, true);
            return;
        }

        saveAuthSession(loginBody.access_token, loginBody.user);
        pwEl.value = '';
        setAuthStatus('Signed in successfully.', false);
        navigateTo('dashboard');
    } catch (_) {
        setAuthStatus('Unable to reach authentication server. Please try again.', true);
    } finally {
        if (submitBtn) submitBtn.disabled = false;
    }
}

let googleAuthInitialized = false;
let googleScriptLoading = false;

async function initGoogleSignIn() {
    if (typeof window === 'undefined' || typeof document === 'undefined') return;
    if (googleAuthInitialized) return;

    const container = document.getElementById('google-button-container');
    const fallbackBtn = document.getElementById('google-fallback-btn');
    const note = document.getElementById('google-config-note');

    const showFallback = () => {
        if (container) container.classList.add('hidden');
        if (fallbackBtn) fallbackBtn.classList.remove('hidden');
        if (note) note.classList.remove('hidden');
    };

    let clientId = window.MEDORBIS_GOOGLE_CLIENT_ID ? String(window.MEDORBIS_GOOGLE_CLIENT_ID).trim() : '';
    if (!clientId && typeof fetch === 'function') {
        try {
            const cfgRes = await fetch('/auth/config');
            if (cfgRes && cfgRes.ok) {
                const cfgData = await cfgRes.json().catch(() => ({}));
                if (cfgData && cfgData.google_client_id) {
                    clientId = String(cfgData.google_client_id).trim();
                    if (clientId) {
                        window.MEDORBIS_GOOGLE_CLIENT_ID = clientId;
                    }
                }
            }
        } catch (_) {
            clientId = '';
        }
    }

    if (!clientId) {
        showFallback();
        return;
    }

    if (fallbackBtn) fallbackBtn.classList.add('hidden');
    if (note) note.textContent = 'Sign in with your Google account.';

    const renderButton = () => {
        if (googleAuthInitialized) return;
        if (!window.google || !window.google.accounts || !window.google.accounts.id || !container) return;
        googleAuthInitialized = true;
        container.innerHTML = '';
        container.classList.remove('hidden');
        window.google.accounts.id.initialize({
            client_id: clientId,
            callback: async (response) => {
                if (!response || !response.credential) return;
                try {
                    const res = await fetch('/auth/google', {
                        method: 'POST',
                        headers: { 'Content-Type': 'application/json' },
                        body: JSON.stringify({ credential: response.credential })
                    });
                    const data = await res.json().catch(() => ({}));
                    if (!res.ok || !data.access_token) {
                        setAuthStatus(data.error || 'Google Sign-In failed.', true);
                        return;
                    }
                    saveAuthSession(data.access_token, data.user);
                    navigateTo('dashboard');
                } catch (_) {
                    setAuthStatus('Google Sign-In network error.', true);
                }
            }
        });
        window.google.accounts.id.renderButton(container, {
            theme: document.documentElement.getAttribute('data-theme') === 'light' ? 'outline' : 'filled_black',
            size: 'large',
            width: 320
        });
    };

    if (window.google && window.google.accounts && window.google.accounts.id) {
        renderButton();
        return;
    }

    const gsiUrl = 'https://accounts.google.com/gsi/client';
    const existingScript = typeof document.querySelector === 'function'
        ? document.querySelector(`script[src="${gsiUrl}"]`)
        : null;
    if (existingScript || googleScriptLoading) {
        if (existingScript) {
            existingScript.addEventListener('load', renderButton, { once: true });
        }
        return;
    }

    googleScriptLoading = true;
    const gScript = document.createElement('script');
    gScript.src = gsiUrl;
    gScript.async = true;
    gScript.defer = true;
    gScript.onload = () => {
        googleScriptLoading = false;
        renderButton();
    };
    gScript.onerror = () => {
        googleScriptLoading = false;
        showFallback();
    };
    document.head.appendChild(gScript);
}

// ============================================================================
// Theme Toggle & Hash SPA Router
// ============================================================================
const VALID_VIEWS = ['landing', 'auth', 'dashboard', 'upload', 'analysis', 'report', 'chat', 'history'];

function applyTheme(theme) {
    if (typeof document === 'undefined' || !document.documentElement) return;
    const next = theme === 'light' ? 'light' : 'dark';
    document.documentElement.setAttribute('data-theme', next);
    safeStorageSet(THEME_KEY, next);
    const btn = document.getElementById('theme-toggle-btn');
    if (btn) btn.textContent = next === 'light' ? 'Dark mode' : 'Light mode';
}

function initScrollReveal() {
    if (typeof document === 'undefined' || typeof IntersectionObserver === 'undefined') return;
    let reduced = false;
    try {
        reduced = !!(typeof window !== 'undefined' && window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches);
    } catch (_) {
        reduced = false;
    }
    if (reduced) return;

    const nodes = document.querySelectorAll('[data-reveal]');
    if (!nodes.length) return;

    const observer = new IntersectionObserver((entries) => {
        entries.forEach(entry => {
            if (entry.isIntersecting) {
                entry.target.classList.remove('is-pre-reveal');
                observer.unobserve(entry.target);
            }
        });
    }, { threshold: 0.08 });

    let cardIndex = 0;
    nodes.forEach(el => {
        if (el.classList.contains('specialist-card') || el.classList.contains('process-card')) {
            if (el.style && typeof el.style.setProperty === 'function') {
                el.style.setProperty('--reveal-delay', `${(cardIndex % 4) * 70}ms`);
            }
            cardIndex++;
        }
        const rect = el.getBoundingClientRect ? el.getBoundingClientRect() : null;
        if (!rect || rect.top > (window.innerHeight || 900) * 0.92) {
            el.classList.add('is-pre-reveal');
        }
        observer.observe(el);
    });
}

function navigateTo(viewName) {
    if (typeof document === 'undefined') return;
    const target = VALID_VIEWS.includes(viewName) ? viewName : 'landing';
    appState.currentView = target;

    document.querySelectorAll('.view').forEach(sec => {
        const active = sec.getAttribute('data-view') === target;
        sec.classList.toggle('is-active', active);
    });

    document.querySelectorAll('[data-nav]').forEach(link => {
        link.classList.toggle('is-active', link.getAttribute('data-nav') === target);
    });

    const navEl = document.getElementById('primary-nav');
    const menuBtn = document.getElementById('mobile-menu-btn');
    if (navEl) navEl.classList.remove('is-open');
    if (menuBtn) menuBtn.setAttribute('aria-expanded', 'false');

    if (typeof window !== 'undefined' && window.location && 'hash' in window.location) {
        const desiredHash = `#${target}`;
        if (window.location.hash !== desiredHash) {
            window.location.hash = desiredHash;
        }
    }

    if (target === 'dashboard' || target === 'history') {
        renderDashboardAndHistory();
    } else if (target === 'report') {
        renderReportView();
    } else if (target === 'chat') {
        renderChatView();
    }

    if (typeof window !== 'undefined' && typeof window.scrollTo === 'function') {
        window.scrollTo({ top: 0, behavior: 'auto' });
    }
}

function initAppShell() {
    if (typeof document === 'undefined' || !document.getElementById('view-landing')) return;

    loadSavedAuth();
    applyTheme(safeStorageGet(THEME_KEY) || 'light');
    updateAuthUI();
    initScrollReveal();

    const themeBtn = document.getElementById('theme-toggle-btn');
    if (themeBtn) {
        themeBtn.addEventListener('click', () => {
            const cur = document.documentElement.getAttribute('data-theme') || 'light';
            applyTheme(cur === 'dark' ? 'light' : 'dark');
        });
    }

    const mobileBtn = document.getElementById('mobile-menu-btn');
    const navEl = document.getElementById('primary-nav');
    if (mobileBtn && navEl) {
        mobileBtn.addEventListener('click', () => {
            const open = navEl.classList.toggle('is-open');
            mobileBtn.setAttribute('aria-expanded', open ? 'true' : 'false');
        });
    }

    const authForm = document.getElementById('auth-form');
    if (authForm) authForm.addEventListener('submit', handleAuthSubmit);

    const tabLogin = document.getElementById('auth-tab-login');
    const tabReg = document.getElementById('auth-tab-register');
    if (tabLogin) tabLogin.addEventListener('click', () => setAuthTab('login'));
    if (tabReg) tabReg.addEventListener('click', () => setAuthTab('register'));

    const logoutBtn = document.getElementById('header-logout-btn');
    if (logoutBtn) {
        logoutBtn.addEventListener('click', () => {
            saveAuthSession('', null);
            resetWorkflowUI();
            setActiveAnalysis(null);
            navigateTo('landing');
        });
    }

    const reportDlBtn = document.getElementById('report-download-btn');
    const reportRailDlBtn = document.getElementById('report-rail-download-btn');
    if (reportDlBtn) reportDlBtn.addEventListener('click', () => downloadComplianceTrace());
    if (reportRailDlBtn) reportRailDlBtn.addEventListener('click', () => downloadComplianceTrace());

    const analysisResetBtn = document.getElementById('analysis-reset-btn');
    if (analysisResetBtn) analysisResetBtn.addEventListener('click', resetToUploadView);

    const chatViewForm = document.getElementById('chat-view-form');
    const chatViewInput = document.getElementById('chat-view-input');
    if (chatViewForm && chatViewInput) {
        chatViewForm.addEventListener('submit', async (e) => {
            e.preventDefault();
            const val = chatViewInput.value.trim();
            if (!val) return;
            chatViewInput.value = '';
            await sendChatText(val);
        });
    }

    const toggleSummaryBtn = document.getElementById('chat-toggle-summary-btn');
    const summaryPanel = document.getElementById('chat-summary-panel');
    if (toggleSummaryBtn && summaryPanel) {
        toggleSummaryBtn.addEventListener('click', () => {
            summaryPanel.classList.toggle('hidden');
        });
    }

    const searchInput = document.getElementById('history-search-input');
    if (searchInput) searchInput.addEventListener('input', renderDashboardAndHistory);

    const clearHistoryBtn = document.getElementById('history-clear-btn');
    if (clearHistoryBtn) {
        clearHistoryBtn.addEventListener('click', () => {
            if (window.MedOrbisHistory) {
                window.MedOrbisHistory.clearUserHistory(currentUserId());
                renderDashboardAndHistory();
            }
        });
    }

    initGoogleSignIn();

    const syncHash = () => {
        const rawHash = (window.location.hash || '#landing').replace(/^#/, '');
        navigateTo(VALID_VIEWS.includes(rawHash) ? rawHash : 'landing');
    };
    window.addEventListener('hashchange', syncHash);
    syncHash();
}

initAppShell();
