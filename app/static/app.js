/**
 * Video Anomaly Detection — Frontend Application Logic
 * Handles file upload, API communication, progress animation, and result rendering.
 */

// ── DOM Elements ─────────────────────────────────────
const $ = (sel) => document.querySelector(sel);
const api = 'http://localhost:5000/api';

const elements = {
    // Upload
    uploadZone: $('#upload-zone'),
    videoInput: $('#video-input'),
    browseBtn: $('#browse-btn'),
    uploadDefault: $('#upload-default'),
    uploadSelected: $('#upload-selected'),
    fileName: $('#file-name'),
    fileSize: $('#file-size'),
    fileRemove: $('#file-remove'),
    videoPreview: $('#video-preview'),
    analyzeBtn: $('#analyze-btn'),

    // Sections
    uploadSection: $('#upload-section'),
    processingSection: $('#processing-section'),
    resultsSection: $('#results-section'),

    // Processing
    progressFill: $('#progress-fill'),
    progressText: $('#progress-text'),
    steps: {
        upload: $('#step-upload'),
        motion: $('#step-motion'),
        flow: $('#step-flow'),
        predict: $('#step-predict'),
    },

    // Results
    verdictCard: $('#verdict-card'),
    verdictIcon: $('#verdict-icon'),
    verdictText: $('#verdict-text'),
    verdictDesc: $('#verdict-desc'),
    confidenceRingProgress: $('#confidence-ring-progress'),
    confidenceValue: $('#confidence-value'),
    statDuration: $('#stat-duration'),
    statFrames: $('#stat-frames'),
    statResolution: $('#stat-resolution'),
    statProcessing: $('#stat-processing'),
    featuresList: $('#features-list'),
    confBarNormal: $('#conf-bar-normal'),
    confBarAnomaly: $('#conf-bar-anomaly'),
    confValueNormal: $('#conf-value-normal'),
    confValueAnomaly: $('#conf-value-anomaly'),
    motionCanvas: $('#motion-canvas'),
    newAnalysisBtn: $('#new-analysis-btn'),

    // Header
    modelStatus: $('#model-status'),
};

let selectedFile = null;


// ── Health Check ─────────────────────────────────────
async function checkHealth() {
    try {
        const res = await fetch(`${api}/health`);
        const data = await res.json();
        const statusPill = elements.modelStatus;
        if (data.model_loaded) {
            statusPill.classList.add('online');
            statusPill.classList.remove('offline');
            statusPill.querySelector('.status-text').textContent = 'Model Ready';
        } else {
            statusPill.classList.add('offline');
            statusPill.classList.remove('online');
            statusPill.querySelector('.status-text').textContent = 'Model Not Loaded';
        }
    } catch {
        const statusPill = elements.modelStatus;
        statusPill.classList.add('offline');
        statusPill.classList.remove('online');
        statusPill.querySelector('.status-text').textContent = 'Server Offline';
    }
}


// ── File Handling ────────────────────────────────────
function formatFileSize(bytes) {
    if (bytes < 1024) return bytes + ' B';
    if (bytes < 1024 * 1024) return (bytes / 1024).toFixed(1) + ' KB';
    return (bytes / (1024 * 1024)).toFixed(1) + ' MB';
}

function handleFileSelect(file) {
    if (!file) return;

    const ext = file.name.split('.').pop().toLowerCase();
    const allowed = ['mp4', 'avi', 'mov', 'mkv', 'wmv', 'flv', 'webm'];
    if (!allowed.includes(ext)) {
        showToast('Unsupported file format. Please use: ' + allowed.join(', '), 'error');
        return;
    }

    if (file.size > 200 * 1024 * 1024) {
        showToast('File too large. Maximum size is 200MB.', 'error');
        return;
    }

    selectedFile = file;
    elements.fileName.textContent = file.name;
    elements.fileSize.textContent = formatFileSize(file.size);

    // Show preview
    const url = URL.createObjectURL(file);
    elements.videoPreview.src = url;
    elements.videoPreview.load();

    // Switch UI state
    elements.uploadDefault.classList.add('hidden');
    elements.uploadSelected.classList.remove('hidden');
    elements.analyzeBtn.classList.remove('hidden');
}

function resetUpload() {
    selectedFile = null;
    elements.videoInput.value = '';
    elements.uploadDefault.classList.remove('hidden');
    elements.uploadSelected.classList.add('hidden');
    elements.analyzeBtn.classList.add('hidden');
    if (elements.videoPreview.src) {
        URL.revokeObjectURL(elements.videoPreview.src);
        elements.videoPreview.src = '';
    }
}


// ── Drag & Drop ──────────────────────────────────────
elements.uploadZone.addEventListener('dragover', (e) => {
    e.preventDefault();
    elements.uploadZone.classList.add('drag-over');
});

elements.uploadZone.addEventListener('dragleave', (e) => {
    e.preventDefault();
    elements.uploadZone.classList.remove('drag-over');
});

elements.uploadZone.addEventListener('drop', (e) => {
    e.preventDefault();
    elements.uploadZone.classList.remove('drag-over');
    const file = e.dataTransfer.files[0];
    handleFileSelect(file);
});

elements.uploadZone.addEventListener('click', (e) => {
    if (e.target === elements.fileRemove || e.target.closest('.file-remove')) return;
    if (!selectedFile) {
        elements.videoInput.click();
    }
});

elements.browseBtn.addEventListener('click', (e) => {
    e.stopPropagation();
    elements.videoInput.click();
});

elements.videoInput.addEventListener('change', (e) => {
    handleFileSelect(e.target.files[0]);
});

elements.fileRemove.addEventListener('click', (e) => {
    e.stopPropagation();
    resetUpload();
});


// ── Progress Animation ──────────────────────────────
function setProgress(percent) {
    elements.progressFill.style.width = percent + '%';
    elements.progressText.textContent = Math.round(percent) + '%';
}

function setStepState(stepKey, state) {
    const step = elements.steps[stepKey];
    if (!step) return;
    step.classList.remove('active', 'done');
    if (state) step.classList.add(state);
}

async function animateProcessing() {
    // Reset
    Object.keys(elements.steps).forEach(k => setStepState(k, ''));
    setProgress(0);

    // Step 1: Upload
    setStepState('upload', 'active');
    await animateProgress(0, 20, 800);
    setStepState('upload', 'done');

    // Step 2: Motion
    setStepState('motion', 'active');
    await animateProgress(20, 50, 1200);
    setStepState('motion', 'done');

    // Step 3: Flow
    setStepState('flow', 'active');
    await animateProgress(50, 80, 1000);
    setStepState('flow', 'done');

    // Step 4: Predict
    setStepState('predict', 'active');
    await animateProgress(80, 95, 600);
}

function animateProgress(from, to, duration) {
    return new Promise(resolve => {
        const startTime = performance.now();
        function tick(now) {
            const elapsed = now - startTime;
            const progress = Math.min(elapsed / duration, 1);
            const value = from + (to - from) * easeOutCubic(progress);
            setProgress(value);
            if (progress < 1) {
                requestAnimationFrame(tick);
            } else {
                resolve();
            }
        }
        requestAnimationFrame(tick);
    });
}

function easeOutCubic(t) {
    return 1 - Math.pow(1 - t, 3);
}


// ── Analysis ─────────────────────────────────────────
elements.analyzeBtn.addEventListener('click', startAnalysis);

async function startAnalysis() {
    if (!selectedFile) return;

    // Show processing, hide upload
    elements.uploadSection.classList.add('hidden');
    elements.resultsSection.classList.add('hidden');
    elements.processingSection.classList.remove('hidden');

    // Start progress animation
    const progressPromise = animateProcessing();

    // Send to backend
    const formData = new FormData();
    formData.append('video', selectedFile);

    try {
        const res = await fetch(`${api}/predict`, {
            method: 'POST',
            body: formData,
        });

        // Wait for animation to at least reach step 4
        await progressPromise;

        if (!res.ok) {
            const err = await res.json();
            throw new Error(err.error || 'Server error');
        }

        const data = await res.json();

        // Complete progress
        setStepState('predict', 'done');
        await animateProgress(95, 100, 300);

        // Short pause for effect
        await sleep(400);

        // Show results
        showResults(data);

    } catch (err) {
        showToast(err.message || 'Analysis failed. Please try again.', 'error');
        elements.processingSection.classList.add('hidden');
        elements.uploadSection.classList.remove('hidden');
    }
}


// ── Display Results ──────────────────────────────────
function showResults(data) {
    elements.processingSection.classList.add('hidden');
    elements.resultsSection.classList.remove('hidden');

    const isAnomaly = data.is_anomaly;

    // Verdict card
    elements.verdictCard.className = 'verdict-card ' + (isAnomaly ? 'anomaly' : 'normal');

    elements.verdictIcon.innerHTML = isAnomaly
        ? `<svg width="32" height="32" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"/><line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12.01" y2="17"/></svg>`
        : `<svg width="32" height="32" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"/><polyline points="22 4 12 14.01 9 11.01"/></svg>`;

    elements.verdictText.textContent = data.prediction;
    elements.verdictDesc.textContent = isAnomaly
        ? 'Anomalous activity was detected in this video. The motion patterns indicate unusual behavior.'
        : 'No anomalous activity was detected. The video shows normal behavioral patterns.';

    // Confidence ring
    const confidence = isAnomaly ? data.confidence.anomaly : data.confidence.normal;
    const circumference = 2 * Math.PI * 52; // r=52
    const offset = circumference - (confidence / 100) * circumference;

    setTimeout(() => {
        elements.confidenceRingProgress.style.strokeDashoffset = offset;
    }, 100);
    elements.confidenceValue.textContent = confidence + '%';

    // Stats
    const dur = data.video_info.duration;
    elements.statDuration.textContent = dur >= 60
        ? Math.floor(dur / 60) + 'm ' + Math.round(dur % 60) + 's'
        : dur.toFixed(1) + 's';
    elements.statFrames.textContent = data.video_info.total_frames.toLocaleString();
    elements.statResolution.textContent = data.video_info.resolution;
    elements.statProcessing.textContent = data.processing_time_seconds + 's';

    // Features
    const featureLabels = {
        mean_motion: 'Mean Motion',
        max_motion: 'Max Motion',
        std_motion: 'Motion Std Dev',
        mean_flow: 'Mean Optical Flow',
        max_flow: 'Max Optical Flow',
    };

    elements.featuresList.innerHTML = Object.entries(data.features)
        .map(([key, value]) => `
            <div class="feature-item">
                <span class="feature-name">${featureLabels[key] || key}</span>
                <span class="feature-value">${value.toFixed(4)}</span>
            </div>
        `).join('');

    // Confidence bars
    setTimeout(() => {
        elements.confBarNormal.style.width = data.confidence.normal + '%';
        elements.confBarAnomaly.style.width = data.confidence.anomaly + '%';
    }, 200);
    elements.confValueNormal.textContent = data.confidence.normal + '%';
    elements.confValueAnomaly.textContent = data.confidence.anomaly + '%';

    // Motion timeline chart
    if (data.motion_timeline && data.motion_timeline.length > 0) {
        drawMotionChart(data.motion_timeline, isAnomaly);
    }

    // Scroll to results
    elements.resultsSection.scrollIntoView({ behavior: 'smooth', block: 'start' });
}


// ── Motion Timeline Chart (Canvas) ───────────────────
function drawMotionChart(timeline, isAnomaly) {
    const canvas = elements.motionCanvas;
    const ctx = canvas.getContext('2d');
    const container = canvas.parentElement;

    // High-DPI support
    const dpr = window.devicePixelRatio || 1;
    const rect = container.getBoundingClientRect();
    canvas.width = rect.width * dpr;
    canvas.height = rect.height * dpr;
    canvas.style.width = rect.width + 'px';
    canvas.style.height = rect.height + 'px';
    ctx.scale(dpr, dpr);

    const w = rect.width;
    const h = rect.height;
    const padding = { top: 20, right: 20, bottom: 30, left: 50 };
    const chartW = w - padding.left - padding.right;
    const chartH = h - padding.top - padding.bottom;

    const maxVal = Math.max(...timeline) * 1.1;
    const minVal = 0;

    ctx.clearRect(0, 0, w, h);

    // Grid lines
    ctx.strokeStyle = 'rgba(255, 255, 255, 0.05)';
    ctx.lineWidth = 1;
    const gridLines = 4;
    for (let i = 0; i <= gridLines; i++) {
        const y = padding.top + (chartH / gridLines) * i;
        ctx.beginPath();
        ctx.moveTo(padding.left, y);
        ctx.lineTo(w - padding.right, y);
        ctx.stroke();

        // Labels
        const val = maxVal - (maxVal / gridLines) * i;
        ctx.fillStyle = 'rgba(255, 255, 255, 0.3)';
        ctx.font = '10px "JetBrains Mono", monospace';
        ctx.textAlign = 'right';
        ctx.fillText(val.toFixed(1), padding.left - 8, y + 4);
    }

    // X-axis label
    ctx.fillStyle = 'rgba(255, 255, 255, 0.25)';
    ctx.font = '10px "Inter", sans-serif';
    ctx.textAlign = 'center';
    ctx.fillText('Frame Segments →', w / 2, h - 4);

    // Draw area gradient
    const lineColor = isAnomaly ? '#ef4444' : '#10b981';
    const gradientTop = isAnomaly ? 'rgba(239, 68, 68, 0.2)' : 'rgba(16, 185, 129, 0.2)';
    const gradientBot = 'rgba(0, 0, 0, 0)';

    const grad = ctx.createLinearGradient(0, padding.top, 0, padding.top + chartH);
    grad.addColorStop(0, gradientTop);
    grad.addColorStop(1, gradientBot);

    // Build path points
    const points = timeline.map((val, i) => ({
        x: padding.left + (chartW / (timeline.length - 1)) * i,
        y: padding.top + chartH - ((val - minVal) / (maxVal - minVal)) * chartH,
    }));

    // Draw filled area
    ctx.beginPath();
    ctx.moveTo(points[0].x, padding.top + chartH);
    points.forEach(p => ctx.lineTo(p.x, p.y));
    ctx.lineTo(points[points.length - 1].x, padding.top + chartH);
    ctx.closePath();
    ctx.fillStyle = grad;
    ctx.fill();

    // Draw line
    ctx.beginPath();
    ctx.moveTo(points[0].x, points[0].y);
    for (let i = 1; i < points.length; i++) {
        const xc = (points[i - 1].x + points[i].x) / 2;
        const yc = (points[i - 1].y + points[i].y) / 2;
        ctx.quadraticCurveTo(points[i - 1].x, points[i - 1].y, xc, yc);
    }
    ctx.lineTo(points[points.length - 1].x, points[points.length - 1].y);
    ctx.strokeStyle = lineColor;
    ctx.lineWidth = 2;
    ctx.stroke();

    // Draw dots at peaks
    const threshold = maxVal * 0.6;
    points.forEach((p, i) => {
        if (timeline[i] > threshold) {
            ctx.beginPath();
            ctx.arc(p.x, p.y, 3, 0, Math.PI * 2);
            ctx.fillStyle = lineColor;
            ctx.fill();
            ctx.strokeStyle = 'rgba(255, 255, 255, 0.3)';
            ctx.lineWidth = 1;
            ctx.stroke();
        }
    });
}


// ── New Analysis ─────────────────────────────────────
elements.newAnalysisBtn.addEventListener('click', () => {
    resetUpload();
    elements.resultsSection.classList.add('hidden');
    elements.processingSection.classList.add('hidden');
    elements.uploadSection.classList.remove('hidden');

    // Reset confidence ring
    elements.confidenceRingProgress.style.strokeDashoffset = 326.73;

    window.scrollTo({ top: 0, behavior: 'smooth' });
});


// ── Toast Notifications ──────────────────────────────
function showToast(message, type = 'info') {
    const existing = document.querySelector('.toast');
    if (existing) existing.remove();

    const toast = document.createElement('div');
    toast.className = `toast toast-${type}`;
    toast.innerHTML = `
        <span class="toast-icon">
            ${type === 'error' ? '⚠' : type === 'success' ? '✓' : 'ℹ'}
        </span>
        <span class="toast-msg">${message}</span>
    `;

    // Inline styling for toast (keeps it self-contained)
    Object.assign(toast.style, {
        position: 'fixed',
        bottom: '24px',
        left: '50%',
        transform: 'translateX(-50%) translateY(20px)',
        padding: '12px 24px',
        borderRadius: '12px',
        background: type === 'error' ? 'rgba(239,68,68,0.15)' : 'rgba(99,102,241,0.15)',
        border: `1px solid ${type === 'error' ? 'rgba(239,68,68,0.3)' : 'rgba(99,102,241,0.3)'}`,
        backdropFilter: 'blur(16px)',
        color: '#f1f1f4',
        fontSize: '14px',
        fontWeight: '500',
        fontFamily: 'Inter, sans-serif',
        display: 'flex',
        alignItems: 'center',
        gap: '10px',
        zIndex: '9999',
        opacity: '0',
        transition: 'all 0.4s cubic-bezier(0.16, 1, 0.3, 1)',
        boxShadow: '0 8px 32px rgba(0,0,0,0.4)',
    });

    document.body.appendChild(toast);

    requestAnimationFrame(() => {
        toast.style.opacity = '1';
        toast.style.transform = 'translateX(-50%) translateY(0)';
    });

    setTimeout(() => {
        toast.style.opacity = '0';
        toast.style.transform = 'translateX(-50%) translateY(20px)';
        setTimeout(() => toast.remove(), 400);
    }, 4000);
}


// ── Utilities ────────────────────────────────────────
function sleep(ms) {
    return new Promise(resolve => setTimeout(resolve, ms));
}


// ── Window Resize Handler ────────────────────────────
window.addEventListener('resize', () => {
    // Redraw chart if results are visible
    if (!elements.resultsSection.classList.contains('hidden') && elements.motionCanvas.width > 0) {
        // The chart data isn't stored, so we skip redraw here
    }
});


// ── Init ─────────────────────────────────────────────
document.addEventListener('DOMContentLoaded', () => {
    checkHealth();
    setInterval(checkHealth, 30000); // Re-check every 30s
});
