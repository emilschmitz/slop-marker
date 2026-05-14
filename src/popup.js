const MODEL_ID = 'untrained-ai-detector';

const els = {
  input: document.querySelector('[data-input]'),
  analyzeText: document.querySelector('[data-analyze-text]'),
  scanPage: document.querySelector('[data-scan-page]'),
  clearPage: document.querySelector('[data-clear-page]'),
  status: document.querySelector('[data-status]'),
  stage: document.querySelector('[data-stage]'),
  elapsed: document.querySelector('[data-elapsed]'),
  progress: document.querySelector('[data-progress]'),
  progressText: document.querySelector('[data-progress-text]'),
  result: document.querySelector('[data-result]')
};

let activeTimer = null;
let activeStartedAt = 0;

function setBusy(isBusy) {
  els.analyzeText.disabled = isBusy;
  els.scanPage.disabled = isBusy;
  els.clearPage.disabled = isBusy;
}

function startTimer() {
  activeStartedAt = performance.now();
  stopTimer();
  activeTimer = setInterval(() => {
    els.elapsed.textContent = `${Math.round(performance.now() - activeStartedAt)} ms`;
  }, 100);
}

function stopTimer(finalMs) {
  if (activeTimer) {
    clearInterval(activeTimer);
    activeTimer = null;
  }

  if (typeof finalMs === 'number') {
    els.elapsed.textContent = `${Math.round(finalMs)} ms`;
  }
}

function resetProgress(stage = 'Ready') {
  els.status.textContent = stage;
  els.stage.textContent = stage;
  els.elapsed.textContent = '0 ms';
  els.progress.value = 0;
  els.progressText.textContent = '0 / 0 chunks';
}

function updateProgress(message) {
  const total = Number(message.total || 0);
  const processed = Number(message.processed || 0);
  const percent = total ? Math.round((processed / total) * 100) : 0;
  const stage = formatStage(message.stage);

  els.status.textContent = stage;
  els.stage.textContent = stage;
  els.progress.value = percent;
  els.progressText.textContent = `${processed} / ${total} chunks`;

  if (typeof message.elapsedMs === 'number') {
    els.elapsed.textContent = `${message.elapsedMs} ms`;
  }
}

function formatStage(stage) {
  const labels = {
    prepared: 'Prepared chunks',
    'model-loaded': 'Model loaded',
    classifying: 'Processing in worker',
    complete: 'Complete',
    error: 'Error'
  };

  return labels[stage] || stage || 'Working';
}

function summarizeScores(scores) {
  if (!scores.length) {
    return { max: 0, avg: 0 };
  }

  const max = scores.reduce((value, score) => Math.max(value, Number(score) || 0), 0);
  const avg = scores.reduce((sum, score) => sum + (Number(score) || 0), 0) / scores.length;
  return { max, avg };
}

function renderTextResult(result) {
  const scores = result.scores || [];
  const chunks = result.chunks || [];
  const summary = summarizeScores(scores);
  const rows = chunks.slice(0, 5).map((chunk, index) => {
    const score = Number(scores[index] || 0);
    return `
      <li>
        <span>${Math.round(score * 100)}%</span>
        <p>${escapeHtml(chunk.text.slice(0, 160))}</p>
      </li>
    `;
  }).join('');

  els.result.innerHTML = `
    <dl>
      <div><dt>Model</dt><dd>${escapeHtml(result.model || MODEL_ID)}</dd></div>
      <div><dt>Worker</dt><dd>${escapeHtml(result.device || 'worker')}</dd></div>
      <div><dt>Chunks</dt><dd>${chunks.length}</dd></div>
      <div><dt>Max score</dt><dd>${Math.round(summary.max * 100)}%</dd></div>
      <div><dt>Average</dt><dd>${Math.round(summary.avg * 100)}%</dd></div>
      <div><dt>Total time</dt><dd>${result.timings?.totalMs ?? 0} ms</dd></div>
    </dl>
    <ol>${rows}</ol>
  `;
}

function renderPageResult(result) {
  els.result.innerHTML = `
    <dl>
      <div><dt>Status</dt><dd>${escapeHtml(result.status || 'complete')}</dd></div>
      <div><dt>Model</dt><dd>${escapeHtml(result.model || MODEL_ID)}</dd></div>
      <div><dt>Worker</dt><dd>${escapeHtml(result.device || 'worker')}</dd></div>
      <div><dt>Chunks</dt><dd>${result.chunks || 0}</dd></div>
      <div><dt>Highlights</dt><dd>${result.marks || 0}</dd></div>
      <div><dt>Max score</dt><dd>${Math.round((result.maxScore || 0) * 100)}%</dd></div>
      <div><dt>Total time</dt><dd>${result.timings?.totalMs ?? 0} ms</dd></div>
    </dl>
  `;
}

function renderError(error) {
  els.status.textContent = 'Error';
  els.stage.textContent = 'Error';
  els.result.innerHTML = `<p class="error">${escapeHtml(error.message || String(error))}</p>`;
}

function escapeHtml(value) {
  return String(value).replace(/[&<>"']/g, (char) => ({
    '&': '&amp;',
    '<': '&lt;',
    '>': '&gt;',
    '"': '&quot;',
    "'": '&#39;'
  })[char]);
}

function classifyPayload(payload) {
  return new Promise((resolve, reject) => {
    const worker = new Worker(chrome.runtime.getURL('worker.bundle.js'));
    const id = crypto.randomUUID();

    worker.onmessage = (event) => {
      const message = event.data || {};
      if (message.id !== id) {
        return;
      }

      if (message.type === 'progress') {
        updateProgress(message);
        return;
      }

      worker.terminate();
      if (message.type === 'error') {
        reject(new Error(message.error || 'Worker inference failed'));
      } else {
        resolve(message);
      }
    };

    worker.onerror = (event) => {
      worker.terminate();
      reject(new Error(event.message || 'Worker runtime error'));
    };

    worker.postMessage({
      id,
      type: 'classify',
      modelBaseUrl: chrome.runtime.getURL('assets/models/'),
      modelId: MODEL_ID,
      ...payload
    });
  });
}

async function getActiveTab() {
  const tabs = await chrome.tabs.query({ active: true, currentWindow: true });
  return tabs[0];
}

async function analyzeText() {
  const text = els.input.value.trim();
  if (!text) {
    renderError(new Error('Paste text before running analysis.'));
    return;
  }

  setBusy(true);
  resetProgress('Starting worker');
  startTimer();

  try {
    const result = await classifyPayload({ text });
    stopTimer(result.timings?.totalMs);
    updateProgress({
      stage: 'complete',
      processed: result.chunks?.length || 0,
      total: result.chunks?.length || 0,
      elapsedMs: result.timings?.totalMs || 0
    });
    renderTextResult(result);
  } catch (error) {
    stopTimer();
    renderError(error);
  } finally {
    setBusy(false);
  }
}

async function scanPage() {
  setBusy(true);
  resetProgress('Starting page scan');
  startTimer();

  try {
    const tab = await getActiveTab();
    if (!tab?.id) {
      throw new Error('No active tab found.');
    }

    const collectResponse = await chrome.tabs.sendMessage(tab.id, {
      type: 'slop-marker:collect-page'
    });

    if (!collectResponse?.ok) {
      throw new Error(collectResponse?.error || 'Page text collection failed.');
    }

    const collected = collectResponse.result || {};
    if (collected.status !== 'ready') {
      stopTimer(collected.timings?.collectMs);
      updateProgress({
        stage: 'complete',
        processed: 0,
        total: 0,
        elapsedMs: collected.timings?.collectMs || 0
      });
      renderPageResult(collected);
      return;
    }

    updateProgress({
      stage: 'prepared',
      processed: 0,
      total: collected.chunkCount || 0,
      elapsedMs: collected.timings?.collectMs || 0
    });

    const workerResult = await classifyPayload({ chunks: collected.chunks || [] });
    const applyResponse = await chrome.tabs.sendMessage(tab.id, {
      type: 'slop-marker:apply-page-scores',
      scores: workerResult.scores || []
    });

    if (!applyResponse?.ok) {
      throw new Error(applyResponse?.error || 'Page highlighting failed.');
    }

    const result = {
      ...applyResponse.result,
      device: workerResult.device,
      model: workerResult.model,
      timings: {
        collectMs: collected.timings?.collectMs || 0,
        modelLoadMs: workerResult.timings?.modelLoadMs || 0,
        inferenceMs: workerResult.timings?.inferenceMs || 0,
        totalMs: Math.round(performance.now() - activeStartedAt)
      }
    };

    stopTimer(result.timings.totalMs);
    updateProgress({
      stage: 'complete',
      processed: result.chunks || 0,
      total: result.chunks || 0,
      elapsedMs: result.timings?.totalMs || 0
    });
    renderPageResult(result);
  } catch (error) {
    stopTimer();
    renderError(error);
  } finally {
    setBusy(false);
  }
}

async function clearPage() {
  try {
    const tab = await getActiveTab();
    if (tab?.id) {
      await chrome.tabs.sendMessage(tab.id, { type: 'slop-marker:clear-page' });
    }
    resetProgress('Cleared');
    els.result.innerHTML = '';
  } catch (error) {
    renderError(error);
  }
}

chrome.runtime.onMessage.addListener((message) => {
  if (message?.type === 'slop-marker:scan-progress') {
    updateProgress(message);
  }
});

els.analyzeText.addEventListener('click', analyzeText);
els.scanPage.addEventListener('click', scanPage);
els.clearPage.addEventListener('click', clearPage);
resetProgress();
