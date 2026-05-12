const CHUNK_SIZE = 400;
const CHUNK_OVERLAP = 50;
const SCORE_THRESHOLD = 0.65;
const IGNORED_TAGS = new Set(['SCRIPT', 'STYLE', 'NOSCRIPT', 'TEXTAREA', 'INPUT']);

let activeMarks = [];

function isVisibleElement(element) {
  if (!element || element.nodeType !== Node.ELEMENT_NODE) {
    return true;
  }

  if (IGNORED_TAGS.has(element.tagName)) {
    return false;
  }

  if (element.closest('mark[data-slop-marker="true"]')) {
    return false;
  }

  const style = window.getComputedStyle(element);
  return (
    style.display !== 'none' &&
    style.visibility !== 'hidden' &&
    style.opacity !== '0' &&
    element.getAttribute('aria-hidden') !== 'true' &&
    !element.hidden
  );
}

function shouldIncludeTextNode(node) {
  if (!node.nodeValue || !node.nodeValue.trim()) {
    return false;
  }

  let parent = node.parentElement;
  while (parent) {
    if (!isVisibleElement(parent)) {
      return false;
    }
    parent = parent.parentElement;
  }

  return true;
}

function collectTextNodes(root = document.body) {
  const walker = document.createTreeWalker(
    root,
    NodeFilter.SHOW_TEXT,
    {
      acceptNode(node) {
        return shouldIncludeTextNode(node)
          ? NodeFilter.FILTER_ACCEPT
          : NodeFilter.FILTER_REJECT;
      }
    }
  );

  const mappings = [];
  const parts = [];
  let cursor = 0;
  let node;

  while ((node = walker.nextNode())) {
    const text = node.nodeValue;
    const start = cursor;
    const end = start + text.length;
    mappings.push({ node, start, end, text });
    parts.push(text);
    cursor = end;
  }

  return { text: parts.join(''), mappings };
}

function splitText(text, chunkSize = CHUNK_SIZE, overlap = CHUNK_OVERLAP) {
  const chunks = [];
  const separators = ['\n\n', '\n', '. ', ' ', ''];
  const step = Math.max(1, chunkSize - overlap);

  function bestBoundary(start, hardEnd) {
    if (hardEnd >= text.length) {
      return text.length;
    }

    for (const separator of separators) {
      if (!separator) {
        return hardEnd;
      }

      const index = text.lastIndexOf(separator, hardEnd);
      if (index > start + Math.floor(chunkSize * 0.5)) {
        return index + separator.length;
      }
    }

    return hardEnd;
  }

  for (let start = 0; start < text.length;) {
    const hardEnd = Math.min(text.length, start + chunkSize);
    const end = bestBoundary(start, hardEnd);
    const value = text.slice(start, end).trim();

    if (value) {
      const leadingWhitespace = text.slice(start, end).search(/\S/);
      const adjustedStart = leadingWhitespace === -1 ? start : start + leadingWhitespace;
      chunks.push({
        id: chunks.length,
        text: value,
        start: adjustedStart,
        end
      });
    }

    if (hardEnd >= text.length) {
      break;
    }

    start = Math.max(start + 1, end - overlap);
  }

  return chunks;
}

function maxPoolScores(length, chunks, scores) {
  const certainty = new Float32Array(length);

  for (let i = 0; i < chunks.length; i += 1) {
    const score = Number(scores[i] || 0);
    const chunk = chunks[i];
    const start = Math.max(0, chunk.start);
    const end = Math.min(length, chunk.end);

    for (let index = start; index < end; index += 1) {
      if (score > certainty[index]) {
        certainty[index] = score;
      }
    }
  }

  return certainty;
}

function scoreAtRange(scores, start, end) {
  let max = 0;
  for (let index = start; index < end; index += 1) {
    if (scores[index] > max) {
      max = scores[index];
    }
  }
  return max;
}

function contiguousFlaggedSegments(scores, globalStart, globalEnd, threshold = SCORE_THRESHOLD) {
  const segments = [];
  let segmentStart = null;

  for (let globalIndex = globalStart; globalIndex < globalEnd; globalIndex += 1) {
    if (scores[globalIndex] >= threshold) {
      if (segmentStart === null) {
        segmentStart = globalIndex;
      }
    } else if (segmentStart !== null) {
      segments.push({
        start: segmentStart,
        end: globalIndex,
        score: scoreAtRange(scores, segmentStart, globalIndex)
      });
      segmentStart = null;
    }
  }

  if (segmentStart !== null) {
    segments.push({
      start: segmentStart,
      end: globalEnd,
      score: scoreAtRange(scores, segmentStart, globalEnd)
    });
  }

  return segments;
}

function clearMarks() {
  for (const mark of activeMarks) {
    const parent = mark.parentNode;
    if (!parent) {
      continue;
    }

    while (mark.firstChild) {
      parent.insertBefore(mark.firstChild, mark);
    }
    parent.removeChild(mark);
    parent.normalize();
  }
  activeMarks = [];
}

function highlightText(mappings, certaintyScores) {
  clearMarks();

  for (const mapping of mappings) {
    if (!mapping.node.isConnected) {
      continue;
    }

    const segments = contiguousFlaggedSegments(
      certaintyScores,
      mapping.start,
      mapping.end,
      SCORE_THRESHOLD
    ).reverse();

    for (const segment of segments) {
      const localStart = segment.start - mapping.start;
      const localEnd = segment.end - mapping.start;

      if (localEnd <= localStart || localEnd > mapping.node.nodeValue.length) {
        continue;
      }

      const range = document.createRange();
      range.setStart(mapping.node, localStart);
      range.setEnd(mapping.node, localEnd);

      const mark = document.createElement('mark');
      mark.dataset.slopMarker = 'true';
      mark.style.backgroundColor = `rgba(255, 0, 0, ${Math.min(0.9, Math.max(0.15, segment.score)).toFixed(3)})`;
      mark.style.color = 'inherit';
      mark.title = `AI certainty: ${(segment.score * 100).toFixed(1)}%`;

      mark.appendChild(range.extractContents());
      range.insertNode(mark);
      activeMarks.push(mark);
    }
  }
}

function runInference(chunks) {
  return new Promise((resolve, reject) => {
    const worker = new Worker(chrome.runtime.getURL('worker.bundle.js'));
    const requestId = crypto.randomUUID();

    worker.onmessage = (event) => {
      const { id, type, scores, error } = event.data || {};
      if (id !== requestId) {
        return;
      }

      worker.terminate();

      if (type === 'error') {
        reject(new Error(error || 'Worker inference failed'));
      } else {
        resolve(scores);
      }
    };

    worker.onerror = (event) => {
      worker.terminate();
      reject(new Error(event.message || 'Worker runtime error'));
    };

    worker.postMessage({
      id: requestId,
      type: 'classify',
      modelBaseUrl: chrome.runtime.getURL('assets/models/'),
      modelId: 'minilm-ai-detector',
      chunks
    });
  });
}

async function scanPage() {
  const { text, mappings } = collectTextNodes();
  if (!text.trim()) {
    return;
  }

  const chunks = splitText(text);
  if (!chunks.length) {
    return;
  }

  const scores = await runInference(chunks);
  const certaintyScores = maxPoolScores(text.length, chunks, scores);
  highlightText(mappings, certaintyScores);
}

scanPage().catch((error) => {
  console.warn('[Slop Marker] scan failed:', error);
});
