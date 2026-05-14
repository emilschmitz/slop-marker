import { env, pipeline } from '@huggingface/transformers';

const BATCH_SIZE = 50;
const CHUNK_SIZE = 400;
const CHUNK_OVERLAP = 50;
const UNTRAINED_MODEL_ID = 'untrained-ai-detector';
let classifierPromise;
let untrainedModelPromise;
let activeDevice = 'webgpu';

function configureRuntime(modelBaseUrl) {
  env.allowLocalModels = true;
  env.allowRemoteModels = false;
  env.localModelPath = modelBaseUrl;
  env.useBrowserCache = false;
}

async function createClassifier(modelId, device) {
  return pipeline('text-classification', modelId, {
    device,
    dtype: 'q8',
    local_files_only: true,
    model_file_name: 'model'
  });
}

function splitText(text, chunkSize = CHUNK_SIZE, overlap = CHUNK_OVERLAP) {
  const chunks = [];
  const separators = ['\n\n', '\n', '. ', ' ', ''];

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

async function getClassifier(modelId, modelBaseUrl) {
  configureRuntime(modelBaseUrl);

  if (!classifierPromise) {
    classifierPromise = createClassifier(modelId, 'webgpu').catch(async () => {
      activeDevice = 'wasm';
      return createClassifier(modelId, 'wasm');
    });
  }

  return classifierPromise;
}

function progress(id, stage, detail = {}) {
  self.postMessage({
    id,
    type: 'progress',
    stage,
    ...detail
  });
}

async function getUntrainedModel(modelBaseUrl) {
  if (!untrainedModelPromise) {
    const url = new URL(`${UNTRAINED_MODEL_ID}/model.json`, modelBaseUrl).toString();
    untrainedModelPromise = fetch(url).then((response) => {
      if (!response.ok) {
        throw new Error(`Unable to load untrained model asset: ${response.status}`);
      }

      return response.json();
    });
  }

  return untrainedModelPromise;
}

async function classify({ id, text, chunks, modelId, modelBaseUrl }) {
  const startedAt = performance.now();
  const normalizedChunks = chunks || splitText(String(text || ''));
  progress(id, 'prepared', {
    processed: 0,
    total: normalizedChunks.length,
    elapsedMs: Math.round(performance.now() - startedAt)
  });

  if (modelId === UNTRAINED_MODEL_ID) {
    const modelLoadStartedAt = performance.now();
    const model = await getUntrainedModel(modelBaseUrl);
    const modelLoadMs = performance.now() - modelLoadStartedAt;
    const inferenceStartedAt = performance.now();
    activeDevice = 'untrained';

    progress(id, 'model-loaded', {
      processed: 0,
      total: normalizedChunks.length,
      elapsedMs: Math.round(performance.now() - startedAt),
      model: model.name
    });

    const scores = [];
    for (let start = 0; start < normalizedChunks.length; start += BATCH_SIZE) {
      const batch = normalizedChunks.slice(start, start + BATCH_SIZE);
      for (const chunk of batch) {
        scores.push(untrainedScore(chunk.text, model));
      }

      progress(id, 'classifying', {
        processed: Math.min(start + BATCH_SIZE, normalizedChunks.length),
        total: normalizedChunks.length,
        elapsedMs: Math.round(performance.now() - startedAt)
      });
      await schedulerYield();
    }

    return {
      chunks: normalizedChunks,
      scores,
      device: activeDevice,
      model: model.name,
      timings: {
        totalMs: Math.round(performance.now() - startedAt),
        modelLoadMs: Math.round(modelLoadMs),
        inferenceMs: Math.round(performance.now() - inferenceStartedAt)
      }
    };
  }

  const modelLoadStartedAt = performance.now();
  const classifier = await getClassifier(modelId, modelBaseUrl);
  const modelLoadMs = performance.now() - modelLoadStartedAt;
  const inferenceStartedAt = performance.now();
  const scores = [];

  progress(id, 'model-loaded', {
    processed: 0,
    total: normalizedChunks.length,
    elapsedMs: Math.round(performance.now() - startedAt),
    model: modelId
  });

  for (let start = 0; start < normalizedChunks.length; start += BATCH_SIZE) {
    const batch = normalizedChunks.slice(start, start + BATCH_SIZE);
    const outputs = await classifier(batch.map((chunk) => chunk.text), {
      batch_size: BATCH_SIZE,
      topk: null
    });

    const normalizedOutputs = Array.isArray(outputs) ? outputs : [outputs];
    for (const output of normalizedOutputs) {
      scores.push(scoreFromOutput(output));
    }

    progress(id, 'classifying', {
      processed: Math.min(start + BATCH_SIZE, normalizedChunks.length),
      total: normalizedChunks.length,
      elapsedMs: Math.round(performance.now() - startedAt)
    });
  }

  return {
    chunks: normalizedChunks,
    scores,
    device: activeDevice,
    model: modelId,
    timings: {
      totalMs: Math.round(performance.now() - startedAt),
      modelLoadMs: Math.round(modelLoadMs),
      inferenceMs: Math.round(performance.now() - inferenceStartedAt)
    }
  };
}

function scoreFromOutput(output) {
  const rows = Array.isArray(output) ? output : [output];
  const candidates = Array.isArray(rows[0]) ? rows[0] : rows;

  const aiLabel = candidates.find((candidate) => {
    const label = String(candidate.label || '').toLowerCase();
    return label.includes('ai') || label.includes('generated') || label === 'label_1';
  });

  if (aiLabel) {
    return Number(aiLabel.score || 0);
  }

  return Number(candidates[candidates.length - 1]?.score || 0);
}

function untrainedScore(text, model) {
  let hash = 2166136261;

  for (let index = 0; index < text.length; index += 1) {
    hash ^= text.charCodeAt(index);
    hash = Math.imul(hash, 16777619);
  }

  const normalizedHash = (hash >>> 0) / 0xffffffff;
  const lengthScore = Math.min(1, text.length / 500);
  const punctuationScore = Math.min(1, (text.match(/[.;:!?]/g) || []).length / 12);
  const weights = model.weights || {};
  const score =
    (weights.hash || 0.7) * normalizedHash +
    (weights.length || 0.2) * lengthScore +
    (weights.punctuation || 0.1) * punctuationScore +
    (weights.bias || 0);

  return Math.min(0.99, Math.max(0.01, score));
}

function schedulerYield() {
  if (globalThis.scheduler?.yield) {
    return globalThis.scheduler.yield();
  }

  return new Promise((resolve) => {
    setTimeout(resolve, 0);
  });
}

self.onmessage = async (event) => {
  const { id, type, ...payload } = event.data || {};

  if (type !== 'classify') {
    return;
  }

  try {
    const result = await classify({ id, ...payload });
    self.postMessage({ id, type: 'result', ...result });
  } catch (error) {
    self.postMessage({
      id,
      type: 'error',
      error: error instanceof Error ? error.message : String(error)
    });
  }
};
