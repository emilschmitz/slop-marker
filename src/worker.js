import { env, pipeline } from '@huggingface/transformers';

const BATCH_SIZE = 50;
let classifierPromise;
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

async function classifyChunks({ chunks, modelId, modelBaseUrl }) {
  const classifier = await getClassifier(modelId, modelBaseUrl);
  const scores = [];

  for (let start = 0; start < chunks.length; start += BATCH_SIZE) {
    const batch = chunks.slice(start, start + BATCH_SIZE);
    const outputs = await classifier(batch.map((chunk) => chunk.text), {
      batch_size: BATCH_SIZE,
      topk: null
    });

    const normalizedOutputs = Array.isArray(outputs) ? outputs : [outputs];
    for (const output of normalizedOutputs) {
      scores.push(scoreFromOutput(output));
    }
  }

  return { scores, device: activeDevice };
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

self.onmessage = async (event) => {
  const { id, type, ...payload } = event.data || {};

  if (type !== 'classify') {
    return;
  }

  try {
    const result = await classifyChunks(payload);
    self.postMessage({ id, type: 'result', ...result });
  } catch (error) {
    self.postMessage({
      id,
      type: 'error',
      error: error instanceof Error ? error.message : String(error)
    });
  }
};
