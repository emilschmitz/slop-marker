# MiniLM AI Detector Model Assets

Place the exported Transformers.js-compatible model files here before building:

```text
public/assets/models/minilm-ai-detector/
  config.json
  tokenizer.json
  tokenizer_config.json
  special_tokens_map.json
  onnx/
    model_quantized.onnx
```

The extension worker loads this directory via `chrome.runtime.getURL(...)` and
expects the positive AI label to be discoverable from `config.json` label names
or from the highest positive-class score returned by the classifier.
