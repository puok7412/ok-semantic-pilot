# Isolated Render semantic/OCR acceptance container

This is a standalone test service. It does not contain or import BOT_CAMPAIGN runtime modules, open a Telegram client, configure a webhook, read secrets, access the production backup group, or send Telegram requests. Its cases are synthetic and include 24 promotion/abuse examples plus 20 normal/warning examples across Arabic, English, Chinese, and Russian, including obfuscated Arabic, coded Chinese, and obfuscated Russian variants. They are newly authored for this harness, not samples from the bot's stored knowledge; their absence from model pretraining cannot be guaranteed.

## Build and run only on Render

1. Put the contents of this `render_semantic_test` directory in a temporary isolated source repository/branch. Do not modify the running bot service or its repository configuration.
2. In Render, create a **new Web Service**, select **Docker**, set Dockerfile Path to `Dockerfile`, and select the Free instance, and disable Auto-Deploy. Use `/health` as its health-check path. Leave all environment variables empty; especially do not set `TOKEN`, `WEBHOOK_SECRET`, `TG_BACKUP_CHAT_ID`, or production URLs.
3. Deploy once. The Docker build downloads the public ONNX and tokenizer files from a pinned model commit, verifies their pinned SHA-256 hashes, and checks Arabic/English Tesseract plus FFmpeg/ffprobe. This build needs outbound access to PyPI and Hugging Face. No paid endpoint is used.
4. The HTTP port is bound before benchmark inference. /health confirms HTTP liveness, not model success. Inspect Render logs for `acceptance_result`. The result includes threshold curves (not an enforcement threshold), per-sample similarity scores, OCR outcomes, FFmpeg/ffprobe smoke result, P50/P95/max embedding latency, cgroup peak/current RAM, process RSS, cgroup CPU usage/quota, and a 500-item local publishing-serialization workload. It makes no network publishing calls.
5. Read the same JSON from the service's `/result` endpoint. Save the logs/report, then **manually suspend or delete only this temporary test service** as soon as measurements are collected. Never connect a production bot token or webhook to it.

## Interpretation

This is a zero-shot sentence-similarity experiment, not a trained moderation classifier and not an integration with the bot. It embeds category descriptions and the independent case set, mean-pools token vectors, L2-normalizes them, compares cosine similarity against abuse and safe prototypes, and reports a threshold sweep with precision, recall, and false-positive rate. It does not delete, restrict, or message anyone. Results must be reviewed before any model is integrated. The concurrent workload runs model inference, two OCR jobs, and synthetic publication serialization in parallel; it does not reproduce Telegram network latency or the full bot's memory footprint. A result within the limit is necessary but not sufficient to prove production fit.

## Pinned model

`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`, repository revision `e8f8c211226b894fcb81acc59f3b34ba3efd5f42`, ONNX file `onnx/model_quint8_avx2.onnx`, with the matching repository `tokenizer.json`. The upstream model is Apache-2.0 and multilingual. The exact downloaded byte sizes and SHA-256 values are logged by the build step.

## Preflight guardrails (reviewed, not cloud-tested)

- This archive is a new copy of the isolated test, not a production package. No BOT_CAMPAIGN runtime files were changed.
- One build and one run are planned. Do not rebuild repeatedly if a failure occurs. If the run is still incomplete after 15 minutes of runtime, capture the logs and suspend the test service; diagnose before authorizing another run.
- The benchmark starts once per process. A Render restart can start it again; manual suspension is required immediately after the result. Do not use an uptime monitor or keep-alive requests.
- Only inspect /result on the temporary service (not the production URL); status complete means the benchmark executed, not that the model is approved for enforcement.
- Artifact hashes are pinned to the publisher's recorded SHA-256 values. Both exact OCR font paths are checked during the build.
- Check actual cgroup memory limit and CPU quota in the result. A standalone run does not establish full-service RAM, latency, or safe operation for 100 groups.
- Do not change any GOparts system, existing Render service, bot credential, or payment setting. Render build, ONNX inference, and execution-resource measurements still require an authorized isolated cloud run.
