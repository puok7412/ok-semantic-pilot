# Isolated Render semantic/OCR acceptance container

This is a standalone test service. It does not contain or import BOT_CAMPAIGN runtime modules, open a Telegram client, configure a webhook, read secrets, access the production backup group, or send Telegram requests. Its cases are synthetic and include 24 promotion/abuse examples plus 20 normal/warning examples across Arabic, English, Chinese, and Russian, including obfuscated Arabic, coded Chinese, and obfuscated Russian variants. The exact same 44 synthetic cases as the first Render benchmark are reused for a comparable performance rerun; they are not an independent fresh holdout or a production safety validation.

## Build and run only on Render

1. Reuse the existing temporary repository and Render service **ok-semantic-pilot**. Keep the production service and its repository untouched. Upload only the seven archive members to the root of the temporary repository, replacing existing files. Do not upload the ZIP itself.
2. Keep Auto-Deploy Off. Confirm Docker, Free plan, Dockerfile path Dockerfile, health-check path /health, and no environment variables or secret files. Confirm the new commit contains the seven files before resuming or manually deploying. Do not add Telegram tokens, webhook secrets, production URLs, or any environment groups.
3. Select the new commit for a single deployment where available. If a suspended service must be resumed before selecting it, verify which commit is actually deployed and stop if the old build is running; do not confuse its results with this rerun. The Docker build downloads pinned public ONNX/tokenizer artifacts and verifies SHA-256, Tesseract Arabic/English, fonts, and FFmpeg/ffprobe. No paid endpoint is used.
4. Inspect logs for acceptance_result or acceptance_failure. /health reports HTTP liveness only; /result returns HTTP 503 with running/failed status until the benchmark completes, then HTTP 200 and results. Check dynamic_sequence and actual cgroup resource usage. Save the JSON and relevant logs, then suspend only the temporary service immediately.
5. The package does not run a production bot and does not establish production readiness. Do not redeploy automatically, connect Telegram, or change GO or local Docker.

## Optimized rerun after the supplied Render baseline

The owner-provided prior Render result is recorded as a baseline only: OCR/FFmpeg PASS, semantic recall 21/24, two false positives, peak 491 MiB of 512 MiB, and semantic P95 2.11 seconds. This package has not been run on Render yet. The rerun removes tokenizer padding to a fixed 128 tokens, caps only at 96, disables the ONNX CPU arena and memory-pattern cache, and uses allocation-light masked pooling. It explicitly runs short and long inputs to verify dynamic sequence lengths. Output includes a strict `<400 MiB` target field; a local compile is not evidence that this target passed.

The unchanged baseline cases include obfuscated Arabic and cross-language variations plus safe counterexamples. This rerun does not add independent accuracy evidence. Use the same isolated Render procedure above, inspect the new `dynamic_sequence` and `resources.within_memory_target` fields, and compare sample-level errors with the supplied baseline. If the model rejects variable-length inputs or memory remains at/above 400 MiB, do not enable the semantic model in the bot; select and validate a smaller multilingual model in a separate benchmark before considering it.

## Interpretation

This is a zero-shot sentence-similarity experiment, not a trained moderation classifier and not an integration with the bot. Any future bot integration must be optional and review-only: preserve existing rules and accumulated knowledge; a semantic cue must not independently delete or restrict. No integration is present in this archive. It embeds category descriptions and the independent case set, mean-pools token vectors, L2-normalizes them, compares cosine similarity against abuse and safe prototypes, and reports a threshold sweep with precision, recall, and false-positive rate. It does not delete, restrict, or message anyone. The concurrent workload runs model inference, two OCR jobs, and synthetic publication serialization in parallel; it does not reproduce Telegram network latency or the full production bot workload. A result within the limit is necessary but not sufficient to prove production fit.

## Pinned model

`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`, repository revision `e8f8c211226b894fcb81acc59f3b34ba3efd5f42`, ONNX file `onnx/model_quint8_avx2.onnx`, with the matching repository `tokenizer.json`. The upstream model is Apache-2.0 and multilingual. The exact downloaded byte sizes and SHA-256 values are logged by the build step.
