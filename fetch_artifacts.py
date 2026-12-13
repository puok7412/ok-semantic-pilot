"""Fetch immutable public ONNX/tokenizer artifacts during the Render test build."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
from urllib.request import Request, urlopen


REPO = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
REVISION = "e8f8c211226b894fcb81acc59f3b34ba3efd5f42"
FILES = {
    "model.onnx": "onnx/model_quint8_avx2.onnx",
    "tokenizer.json": "tokenizer.json",
}


EXPECTED_SHA256 = {
    "model.onnx": "98a01d88b7de996cdea58c32ca71208c09968d143798814b2ea09d3439dc334f",
    "tokenizer.json": "2c3387be76557bd40970cec13153b3bbf80407865484b209e655e5e4729076b8",
}


def fetch(url: str, destination: Path, expected_sha256: str) -> None:
    request = Request(url, headers={"User-Agent": "bot-campaign-isolated-acceptance/1"})
    digest = hashlib.sha256()
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".part")
    try:
        with urlopen(request, timeout=60) as response, temporary.open("wb") as output:
            while True:
                block = response.read(1024 * 1024)
                if not block:
                    break
                digest.update(block)
                output.write(block)
        if temporary.stat().st_size < 1024:
            raise RuntimeError(f"Downloaded artifact is unexpectedly small: {destination.name}")
        if digest.hexdigest() != expected_sha256:
            raise RuntimeError(f"Artifact SHA256 mismatch: {destination.name}")
        temporary.replace(destination)
        print(f"ARTIFACT name={destination.name} bytes={destination.stat().st_size} sha256={digest.hexdigest()}", flush=True)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


def main() -> None:
    model_dir = Path(os.environ.get("MODEL_DIR", "/opt/model"))
    for name, relative_path in FILES.items():
        url = f"https://huggingface.co/{REPO}/resolve/{REVISION}/{relative_path}"
        fetch(url, model_dir / name, EXPECTED_SHA256[name])


if __name__ == "__main__":
    main()
