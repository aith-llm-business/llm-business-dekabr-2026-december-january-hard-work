"""Фиксированные входные эмбеддинги для воспроизводимой оценки поиска."""

import hashlib
import json
import platform
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path

import numpy as np


MODEL_REVISION = "Xenova/multilingual-e5-small@761b726dd34fb83930e26aab4e9ac3899aa1fa78"
MODEL_SHA256 = {
    "tokenizer.json": "0b44a9d7b51c3c62626640cda0e2c2f70fdacdc25bbbd68038369d14ebdf4c39",
    "onnx/model_quantized.onnx": "f80102d3f2a1229f387d3c81909990d8945513e347b0eab049f7de3c6f98c193",
}


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@dataclass(frozen=True)
class EmbeddingInputs:
    documents: list[str]
    calibration: list[str]
    test: list[str]

    def fingerprint(self) -> str:
        data = json.dumps(vars(self), ensure_ascii=False, separators=(",", ":"), sort_keys=True)
        return hashlib.sha256(data.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class Embeddings:
    documents: list[list[float]]
    calibration: list[list[float]]
    test: list[list[float]]
    metadata: dict


def from_model(model_dir: Path, inputs: EmbeddingInputs) -> Embeddings:
    from context_search.encoder import E5Encoder

    for filename, expected in MODEL_SHA256.items():
        if sha256(model_dir / filename) != expected:
            raise ValueError(f"{filename}: SHA-256 не соответствует модели {MODEL_REVISION}.")
    encoder = E5Encoder(model_dir)
    return Embeddings(
        documents=encoder.passages(inputs.documents),
        calibration=encoder.queries(inputs.calibration),
        test=encoder.queries(inputs.test),
        metadata={
            "model": MODEL_REVISION,
            "model_sha256": MODEL_SHA256,
            "inputs_sha256": inputs.fingerprint(),
            "created_with": {
                "system": platform.system(),
                "machine": platform.machine(),
                "python": platform.python_version(),
                "numpy": version("numpy"),
                "onnxruntime": version("onnxruntime"),
                "tokenizers": version("tokenizers"),
            },
        },
    )


def save(path: Path, embeddings: Embeddings) -> None:
    np.savez_compressed(
        path,
        documents=np.asarray(embeddings.documents, dtype="<f8"),
        calibration=np.asarray(embeddings.calibration, dtype="<f8"),
        test=np.asarray(embeddings.test, dtype="<f8"),
        metadata=np.asarray(json.dumps(embeddings.metadata, ensure_ascii=False, sort_keys=True)),
    )


def load(path: Path, inputs: EmbeddingInputs) -> Embeddings:
    with np.load(path, allow_pickle=False) as archive:
        metadata = json.loads(archive["metadata"].item())
        if metadata["inputs_sha256"] != inputs.fingerprint() or metadata["model_sha256"] != MODEL_SHA256:
            raise ValueError("Эмбеддинги не соответствуют текущим текстам или ревизии модели.")
        values = {}
        for name, texts in vars(inputs).items():
            vectors = archive[name]
            if vectors.shape != (len(texts), 384) or not np.isfinite(vectors).all():
                raise ValueError(f"Некорректные векторы для {name}.")
            values[name] = vectors.tolist()
    return Embeddings(**values, metadata=metadata)
