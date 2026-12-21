from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer


class E5Encoder:
    """Локальный multilingual-e5-small в формате ONNX."""

    def __init__(self, model_dir: Path):
        self.tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
        self.tokenizer.enable_padding(pad_id=1, pad_token="<pad>")
        self.tokenizer.enable_truncation(max_length=512)

        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        self.session = ort.InferenceSession(
            str(model_dir / "onnx/model_quantized.onnx"),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        self.input_names = {item.name for item in self.session.get_inputs()}

    def passages(self, texts: list[str]) -> list[list[float]]:
        return self._encode_batches(texts, prefix="passage")

    def query(self, text: str) -> list[float]:
        return self._encode([text], prefix="query")[0]

    def queries(self, texts: list[str]) -> list[list[float]]:
        return self._encode_batches(texts, prefix="query")

    def _encode_batches(self, texts: list[str], prefix: str) -> list[list[float]]:
        embeddings = []
        for offset in range(0, len(texts), 16):
            embeddings.extend(self._encode(texts[offset:offset + 16], prefix))
        return embeddings

    def _encode(self, texts: list[str], prefix: str) -> list[list[float]]:
        tokens = self.tokenizer.encode_batch([f"{prefix}: {text}" for text in texts])
        ids = np.asarray([token.ids for token in tokens], dtype=np.int64)
        mask = np.asarray([token.attention_mask for token in tokens], dtype=np.int64)
        inputs = {"input_ids": ids, "attention_mask": mask}
        if "token_type_ids" in self.input_names:
            inputs["token_type_ids"] = np.zeros_like(ids)

        states = self.session.run(["last_hidden_state"], inputs)[0]
        pooled = (states * mask[:, :, None]).sum(axis=1) / mask.sum(axis=1)[:, None]
        normalized = pooled / np.linalg.norm(pooled, axis=1, keepdims=True)
        return normalized.tolist()
