"""Create the saved embeddings for the evaluation dataset.

Run this only when the dataset text changes. It needs the packages in
requirements-embeddings.txt and downloads the model once. Everything else in
this directory reads the saved file.

    pip install -r semantic_search/requirements-embeddings.txt
    python semantic_search/build_vectors.py
"""

from __future__ import annotations

from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import platform

from strategy_evaluation import DATASET_PATH, VECTORS_PATH


MODEL = "sentence-transformers/all-MiniLM-L6-v2"
REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
WEIGHTS_SHA256 = "53aa51172d142c89d9012cce15ae4d6cc0ca6895895114379cacb4fab128d9db"
FILES = [
    "modules.json",
    "config.json",
    "config_sentence_transformers.json",
    "sentence_bert_config.json",
    "1_Pooling/config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "vocab.txt",
    "model.safetensors",
]
DECIMALS = 6


def main() -> None:
    from huggingface_hub import snapshot_download
    from sentence_transformers import SentenceTransformer

    # Only named files are fetched, so no pickled weights or model code arrive.
    folder = Path(snapshot_download(MODEL, revision=REVISION, allow_patterns=FILES))
    weights = sha256((folder / "model.safetensors").read_bytes()).hexdigest()
    if weights != WEIGHTS_SHA256:
        raise SystemExit("the downloaded weights do not match the pinned hash")

    model = SentenceTransformer(
        str(folder),
        device="cpu",
        trust_remote_code=False,
        local_files_only=True,
        model_kwargs={"use_safetensors": True},
    )
    dataset_bytes = DATASET_PATH.read_bytes()
    dataset = json.loads(dataset_bytes)

    def embed(texts: dict[str, str]) -> dict[str, list[float]]:
        for name, text in texts.items():
            if len(model.tokenizer(text)["input_ids"]) > model.max_seq_length:
                raise SystemExit(f"{name} is longer than the model can read")
        # One text at a time, so padding cannot affect the numbers.
        rows = model.encode(list(texts.values()), batch_size=1, normalize_embeddings=True)
        return {
            name: [round(float(value), DECIMALS) for value in row]
            for name, row in zip(texts, rows, strict=True)
        }

    documents = embed({item["document_id"]: item["text"] for item in dataset["documents"]})
    questions = [*dataset["calibration_cases"], *dataset["cases"]]
    queries = embed({item["case_id"]: item["query_text"] for item in questions})
    details = {
        "name": MODEL,
        "revision": REVISION,
        "license": "Apache-2.0",
        "weights_file": "model.safetensors",
        "weights_sha256": weights,
        "dimensions": len(next(iter(documents.values()))),
        "pooling": "mean",
        "normalized": True,
        "max_tokens": model.max_seq_length,
        "query_or_document_prefix": None,
        "decimals_saved": DECIMALS,
        "batch_size": 1,
        "device": "cpu",
        "dtype": "float32",
        "remote_code": False,
        "python": platform.python_version(),
        "platform": f"{platform.system()} {platform.machine()}",
        "packages": {
            name: version(name)
            for name in (
                "sentence-transformers",
                "transformers",
                "torch",
                "tokenizers",
                "safetensors",
                "huggingface-hub",
                "numpy",
            )
        },
    }

    def rows(vectors: dict[str, list[float]]) -> str:
        return ",\n".join(f"  {json.dumps(name)}: {json.dumps(row)}" for name, row in vectors.items())

    VECTORS_PATH.write_text(
        "{\n"
        f' "dataset_sha256": "{sha256(dataset_bytes).hexdigest()}",\n'
        f' "model": {json.dumps(details, indent=1)},\n'
        f' "documents": {{\n{rows(documents)}\n }},\n'
        f' "queries": {{\n{rows(queries)}\n }}\n'
        "}\n",
        encoding="utf-8",
    )
    print(f"saved {len(documents)} document and {len(queries)} question embeddings")


if __name__ == "__main__":
    main()
