"""Run against a local mock service:
    cargo run --release -p encoder-server --no-default-features
    python3 clients/python/examples/basic.py
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from text_encoder_client import EmbeddingClient  # noqa: E402

client = EmbeddingClient(
    os.environ.get("ENCODER_URL", "http://127.0.0.1:8790"),
    redis_host=os.environ.get("REDIS_HOST") or None,
    auth_token=os.environ.get("AUTH_TOKEN") or None,
)
print("health:", client.health())
prompt = "a red fox in a green meadow at dawn"
print("prefetch:", client.prefetch(prompt))
emb = client.get(prompt, pad_to=512)
print(f"embedding {emb.shape} source={emb.source}")
emb = client.get(prompt, pad_to=512)
print(f"second fetch source={emb.source}")
print("metrics:", client.metrics())
