from dataclasses import dataclass
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data" / "fineweb_edu_full"
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
SHARDS_DIR = ARTIFACTS_DIR / "shards"

BPE_SAMPLE_PATH = ARTIFACTS_DIR / "bpe_sample.txt"
VOCAB_PATH = ARTIFACTS_DIR / "vocab.json"
MERGES_PATH = ARTIFACTS_DIR / "merges.pkl"
HF_TOKENIZER_PATH = ARTIFACTS_DIR / "tokenizer.json"

VOCAB_SIZE = 32_768
SPECIAL_TOKENS = ["<|endoftext|>", "<|im_start|>", "<|im_end|>"]
EOT_TOKEN = "<|endoftext|>"

# GPT-2 / CS336 A1 regex pre-tokenizer pattern (requires `regex` package)
PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""

# Data & shard specs
SEED = 42
BPE_SAMPLE_TARGET_MB = 200
VAL_TARGET_TOKENS = 10_000_000
SHARD_TOKENS = 100_000_000
CONTEXT_LENGTH = 1024


@dataclass
class ModelConfig:
    vocab_size: int = VOCAB_SIZE
    max_seq_len: int = CONTEXT_LENGTH
    num_layers: int = 30
    d_model: int = 576
    num_heads: int = 9
    num_kv_heads: int = 3
    d_ff: int = 1536
    rope_theta: float = 10_000.0
    rms_norm_eps: float = 1e-5
    tie_word_embeddings: bool = True

    @property
    def head_dim(self) -> int:
        assert self.d_model % self.num_heads == 0
        return self.d_model // self.num_heads
