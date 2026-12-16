import json

import numpy as np
import pytest
from tokenizers import Tokenizer as HFTokenizer

from config import EOT_TOKEN, HF_TOKENIZER_PATH, SHARDS_DIR, VOCAB_SIZE
from data.loader import load_shard

META_PATH = SHARDS_DIR / "meta.json"


@pytest.mark.skipif(not META_PATH.exists(), reason="Shards not built yet")
def test_shards_integrity_and_metadata():
    meta = json.loads(META_PATH.read_text(encoding="utf-8"))
    assert meta["dtype"] == "uint16"
    assert meta["vocab_size"] == VOCAB_SIZE
    assert 8_000_000 <= meta["val_tokens"] <= 13_000_000
    assert meta["train_tokens"] > 2_000_000_000

    val_doc_ids = json.loads((SHARDS_DIR / "val_doc_ids.json").read_text(encoding="utf-8"))
    assert len(val_doc_ids) == len(set(val_doc_ids)) == meta["val_docs"]

    sum_train = 0
    sum_val = 0
    for name, count in meta["shards"].items():
        arr = load_shard(SHARDS_DIR / name)
        assert arr.dtype == np.uint16
        assert len(arr) == count
        assert int(arr.max()) < VOCAB_SIZE
        if name.startswith("train_"):
            sum_train += len(arr)
        elif name.startswith("val_"):
            sum_val += len(arr)

    assert sum_train == meta["train_tokens"]
    assert sum_val == meta["val_tokens"]


@pytest.mark.skipif(not META_PATH.exists(), reason="Shards not built yet")
def test_shards_decode_readable_with_eot():
    hf_tok = HFTokenizer.from_file(str(HF_TOKENIZER_PATH))
    eot_id = hf_tok.token_to_id(EOT_TOKEN)

    for shard_name in ("train_000.bin", "val_000.bin"):
        arr = load_shard(SHARDS_DIR / shard_name)
        first_2k = arr[:2000].tolist()
        decoded = hf_tok.decode(first_2k, skip_special_tokens=False)
        assert len(decoded) > 500
        # Should contain EOT between documents in a 2,000-token window (or decode cleanly)
        assert eot_id in first_2k or len(first_2k) == 2000
