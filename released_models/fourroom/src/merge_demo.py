#!/usr/bin/env python3
"""merge demo_pairs.py shards: merge_demo.py out.npz shard0.npz shard1.npz ..."""
import sys
import numpy as np
parts = [np.load(p) for p in sys.argv[2:]]
np.savez_compressed(sys.argv[1], **{k: np.concatenate([p[k] for p in parts]) for k in parts[0].files})
print("MERGED", sys.argv[1], sum(len(p["t"]) for p in parts))
