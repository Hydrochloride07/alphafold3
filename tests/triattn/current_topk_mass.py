"""Measure current-row oracle top-k mass on the frozen triangle attention gate."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
import verify


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--k", nargs="+", type=int, default=[1, 4, 8, 16, 32, 64])
    args = parser.parse_args()
    if min(args.k) < 1:
        parser.error("k must be positive")
    events, _ = verify.discover(verify.DEFAULT_CAPTURE_ROOT, verify.RUNS, verify.DIRECTIONS)
    groups = defaultdict(list)
    worst = {}
    for event in events:
        meta = event.record["metadata"]
        raw = verify.load_event(event)
        bias = verify.decode_bfloat16(raw["bias"])[0]
        for index, i in enumerate(event.indices):
            ids = np.flatnonzero(raw["mask"][index, 0, 0])
            if not ids.size:
                continue
            q, key = [verify.decode_bfloat16(raw[x][index, ids]).astype("d")
                      for x in ("query", "key")]
            for h in range(4):
                logits = (q[:, h] @ key[:, h].T) * meta["scale"]
                logits += bias[h][np.ix_(ids, ids)]
                logits.sort(axis=1)
                probs = np.exp(logits - logits[:, -1:])
                tails = probs.cumsum(axis=1)
                for k in args.k:
                    group = (meta["input_name"], meta["direction"], k, len(ids))
                    loss = (tails[:, -k-1] / tails[:, -1] if k < len(ids)
                            else np.zeros(len(ids)))
                    groups[group].append(loss)
                    j = loss.argmax()
                    if group not in worst or loss[j] > worst[group][0]:
                        worst[group] = (loss[j], i, ids[j], h)
    with args.output.open("w") as f:
        writer = csv.writer(f)
        writer.writerow("input direction k keys rows mean_loss median_loss p99_loss max_loss worst_i worst_j worst_head count_loss_gt_half".split())
        for group, blocks in groups.items():
            loss = np.concatenate(blocks)
            writer.writerow([*group, len(loss), loss.mean(), *np.quantile(loss,[.5,.99]),
                             *worst[group], (loss > .5).sum()])


if __name__ == "__main__":
    main()
