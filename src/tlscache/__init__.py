"""Adaptive reuse table for the ticket cache."""

from __future__ import annotations

import math
import struct

_MAGIC = b"S19Z"
_MIN_BINS = 8
_MAX_BINS = 512


def _bucket(value, bins):
    index = int(float(value) * bins)
    if index < 0:
        return 0
    if index >= bins:
        return bins - 1
    return index


def _logit(rate):
    if rate < 0.004:
        rate = 0.004
    if rate > 0.996:
        rate = 0.996
    return math.log(rate / (1.0 - rate))


def _accuracy_cut(scores, labels):
    pairs = sorted(zip(scores, labels))
    total = len(pairs)
    total_pos = sum(labels)
    total_neg = total - total_pos
    tp, fp, fn, tn = total_pos, total_neg, 0, 0
    best = (tp + tn) / float(total)
    best_cut = pairs[0][0] - 1.0
    for index in range(total):
        if index == 0 or pairs[index][0] != pairs[index - 1][0]:
            value = (tp + tn) / float(total)
            if value > best + 1e-12:
                best = value
                best_cut = pairs[index][0]
        if pairs[index][1]:
            tp -= 1
            fn += 1
        else:
            fp -= 1
            tn += 1
    return best_cut


def fit(samples):
    if not samples:
        raise ValueError("samples are required")
    dim = len(samples[0]["x"])
    bins = len(samples) // 4
    if bins < _MIN_BINS:
        bins = _MIN_BINS
    if bins > _MAX_BINS:
        bins = _MAX_BINS
    positive = [[0] * bins for _ in range(dim)]
    negative = [[0] * bins for _ in range(dim)]
    labels = []
    for item in samples:
        features = [float(value) for value in item["x"]]
        if len(features) != dim:
            raise ValueError("sample dimension mismatch")
        label = 1 if int(item["y"]) else 0
        labels.append(label)
        for index, value in enumerate(features):
            bucket = _bucket(value, bins)
            if label:
                positive[index][bucket] += 1
            else:
                negative[index][bucket] += 1
    table = []
    for index in range(dim):
        row = []
        for bucket in range(bins):
            hits = positive[index][bucket]
            seen = hits + negative[index][bucket]
            row.append(int(round(255.0 * (hits + 1.0) / (seen + 2.0))))
        table.append(row)
    scores = []
    for item in samples:
        total = 0.0
        for index, value in enumerate(item["x"]):
            total += _logit(table[index][_bucket(value, bins)] / 255.0)
        scores.append(total / dim)
    return {"table": table, "dim": dim, "bins": bins, "cut": _accuracy_cut(scores, labels)}


def score(model, queries):
    table = model["table"]
    dim = model["dim"]
    bins = model["bins"]
    cut = model["cut"]
    out = []
    for query in queries:
        features = [float(value) for value in query]
        if len(features) != dim:
            raise ValueError("query dimension mismatch")
        total = 0.0
        for index, value in enumerate(features):
            total += _logit(table[index][_bucket(value, bins)] / 255.0)
        out.append(1 if total / dim >= cut else 0)
    return out


def serialize(model):
    table = model["table"]
    dim = model["dim"]
    bins = model["bins"]
    header = _MAGIC + struct.pack("<BHh", dim, bins, int(round(model["cut"] * 256.0)))
    body = bytes(value for row in table for value in row)
    return header + body


def deserialize(data):
    if len(data) < 9 or data[:4] != _MAGIC:
        raise ValueError("bad payload header")
    dim, bins, raw = struct.unpack("<BHh", data[4:9])
    if dim == 0 or bins < _MIN_BINS:
        raise ValueError("bad payload shape")
    if len(data) != 9 + dim * bins:
        raise ValueError("bad payload length")
    table = []
    for index in range(dim):
        start = 9 + index * bins
        table.append(list(data[start:start + bins]))
    return {"table": table, "dim": dim, "bins": bins, "cut": raw / 256.0}
