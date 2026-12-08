"""Compact reuse policy for the ticket cache.

The previous release shipped a per-feature histogram whose bin count grew with
the training sample count (``n // 4`` up to 512 bins).  At 1,200 samples the
serialized table was ~1.8 KiB against a 160-byte budget.  The cache payload is
read-only and pushed to every node, so its size cannot be trimmed after
release; the format below is therefore a fixed-size quantized linear policy
whose wire length depends only on the feature dimension, never on the sample
count.

Wire format (little-endian)::

    magic   4 bytes  b"S19Z"
    dim     1 byte   unsigned, number of features
    version 1 byte   unsigned, format version (currently 0)
    cut     2 bytes  signed int16, decision cut in quantized score units
    weights dim bytes signed int8, one weight per feature

A query is scored as ``sum(weight[i] * x[i])`` in integer arithmetic and the
reuse decision is positive when the score reaches ``cut``.  Payload size is
``8 + dim`` bytes (14 bytes for the standard 6-feature policy), leaving ample
headroom inside the 160-byte budget for large clusters.
"""

from __future__ import annotations

import struct

_MAGIC = b"S19Z"
_MAX_DIM = 255
_WEIGHT_LIMIT = 127


def _balanced_cut(scores, labels):
    """Return the score cut maximizing balanced accuracy.

    Balanced accuracy is the mean of sensitivity and specificity, matching the
    acceptance metric.  Ties resolve to the lowest cut (most permissive
    policy) via strict ``>`` comparisons, keeping the choice deterministic.
    """
    pairs = sorted(zip(scores, labels))
    total = len(pairs)
    total_pos = sum(labels)
    total_neg = total - total_pos
    if total_pos == 0 or total_neg == 0:
        # Single-class training data: constant policy below every score.
        return pairs[0][0] - 1
    # Starting state predicts every sample positive.
    tp, fp, fn, tn = total_pos, total_neg, 0, 0
    best = 0.5
    best_cut = pairs[0][0] - 1
    for index in range(total):
        if index == 0 or pairs[index][0] != pairs[index - 1][0]:
            sensitivity = tp / total_pos
            specificity = tn / total_neg
            value = 0.5 * (sensitivity + specificity)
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
    """Fit the fixed-size reuse policy from labelled samples."""
    if not samples:
        raise ValueError("samples are required")
    dim = len(samples[0]["x"])
    if not 1 <= dim <= _MAX_DIM:
        raise ValueError("unsupported feature dimension")
    pos_sum = [0.0] * dim
    neg_sum = [0.0] * dim
    n_pos = n_neg = 0
    labels = []
    rows = []
    for item in samples:
        features = [float(value) for value in item["x"]]
        if len(features) != dim:
            raise ValueError("sample dimension mismatch")
        label = 1 if int(item["y"]) else 0
        labels.append(label)
        rows.append(features)
        if label:
            n_pos += 1
            for index, value in enumerate(features):
                pos_sum[index] += value
        else:
            n_neg += 1
            for index, value in enumerate(features):
                neg_sum[index] += value

    if n_pos == 0 or n_neg == 0:
        # Degenerate single-class training data cannot support a discriminating
        # cut.  Emit a constant-positive policy: unit weights keep the payload
        # valid and the cut sits below every achievable score (each feature is
        # in [0, 1], so scores are >= -127 * dim).
        weights = [1] * dim
        cut = -_WEIGHT_LIMIT - 1
    else:
        # Mean difference per feature: positive samples are shifted up on
        # every informative feature, so the difference vector points along
        # the class separation direction.
        raw = [
            pos_sum[index] / n_pos - neg_sum[index] / n_neg
            for index in range(dim)
        ]
        largest = max(abs(value) for value in raw)
        if largest == 0.0:
            weights = [1] * dim
        else:
            scale = _WEIGHT_LIMIT / largest
            weights = [
                max(-_WEIGHT_LIMIT, min(_WEIGHT_LIMIT,
                                        int(round(value * scale))))
                for value in raw
            ]
            if not any(weights):
                weights = [1] * dim
        # Score the training rows in the exact integer arithmetic used at
        # runtime, so the fitted cut agrees with deployed predictions after
        # serialization round-trips.
        scores = [
            sum(weights[index] * value for index, value in enumerate(row))
            for row in rows
        ]
        cut = _balanced_cut(scores, labels)
        cut = max(-32768, min(32767, int(round(cut))))
    return {"dim": dim, "weights": weights, "cut": cut}


def score(model, queries):
    """Return a 0/1 reuse decision per query."""
    weights = model["weights"]
    dim = model["dim"]
    cut = model["cut"]
    out = []
    for query in queries:
        features = [float(value) for value in query]
        if len(features) != dim:
            raise ValueError("query dimension mismatch")
        total = sum(
            weights[index] * value for index, value in enumerate(features)
        )
        out.append(1 if total >= cut else 0)
    return out


def serialize(model):
    """Pack the policy into its fixed-size binary payload."""
    dim = model["dim"]
    weights = model["weights"]
    if dim != len(weights) or not 1 <= dim <= _MAX_DIM:
        raise ValueError("bad model shape")
    header = _MAGIC + struct.pack("<Bbh", dim, 0, int(model["cut"]))
    body = bytes(value & 0xFF for value in weights)
    return header + body


def deserialize(data):
    """Parse a payload produced by :func:`serialize`."""
    if len(data) < 8 or data[:4] != _MAGIC:
        raise ValueError("bad payload header")
    dim, version, cut = struct.unpack("<Bbh", data[4:8])
    if version != 0:
        raise ValueError("unsupported payload version")
    if dim == 0 or len(data) != 8 + dim:
        raise ValueError("bad payload length")
    weights = [
        value - 256 if value > _WEIGHT_LIMIT else value
        for value in data[8:8 + dim]
    ]
    return {"dim": dim, "weights": weights, "cut": cut}
