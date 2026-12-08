"""Public acceptance tests for sec19-tlscache-reuse-memory."""

from __future__ import annotations

import random

from tlscache import deserialize, fit, score, serialize

QUALITY_MIN = 0.76
SIZE_MAX = 160

FEATURES = 6
POS_RATE = 0.45
SHIFT = 0.34


def _row(rng, label):
    row = []
    for _ in range(FEATURES):
        base = rng.random()
        row.append(base * (1.0 - SHIFT) + SHIFT * label)
    return row


def _labelled(rng, noise, pos_rate):
    truth = 1 if rng.random() < pos_rate else 0
    row = _row(rng, truth)
    label = truth
    if rng.random() < noise:
        label = 1 - label
    return row, label


def make_workload(seed, count=240, probes=240, noise=0.06, pos_rate=POS_RATE, shuffle=False):
    rng = random.Random(seed)
    samples = []
    for _ in range(count):
        row, label = _labelled(rng, noise, pos_rate)
        samples.append({"x": row, "y": label})
    queries = []
    truth = []
    for _ in range(probes):
        row, label = _labelled(rng, noise, pos_rate)
        queries.append(row)
        truth.append(label)
    if shuffle:
        rng.shuffle(samples)
        order = list(range(probes))
        rng.shuffle(order)
        queries = [queries[index] for index in order]
        truth = [truth[index] for index in order]
    return {"samples": samples, "queries": queries, "truth": truth}


def quality_of(preds, truth):
    tp = fp = fn = tn = 0
    for pred, actual in zip(preds, truth):
        hit = int(pred) == 1
        real = int(actual) == 1
        if hit and real:
            tp += 1
        elif hit:
            fp += 1
        elif real:
            fn += 1
        else:
            tn += 1
    sensitivity = tp / (tp + fn) if tp + fn else 0.0
    specificity = tn / (tn + fp) if tn + fp else 0.0
    return 0.5 * (sensitivity + specificity)


def check_output(preds, queries):
    assert len(preds) == len(queries)
    for pred in preds:
        assert 0.0 <= float(pred) <= 1.0


def measure(seed, **options):
    workload = make_workload(seed, **options)
    model = fit(workload["samples"])
    payload = serialize(model)
    restored = deserialize(payload)
    preds = score(restored, workload["queries"])
    check_output(preds, workload["queries"])
    return quality_of(preds, workload["truth"]), len(payload), payload, restored, workload


def assert_balanced(seed, **options):
    quality, size, _, _, _ = measure(seed, **options)
    assert quality >= QUALITY_MIN, "quality %.4f below %s" % (quality, QUALITY_MIN)
    assert size <= SIZE_MAX, "size %s above %s" % (size, SIZE_MAX)


def test_small_scale_correctness():
    assert_balanced(seed=101, count=240, probes=240)


def test_repeatable_output():
    first = measure(seed=202, count=260, probes=200)
    second = measure(seed=202, count=260, probes=200)
    assert first[0] == second[0]
    assert first[1] == second[1]
    assert first[2] == second[2]
    assert_balanced(seed=202, count=260, probes=200)


def test_boundary_sample_count():
    assert_balanced(seed=303, count=180, probes=160)


def test_tradeoff_under_load():
    assert_balanced(seed=404, count=560, probes=320)


def test_roundtrip_preserves_scores():
    workload = make_workload(seed=505, count=300, probes=220)
    model = fit(workload["samples"])
    payload = serialize(model)
    first = score(deserialize(payload), workload["queries"])
    second = score(deserialize(payload), workload["queries"])
    assert first == second
    check_output(first, workload["queries"])
    quality = quality_of(first, workload["truth"])
    assert quality >= QUALITY_MIN
    assert len(payload) <= SIZE_MAX
