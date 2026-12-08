"""Diarization error rate (DER), frame based.

DER = (missed speech + false alarm + speaker confusion) / total reference speech.
Overlapping speech counts (each reference speaker in a frame is one unit). Hypothesis
speakers are mapped to reference speakers with the mapping that maximises agreement
(Hungarian / exhaustive search), as in the standard NIST definition. A ``collar``
(seconds) around every reference boundary can be excluded from scoring.
"""

from __future__ import annotations

from itertools import permutations

import numpy as np

from asrserve.diarization.turns import Turn


def _matrix(turns: list[Turn], speakers: list[str], n: int, step: float) -> np.ndarray:
    m = np.zeros((len(speakers), n), dtype=bool)
    idx = {s: i for i, s in enumerate(speakers)}
    for t in turns:
        a, b = round(t.start / step), round(t.end / step)
        m[idx[t.speaker], max(a, 0) : min(b, n)] = True
    return m


def _best_mapping(overlap: np.ndarray) -> list[tuple[int, int]]:
    r, h = overlap.shape
    if r == 0 or h == 0:
        return []
    try:
        from scipy.optimize import linear_sum_assignment

        rows, cols = linear_sum_assignment(-overlap)
        return list(zip(rows.tolist(), cols.tolist(), strict=True))
    except ImportError:
        pass
    if min(r, h) <= 7 and max(r, h) <= 9:
        best, best_score = [], -np.inf
        if h >= r:
            for perm in permutations(range(h), r):
                s = sum(overlap[i, j] for i, j in enumerate(perm))
                if s > best_score:
                    best, best_score = list(enumerate(perm)), s
        else:
            for perm in permutations(range(r), h):
                s = sum(overlap[i, j] for j, i in enumerate(perm))
                if s > best_score:
                    best, best_score = [(i, j) for j, i in enumerate(perm)], s
        return best
    pairs, used_r, used_h = [], set(), set()  # greedy fallback for many speakers
    for flat in np.argsort(-overlap, axis=None):
        i, j = divmod(int(flat), h)
        if i not in used_r and j not in used_h:
            pairs.append((i, j)); used_r.add(i); used_h.add(j)
    return pairs


def der(
    reference: list[Turn],
    hypothesis: list[Turn],
    *,
    collar: float = 0.0,
    step: float = 0.01,
    uem: tuple[float, float] | None = None,
) -> dict[str, float]:
    """``uem``: (start, end) of the scored region; everything outside it is ignored."""
    end = max([t.end for t in reference] + [t.end for t in hypothesis] + [0.0])
    n = int(np.ceil(end / step)) + 1
    ref_spk = sorted({t.speaker for t in reference})
    hyp_spk = sorted({t.speaker for t in hypothesis})
    R = _matrix(reference, ref_spk, n, step)
    H = _matrix(hypothesis, hyp_spk, n, step)
    scored = np.ones(n, dtype=bool)
    if uem is not None:
        scored[: max(round(uem[0] / step), 0)] = False
        scored[round(uem[1] / step) :] = False
    if collar > 0:
        c = round(collar / step)
        for t in reference:
            for b in (round(t.start / step), round(t.end / step)):
                scored[max(b - c, 0) : min(b + c, n)] = False
    R, H = R[:, scored], H[:, scored]
    n_ref = R.sum(axis=0)
    n_hyp = H.sum(axis=0)
    total = float(n_ref.sum())
    overlap = (R[:, None, :] & H[None, :, :]).sum(axis=2).astype(float) if ref_spk and hyp_spk else np.zeros((len(ref_spk), len(hyp_spk)))
    mapping = _best_mapping(overlap)
    correct = np.zeros(R.shape[1])
    for i, j in mapping:
        correct += R[i] & H[j]
    miss = float(np.maximum(n_ref - n_hyp, 0).sum())
    fa = float(np.maximum(n_hyp - n_ref, 0).sum())
    conf = float((np.minimum(n_ref, n_hyp) - correct).sum())
    if total == 0:
        return {"der": 0.0 if fa == 0 else 1.0, "miss": 0.0, "false_alarm": fa * step, "confusion": 0.0, "speech": 0.0}
    return {
        "der": (miss + fa + conf) / total,
        "miss": miss / total,
        "false_alarm": fa / total,
        "confusion": conf / total,
        "speech": total * step,
    }


def cpwer(reference: dict[str, str], hypothesis: dict[str, str]) -> dict[str, float]:
    """Concatenated minimum-permutation WER (CHiME-6 / meeting transcription metric).

    Each speaker's words are concatenated in time order; hypothesis speakers are mapped
    one-to-one to reference speakers by the mapping with the fewest word errors. Missing
    or extra speakers are matched with an empty transcript, so wrong speaker counts and
    words attributed to the wrong person both cost errors.
    """
    from asrserve.bench.metrics import edit_counts, words

    refs = list(reference)
    hyps = list(hypothesis)
    n = max(len(refs), len(hyps))
    refs += [None] * (n - len(refs))
    hyps += [None] * (n - len(hyps))
    cost = np.zeros((n, n))
    for i, r in enumerate(refs):
        for j, h in enumerate(hyps):
            rt = reference.get(r, "") if r else ""
            ht = hypothesis.get(h, "") if h else ""
            cost[i, j] = edit_counts(rt, ht)[0] if rt else len(words(ht))
    pairs = _best_mapping(-cost)
    errors = float(sum(cost[i, j] for i, j in pairs))
    total = sum(len(words(t)) for t in reference.values())
    return {"cpwer": errors / total if total else 0.0, "errors": errors, "ref_words": float(total)}
