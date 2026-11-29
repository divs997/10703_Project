"""Conditional code statistics using generated actions, excluding the start token."""
from collections import Counter
from itertools import combinations

import numpy as np


def code_statistics(codes, windows):
    row = {}
    for i, branch in enumerate(('upper', 'lower')):
        counts = Counter(map(int, codes[:, i]))
        probabilities = np.array(list(counts.values())) / len(codes)
        row[f'{branch}_empirical_entropy'] = float(-(probabilities * np.log(probabilities)).sum())
        row[f'{branch}_code_counts'] = dict(counts)
        row[f'{branch}_unique_codes'] = len(counts)

    row['adjacent_repeat_fraction'] = float(np.all(codes[1:] == codes[:-1], axis=1).mean())
    for width in windows:
        grams = [codes[i:i+width].tobytes() for i in range(len(codes) - width + 1)]
        row[f'repeated_{width}gram_fraction'] = 1 - len(set(grams)) / len(grams)
    return row


def condition_statistics(rows):
    hashes = Counter(row['code_sha256'] for row in rows)
    duplicate_pairs = sum(count * (count - 1) // 2 for count in hashes.values())
    distances = [np.linalg.norm(np.asarray(a['speed_signature']) - b['speed_signature'])
                 for a, b in combinations(rows, 2)]
    result = dict(draws=len(rows), duplicate_pairs=duplicate_pairs,
                  total_pairs=len(distances), unique_sequences=len(hashes),
                  speed_signature_distance=float(np.mean(distances)))
    for branch in ('upper', 'lower'):
        counts = Counter()
        for row in rows:
            counts.update(row[f'{branch}_code_counts'])
        result[f'{branch}_condition_unique_codes'] = len(counts)
        result[f'{branch}_condition_code_counts'] = dict(counts)
    return result
