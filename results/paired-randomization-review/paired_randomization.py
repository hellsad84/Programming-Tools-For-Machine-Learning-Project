"""Recompute report statistics from aligned SacreBLEU 2.6.0 evaluation outputs."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from sacrebleu.metrics import BLEU, CHRF

SEEDS = (11, 22, 33)
PRIMARY = [('innov', 'F_h4_dk16', 'F_h1_dk64'), ('abcde', 'A_h4', 'A_h1')]
SECONDARY = [('innov', name, 'base') for name in
             ('F_h1_dk16', 'F_h2_dk16', 'F_h4_dk16', 'F_h1_dk64')]
SECONDARY += [('abcde', name, 'base') for name in ('A_h1', 'A_h4', 'A_h16')]


def holm(raw):
    adjusted = np.empty(len(raw))
    order = np.argsort(raw)
    adjusted[order] = np.minimum(1, np.maximum.accumulate(
        np.asarray(raw)[order] * np.arange(len(raw), 0, -1)))
    return adjusted


def scores(metric, totals):
    # Sum sufficient statistics first, then compute each full corpus score.
    return np.array([metric._compute_score_from_stats(row.tolist()).score
                     for row in totals.reshape(-1, totals.shape[-1])]).reshape(totals.shape[:-1])


def load_stats(directory, config, metric, alignment):
    all_stats = []
    for seed in SEEDS:
        path = directory / f'{config}_s{seed}' / 'eval'
        def lines(name):
            return (path / name).read_text(encoding='utf-8').splitlines()
        ids, ref, pred = map(lines, ('valid.ids.txt', 'valid.ref.de', 'valid.pred.de'))
        m = json.loads((path / 'metrics.json').read_text())
        if not (len(set(ids)) == len(ids) == len(ref) == len(pred) == m['evaluated_pairs'] == 1014
                and m['seed'] == seed and m['steps'] == 3000 and m['beam'] == 4):
            raise ValueError(f'Unexpected evaluation protocol: {path}')
        key = (ids, ref, m['manifest_sha256'])
        if not alignment:
            alignment.append(key)
        if alignment[0] != key:
            raise ValueError(f'Validation IDs, references or manifest differ: {path}')
        stats = np.asarray(metric._extract_corpus_statistics(pred, [ref]), dtype=np.float64)
        direct = metric.corpus_score(pred, [ref]).score
        if abs(scores(metric, stats.sum(axis=0)) - direct) > 1e-8:
            raise ValueError(f'Corpus score reconstruction failed: {path}')
        if isinstance(metric, BLEU) and abs(direct - m['bleu']) > 1e-6:
            raise ValueError(f'BLEU differs from metrics.json: {path}')
        all_stats.append(stats)
    return np.stack(all_stats, axis=1)  # sentence, training seed, statistic


def weighted_totals(weights, stats):
    return (weights @ stats.reshape(len(stats), -1)).reshape(-1, *stats.shape[1:])


def compare(metric, a, b, permutations):
    # A sentence is the unit of inference; use its same weight/swap in every seed.
    total_a, total_b = a.sum(axis=0), b.sum(axis=0)
    delta = scores(metric, total_a) - scores(metric, total_b)
    n = len(a)
    rng = np.random.default_rng(1213)
    draws = rng.multinomial(n, np.full(n, 1/n), size=1000).astype(float)
    bootstrap = (scores(metric, weighted_totals(draws, a))
                 - scores(metric, weighted_totals(draws, b))).mean(axis=1)
    lower, upper = np.quantile(bootstrap, [0.025, 0.975])
    half = 4.303 * np.std(delta, ddof=1) / np.sqrt(len(SEEDS))
    observed = delta.mean()
    result = dict(zip(('delta_s11', 'delta_s22', 'delta_s33'), delta))
    result.update(delta_mean=observed, seed_ci_low=observed-half, seed_ci_high=observed+half,
                  corpus_ci_low=lower, corpus_ci_high=upper)
    if permutations:
        hits = 0
        rng = np.random.default_rng(1214)
        difference = a - b
        for start in range(0, permutations, 100):
            masks = rng.integers(0, 2, (min(100, permutations-start), n)).astype(float)
            swapped = weighted_totals(masks, difference)
            null = (scores(metric, total_a-swapped) - scores(metric, total_b+swapped)).mean(axis=1)
            hits += np.count_nonzero(np.abs(null) >= abs(observed)-1e-12)
        result['p_randomization'] = (hits+1)/(permutations+1)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('innov', 'abcde', 'out'):
        parser.add_argument('--'+name, type=Path, required=True)
    args = parser.parse_args()
    rows, alignment, cache = [], [], {}
    for family, comparisons in [('primary', PRIMARY), ('secondary', SECONDARY)]:
        tested = []
        for batch, a, b in comparisons:
            metrics = [('BLEU', BLEU(tokenize='13a'))]
            if family == 'primary':
                metrics.append(('chrF', CHRF()))
            for name, metric in metrics:
                for cfg in (a,b):
                    key = batch,cfg,name
                    if key not in cache:
                        cache[key] = load_stats(getattr(args,batch), cfg, metric, alignment)
                row = dict(family=family, batch=batch, system=a, reference=b, metric=name)
                row.update(compare(metric, cache[batch,a,name], cache[batch,b,name],
                                   9999 if name == 'BLEU' else 0))
                rows.append(row)
                if name == 'BLEU':
                    tested.append(row)
        for row, adj in zip(tested, holm([r['p_randomization'] for r in tested])):
            row['p_holm'] = adj
    with args.out.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    main()
