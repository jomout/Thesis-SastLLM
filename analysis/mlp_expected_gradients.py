"""Original supplementary MLP expected-gradients estimator, for optional reproduction.

Uses preserved numerical features, saved fitting/test order and the frozen model.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
import torch

from frozen_evaluation import load_model

SEED, DRAWS = 42, 200


def sampling_schedule(n_rows, n_background):
    rng = np.random.RandomState(SEED)
    schedule = np.fromiter((value for _ in range(n_rows * DRAWS)
                            for value in (rng.choice(n_background), rng.uniform())),
                           count=n_rows * DRAWS * 2, dtype=np.float64).reshape(n_rows, DRAWS, 2)
    return schedule[:, :, 0].astype(np.int32), schedule[:, :, 1].astype(np.float32)


def probability(model, inputs):
    return model(inputs).softmax(dim=1)[:, 1]


def integrate(model, inputs, background, references, weights):
    n, draws = references.shape
    rows = torch.arange(n).repeat_interleave(draws)
    foreground = inputs[rows]
    backgrounds = background[references.ravel()]
    alpha = torch.from_numpy(weights.ravel())[:, None]
    points = alpha * foreground + (1 - alpha) * backgrounds
    deltas = foreground - backgrounds
    contributions = []
    for batch in points.split(64):
        with torch.enable_grad():
            batch = batch.detach().requires_grad_()
            derivative, = torch.autograd.grad(probability(model, batch).sum(), batch)
        contributions.append(derivative.detach())
    return (torch.cat(contributions) * deltas).reshape(n, draws, inputs.shape[1]).mean(dim=1).numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('workspace', type=Path)
    parser.add_argument('output', type=Path, help='Destination NPZ file')
    parser.add_argument('--threads', type=int, default=3)
    args = parser.parse_args()
    root = args.workspace
    torch.set_num_threads(args.threads)
    torch.manual_seed(SEED)
    directory = next((root/'working/artifacts/models/classification/selected_models').glob('*_mlp'))
    model, scale, checkpoint_hash = load_model(directory, 'mlp')
    repos = pd.read_csv(root/'tables/repository_analysis.csv')
    vectors = sparse.load_npz(root/'working/repository_vectors.npz')
    fit = list(map(int, json.loads((directory/'train_predictions.json').read_text())))[:1000]
    test = list(map(int, json.loads((directory/'test_predictions.json').read_text())))
    index = pd.Index(repos.repository_id)
    def inputs(ids):
        rows = index.get_indexer(ids)
        assert (rows >= 0).all()
        return torch.from_numpy(vectors[rows].toarray().astype(np.float32)) / scale
    background, foreground = inputs(fit), inputs(test)
    with torch.inference_mode():
        background_scores = torch.cat([probability(model, batch) for batch in background.split(32)]).numpy()
        scores = torch.cat([probability(model, batch) for batch in foreground.split(32)]).numpy()
    assert len(test) == 3782 and len(fit) == 1000
    assert repos.iloc[index.get_indexer(test)].split.eq('test').all()
    assert repos.iloc[index.get_indexer(fit)].classifier_partition.eq('fit').all()
    expected = pd.read_csv(root/'tables/frozen_full_test_scores.csv').set_index('repository_id')
    np.testing.assert_allclose(scores, expected.loc[test, 'mlp_probability'], atol=2e-6, rtol=3e-5)
    baseline = float(background_scores.mean())
    archived_baseline = json.loads((root/'working/artifacts/plots/shap/mlp/meta.json').read_text())['base_value']
    assert np.isclose(baseline, archived_baseline, atol=1e-7, rtol=0)
    references, weights = sampling_schedule(len(test), len(fit))
    attributions = np.concatenate([integrate(model, foreground[i:i+8], background,
                                                references[i:i+8], weights[i:i+8])
                                   for i in range(0, len(test), 8)])
    np.savez_compressed(args.output, attributions=attributions, repository_ids=test, background_ids=fit,
                        baseline=baseline, probabilities=scores, draws=DRAWS, seed=SEED,
                        checkpoint_sha256=checkpoint_hash,
                        residual_full_background=scores-baseline-attributions.sum(axis=1),
                        residual_sampled_background=scores-background_scores[references].mean(axis=1)-attributions.sum(axis=1))


if __name__ == '__main__':
    main()
