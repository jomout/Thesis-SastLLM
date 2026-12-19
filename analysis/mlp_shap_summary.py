"""Summarize preserved MLP expected-gradients output for Sections 4.6 and 5.4."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('workspace', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    root, out = args.workspace, args.output
    out.mkdir(parents=True, exist_ok=True)
    repos = pd.read_csv(root/'tables/repository_analysis.csv')
    matrix = sparse.load_npz(root/'working/repository_cluster_counts.npz')
    names = json.loads(next((root/'working/artifacts/configs').glob('cluster_descriptions_*.json')).read_text())
    names = {int(key): name for key, name in names.items()}
    index = pd.Index(repos.repository_id)
    frames, errors = [], []
    with np.load(root/'shap_recompute/mlp_full.npz', allow_pickle=False) as data:
        rows = index.get_indexer(data['repository_ids'])
        background_rows = index.get_indexer(data['background_ids'])
        assert (rows >= 0).all() and (background_rows >= 0).all()
        assert len(rows) == 3782 and len(background_rows) == 1000
        assert repos.iloc[rows].split.eq('test').all()
        assert repos.iloc[background_rows].classifier_partition.eq('fit').all()
        labels = repos.iloc[rows].binary_class.to_numpy()
        phi = data['attributions']
        residual = data['probabilities'] - float(data['baseline']) - phi.sum(axis=1)
        np.testing.assert_allclose(residual, data['residual_full_background'], atol=1e-6)
        for label in ('benign', 'malicious'):
            selected = labels == label
            values = phi[selected]
            absolute = np.abs(values)
            presence = matrix[rows[selected]].astype(bool)
            present_weight = np.asarray(presence.multiply(absolute).sum(axis=0)).ravel()
            total_weight = absolute.sum(axis=0)
            frame = pd.DataFrame(dict(group=label, cluster_id=np.arange(matrix.shape[1]),
                n=int(selected.sum()), mean_signed_shap=values.mean(axis=0, dtype=np.float64),
                mean_absolute_shap=absolute.mean(axis=0, dtype=np.float64), present_n=presence.getnnz(axis=0),
                background_present_n=matrix[background_rows].getnnz(axis=0), background_n=len(background_rows),
                absolute_attribution_share_from_absence=np.divide(total_weight-present_weight, total_weight,
                    out=np.full(total_weight.shape, np.nan), where=total_weight>0),
                negative_share=(values<0).mean(axis=0)))
            frame['name'] = frame.cluster_id.map(names)
            frame = frame.sort_values(['mean_absolute_shap', 'cluster_id'], ascending=[False, True]).reset_index(drop=True)
            frame['rank'] = frame.index + 1
            frames.append(frame)
            median, p95, maximum = np.quantile(np.abs(residual[selected]), [.5, .95, 1])
            errors.append(dict(group=label, n=int(selected.sum()), median_abs_gap=median,
                               p95_abs_gap=p95, max_abs_gap=maximum))
    ranked = pd.concat(frames, ignore_index=True)
    ranked.to_csv(out/'mlp_true_class_importance.csv', index=False)
    ranked[ranked['rank'].le(10)].to_csv(out/'mlp_top10.csv', index=False)
    pd.DataFrame(errors).to_csv(out/'mlp_reconstruction_errors.csv', index=False)


if __name__ == '__main__':
    main()
