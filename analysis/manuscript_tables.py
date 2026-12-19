"""Summarize saved numerical results for manuscript version 17 (Sections 4.1, 5.1–5.3)."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def classification_metrics(labels, predictions):
    positive = labels == 'malicious'
    predicted = predictions == 'malicious'
    tp, tn = int((positive & predicted).sum()), int((~positive & ~predicted).sum())
    fp, fn = int((~positive & predicted).sum()), int((positive & ~predicted).sum())
    def ratio(a, b):
        return a / b if b else np.nan
    recall, fpr = ratio(tp, tp + fn), ratio(fp, fp + tn)
    f1 = ratio(2 * tp, 2 * tp + fp + fn)
    return dict(benign_n=tn+fp, malicious_n=tp+fn, tp=tp, tn=tn, fp=fp, fn=fn,
                accuracy=ratio(tp+tn, len(labels)), precision=ratio(tp, tp+fp),
                recall=recall, f1=f1, false_positive_rate=fpr,
                balanced_accuracy=(recall+1-fpr)/2,
                macro_f1=(f1+ratio(2*tn, 2*tn+fp+fn))/2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('workspace', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    root, out = args.workspace, args.output
    out.mkdir(parents=True, exist_ok=True)
    artifacts = root/'working/artifacts'
    repos = pd.read_csv(root/'tables/repository_analysis.csv')
    measures = ['source_span_loc', 'file_count', 'snippet_count']
    composition = repos.groupby('binary_class')[measures].sum()
    composition['repositories'] = repos.groupby('binary_class').size()
    composition['mean_loc'] = composition.source_span_loc / composition.repositories
    composition.to_csv(out/'dataset_composition.csv')
    stats = []
    for label, group in repos.groupby('binary_class'):
        for measure in measures:
            x = group[measure]
            stats.append(dict(binary_class=label, metric=measure, mean=x.mean(),
                              **{f'p{q}': np.percentile(x, q) for q in (0,5,25,50,75,95,100)}))
    pd.DataFrame(stats).to_csv(out/'repository_size_summary.csv', index=False)
    languages = pd.read_csv(artifacts/'extras/outputs/repository_language_composition.csv')
    assert languages.groupby('repository_id').is_dominant.sum().eq(1).all()
    for split, cohort in [('all', repos), ('test', repos[repos.split.eq('test')])]:
        pd.crosstab(cohort.dominant_language, cohort.binary_class).to_csv(out/f'dominant_language_{split}.csv')
    languages.groupby('language')[measures].sum().to_csv(out/'language_composition.csv')
    candidates = pd.read_csv(root/'tables/clustering_selection_verified.csv')
    elbow = json.loads((root/'logs/clustering_verification.json').read_text())['recorded_elbow_k']
    sensitivity = []
    for factor in (1.5, 2, 3):
        eligible = candidates[candidates.silhouette_eligible & candidates.k.between(elbow/factor, elbow*factor)]
        best = eligible.loc[eligible.silhouette_score.idxmax()]
        sensitivity.append(dict(factor=factor, k=int(best.k), silhouette=best.silhouette_score))
    pd.DataFrame(sensitivity).to_csv(out/'window_sensitivity.csv', index=False)
    quality = json.loads(next((artifacts/'models/clustering/selected_models').glob('*/quality.json')).read_text())
    sizes = np.array([cluster['size'] for cluster in quality['per_cluster']])
    quality['occupied_1_to_19'] = int(((sizes >= 1) & (sizes < 20)).sum())
    quality['occupied_1_to_49'] = int(((sizes >= 1) & (sizes < 50)).sum())
    (out/'clustering_quality.json').write_text(json.dumps(quality, indent=2)+'\n')
    frozen = pd.read_csv(root/'tables/frozen_full_test_scores.csv').set_index('repository_id')
    summaries, per_language = [], []
    indexed = repos.set_index('repository_id')
    for model in ('mlp', 'transformer'):
        directory = next((artifacts/'models/classification/selected_models').glob('*_'+model))
        for split in ('train', 'test'):
            saved = json.loads((directory/f'{split}_predictions.json').read_text())
            decisions = pd.DataFrame.from_dict(saved, orient='index').rename_axis('repository_id')
            decisions.index = decisions.index.astype(int)
            assert decisions.label.equals(indexed.loc[decisions.index, 'binary_class'])
            metrics = classification_metrics(decisions.label, decisions.prediction)
            archived = json.loads((directory/f'{split}_metrics.json').read_text())
            assert np.isclose(metrics['accuracy'], archived['accuracy'])
            if split == 'test':
                scores = frozen.loc[decisions.index]
                assert decisions.prediction.equals(scores[model+'_prediction'])
                auc = roc_auc_score(decisions.label.eq('malicious'), scores[model+'_probability'])
                assert np.isclose(auc, archived['auc_per_class']['malicious'])
                for language, group in decisions.groupby(indexed.loc[decisions.index, 'dominant_language']):
                    row = classification_metrics(group.label, group.prediction)
                    if min(row['benign_n'], row['malicious_n']) < 20:
                        row['precision'] = row['f1'] = np.nan
                    per_language.append(dict(model=model, language=language, **row))
            else:
                auc = archived['auc_per_class']['malicious']
            summaries.append(dict(model=model, split=split, roc_auc=auc, **metrics))
    pd.DataFrame(summaries).to_csv(out/'classifier_metrics.csv', index=False)
    pd.DataFrame(per_language).to_csv(out/'language_metrics.csv', index=False)


if __name__ == '__main__':
    main()
