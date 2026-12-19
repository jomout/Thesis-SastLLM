"""Replay the original frozen classifiers at their saved settings on numerical inputs."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
import torch


def load_model(directory, model_name):
    from argus.ml.models.mlp import MLPRepositoryClassifier
    from argus.ml.models.transformer import TransformerRepositoryClassifier

    model_type = {'mlp': MLPRepositoryClassifier, 'transformer': TransformerRepositoryClassifier}[model_name]
    manifest = json.loads((directory/'manifest.json').read_text())
    checkpoint = directory/'model.ckpt'
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    assert digest == manifest['files']['model.ckpt']['sha256']
    saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
    model = model_type(**saved['hyper_parameters'], class_counts={})
    model.load_state_dict(saved['state_dict'], strict=True)
    model.eval().requires_grad_(False)
    scale = manifest['encoder']['feature_scale'] if model_name == 'mlp' else 1.0
    return model, scale, digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('workspace', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    root = args.workspace
    torch.manual_seed(42)
    torch.set_num_threads(3)
    repos = pd.read_csv(root/'tables/repository_analysis.csv')
    cohort = repos[repos.split.eq('test')].copy()
    vectors = sparse.load_npz(root/'working/repository_vectors.npz')
    assert len(cohort) == 3782 and vectors.shape[0] == len(repos)
    inputs = torch.from_numpy(vectors[cohort.index].toarray().astype(np.float32))
    for name, batch_size in [('mlp', 128), ('transformer', 8)]:
        directory = next((root/'working/artifacts/models/classification/selected_models').glob('*_'+name))
        model, scale, _ = load_model(directory, name)
        with torch.inference_mode():
            logits = torch.cat([model(batch / scale) for batch in inputs.split(batch_size)])
        predictions = np.array(['benign', 'malicious'])[logits.argmax(dim=1).numpy()]
        np.testing.assert_array_equal(predictions, cohort[name+'_prediction'])
        cohort[name+'_probability'] = logits.softmax(dim=1)[:, 1].numpy()
    cohort[['repository_id', 'mlp_probability', 'transformer_probability']].to_csv(args.output, index=False)


if __name__ == '__main__':
    main()
