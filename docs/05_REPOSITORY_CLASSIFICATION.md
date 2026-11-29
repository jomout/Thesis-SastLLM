# Repository Classification

This stage converts clustered functionality ids into repository-level vectors and trains or evaluates a binary classifier.

## CLI entrypoints

```bash
argus classify --mode search --config-path configs/classification.mlp.yaml
argus classify --mode train --config-path configs/classification.mlp.yaml
argus classify --mode test --config-path configs/classification.mlp.yaml
argus explain-shap --config-path configs/classification.mlp.yaml
argus confusion-matrix --config-path configs/classification.mlp.yaml
argus-inspect-distribution --config configs/classification.mlp.yaml --repository-id <id>
argus-inspect-timeseries --config configs/classification.mlp.yaml --repository-id <id>
argus train --config-path configs/classification.mlp.yaml --clustering-config-path configs/clustering.yaml
argus test --config-path configs/classification.mlp.yaml --clustering-config-path configs/clustering.yaml
```

Implementation paths:

- Pipeline wrapper: `src/scripts/pipelines.py::classify_repositories`
- Classification service: `src/argus/classification/service.py::RepositoryClassificationService`
- Classification config: `src/argus/classification/config.py`
- Repository encoders: `src/argus/classification/encoders.py`
- Dataset assembly: `src/argus/classification/data.py`
- Metrics: `src/argus/classification/metrics.py`
- Inspection scripts: `src/scripts/inspect_repository_distribution_encoding.py`, `src/scripts/inspect_repository_timeseries_encoding.py`
- ML datasets/training/models: `src/argus/ml/datasets.py`, `src/argus/ml/training.py`, `src/argus/ml/models/`

## High-level wrappers

The high-level wrappers run clustering first and classification second in the selected mode. They pass `--clustering-config-path` to the clustering stage and `--config-path` to the classification stage.

They do not load data, split data, generate functionalities, or create embeddings.

## Configuration

Pass `--config-path` to every `argus classify` invocation. Use `configs/classification.mlp.yaml` for the MLP or `configs/classification.transformer.yaml` for the cluster-distribution Transformer. Both files define search, train, and test settings. The high-level wrappers require `--config-path` for classification and `--clustering-config-path` for clustering.

Example classification configuration:

```yaml
models:
  mlp:
    hidden_dims: [512, 256]
    dropout: 0.2
  lstm:
    embedding_dim: 128
    hidden_dim: 128
    num_layers: 3
    dropout: 0.2
    bidirectional: false
    pooling: "last"
    max_sequence_length: 512
    truncation: "first"
  transformer:
    input_encoding: "cluster_distribution"
    embedding_dim: 128
    num_layers: 2
    num_heads: 4
    feedforward_dim: 256
    dropout: 0.2
    pooling: "mean"
    max_sequence_length: 256
    truncation: "first"

classification:
  train:
    model: lstm
    save_model_dir: "models/classification/trained_models"
    params:
      k: 10661
      lr: 0.0001
      weight_decay: 0.0001
      l1_param: 0.001
      epochs: 50
      batch_size: 32
      seed: 42

  test:
    model: lstm
    load_model_dir: "models/classification/trained_models/model_20260613_195403"
    params:
      k: 10661
      lr: 0.0005
      weight_decay: 0.0005
      l1_param: 0.005
      batch_size: 64
      seed: 42
```

The YAML key `l1_param` is accepted as an alias for the runtime field `l1_lambda`.

Classification does not accept a clusterer model or clusterer manifest. It consumes the zero-based cluster ids already stored on functionality rows. `classification.<mode>.params.k` defines the expected cluster vocabulary size and must match those stored ids.

## Data fetch

`RepositoryClassificationService` fetches repositories through:

```python
RepositoryManager.get_repositories_with_cluster_ids()
```

The query:

- starts from `repositories`
- left joins `files`, `snippets`, and `functionalities`
- filters `repositories.processed == true`
- optionally filters by `repositories.split`
- counts functionality cluster ids per repository

The resulting `RepositoryWithClusterDistribution` entity shape is:

```text
repository_id
label
data = {cluster_id: count}
ordered_functionalities = [{functionality_id, cluster_id}, ...]
```

Before encoding, every label that is not exactly `benign` is rewritten to `malicious`.

## Repository vectorization

`ClusterDistributionEncoder` creates a fixed-width vector of length `k`.

For a repository with cluster counts:

```text
{7: 3, 19: 1}
```

and total count `4`, the raw vector has:

```text
x[7] = 0.75
x[19] = 0.25
```

For new MLP fits, the classifier computes the Frobenius norm of the repository-by-cluster matrix over the fitting rows after the validation split. It divides fitting, validation, and test features by the same value. An all-zero fitting matrix uses a scale of 1. Class weights are also derived only from the fitting labels for all classifier architectures.

MLP manifests record the fitted divisor in `encoder.feature_scale`. Classification, prediction, and SHAP reuse this value. External ONNX callers apply it to the per-repository cluster frequencies before passing features to the model. Legacy MLP checkpoints without a saved scale reproduce the historical whole-matrix normalization and log a warning. Refit the model to obtain results using fitting-only preprocessing.

Cluster ids are zero-based. A database `cluster_id` of `0` maps directly to feature column `0`.

`OrderedFunctionalityTimeSeriesEncoder` creates a sequence-like feature matrix:

```text
shape = [num_functionalities, k]
```

The encoder:

1. sorts functionalities by `functionality_id` in ascending order
2. reads each functionality `cluster_id`
3. creates one one-hot row per functionality

For example, ordered cluster ids:

```text
5 -> 0 -> 5 -> 4
```

with `k = 6` become:

```text
[
  [0, 0, 0, 0, 0, 1],
  [1, 0, 0, 0, 0, 0],
  [0, 0, 0, 0, 0, 1],
  [0, 0, 0, 0, 1, 0],
]
```

This representation preserves functionality order and is suitable for sequence or time-series model experiments.

For large `k`, this one-hot representation can be too large for model training. With `12278` repositories, `512` timesteps, and `10661` clusters, a dense float32 one-hot tensor would require about `250 GiB`.

`OrderedFunctionalityTokenSequenceEncoder` is the memory-efficient alternative used by the LSTM and by the Transformer's `ordered_tokens` mode. It keeps the same ordering, but stores one integer token per timestep:

```text
shape = [repositories, timesteps]
```

Token `0` is reserved for padding. Real zero-based cluster ids are shifted by one:

```text
cluster_id 0 -> token 1
cluster_id 5 -> token 6
```

The sequence model then learns a compact embedding for these cluster tokens instead of receiving a dense one-hot vector.

## Model selection

Model architecture profiles are defined once under the top-level `models` mapping. Each classification mode selects one profile by name with `classification.<mode>.model`.

Architecture profiles are strict and model-specific:

- `models.mlp` accepts only MLP architecture fields
- `models.lstm` accepts only LSTM and sequence-encoding fields
- `models.transformer` accepts Transformer fields and an `input_encoding` choice

Unknown or misplaced model fields fail during configuration loading instead of being silently ignored. Learning rate, batch size, class balancing, and other experiment/runtime settings remain under `classification.<mode>.params` because they are not architecture definitions.

Supported model names:

| Name                                      | Input encoding                                                                | Implementation                       |
| ----------------------------------------- | ----------------------------------------------------------------------------- | ------------------------------------ |
| `mlp`                                     | `ClusterDistributionEncoder`, shape `[repositories, k]`                       | `src/argus/ml/models/mlp.py`         |
| `lstm`                                    | `OrderedFunctionalityTokenSequenceEncoder`, shape `[repositories, timesteps]` | `src/argus/ml/models/lstm.py`        |
| `transformer` with `ordered_tokens`       | `OrderedFunctionalityTokenSequenceEncoder`, shape `[repositories, timesteps]` | `src/argus/ml/models/transformer.py` |
| `transformer` with `cluster_distribution` | `ClusterDistributionEncoder`, shape `[repositories, k]`                       | `src/argus/ml/models/transformer.py` |

`RepositoryClassificationService` automatically chooses the encoder from the model profile unless an encoder is injected explicitly. LSTM always uses ordered tokens. Transformer uses the encoder selected by `models.transformer.input_encoding`.

### Transformer input modes

The Transformer supports two explicit input representations:

- `input_encoding: "ordered_tokens"` preserves functionality order. It uses integer cluster tokens, learned positional embeddings, and padding masks.
- `input_encoding: "cluster_distribution"` ignores functionality order and operates on aggregate cluster frequencies. Each attended element combines a learned cluster-identity embedding with its normalized frequency.

A complete distribution may contain more than ten thousand columns, so distribution mode selects up to `max_sequence_length` of the most frequent nonzero clusters per repository. Ties at the cutoff favor lower cluster IDs in both PyTorch and ONNX. The selected tokens use the original frequencies, and zero-frequency tokens are masked. Earlier checkpoints use this tie rule when loaded with the current code, so predictions can change for distributions with a tie at the cutoff.

Distribution mode uses no positional embeddings because cluster identities, rather than positions, distinguish its elements. Use `pooling: "mean"` or `pooling: "max"`; `pooling: "last"` is rejected because a distribution has no meaningful final element.

These modes answer different research questions. Ordered tokens test whether functionality order is predictive. Cluster distributions test whether global functionality composition is predictive. The MLP remains the simpler distribution baseline and should be compared against the distribution Transformer to determine whether attention among active clusters adds value.

Example LSTM profile and selection:

```yaml
models:
  lstm:
    embedding_dim: 128
    hidden_dim: 128
    num_layers: 3
    dropout: 0.2
    bidirectional: false
    pooling: "last"
    max_sequence_length: 512
    truncation: "first"

classification:
  train:
    model: lstm
    params:
      use_weighted_sampler: true
      use_class_weights: false
```

`pooling` controls how LSTM timestep outputs become one repository vector before classification:

- `last`: use the last non-padding timestep
- `mean`: average non-padding timesteps
- `max`: max-pool over non-padding timesteps

Example Transformer profile and selection:

```yaml
models:
  transformer:
    input_encoding: "ordered_tokens"
    embedding_dim: 128
    num_layers: 2
    num_heads: 4
    feedforward_dim: 256
    dropout: 0.2
    pooling: "mean"
    max_sequence_length: 256
    truncation: "first"

classification:
  train:
    model: transformer
    params:
      batch_size: 16
      use_weighted_sampler: true
      use_class_weights: false
```

With `ordered_tokens`, the Transformer adds learned positional embeddings and masks padding tokens during self-attention. `embedding_dim` must be divisible by `num_heads`. `pooling: "mean"` is the recommended baseline because it summarizes all non-padding functionality states.

Self-attention cost grows approximately with the square of sequence length. Start with `max_sequence_length: 256` and a smaller batch size, then increase only after checking memory and runtime.

To train from cluster distributions instead, change only the model profile:

```yaml
models:
  transformer:
    input_encoding: "cluster_distribution"
    embedding_dim: 128
    num_layers: 2
    num_heads: 4
    feedforward_dim: 256
    dropout: 0.2
    pooling: "mean"
    max_sequence_length: 256
    truncation: "first"  # used only by ordered_tokens
```

In this mode, `max_sequence_length: 256` means at most 256 nonzero cluster-frequency tokens are passed to attention for each repository. `ClusterDistributionEncoder` already normalizes each repository by its functionality count; the service disables the additional dataset-wide matrix normalization for this path.

For testing, set `classification.test.model` to `transformer` and point `load_model_dir` to the trained Transformer directory. Selecting the same shared profile ensures the test encoder uses the training sequence length and truncation policy. Model architecture parameters are also restored from the checkpoint.

## SHAP explanations

`argus explain-shap` explains the class probability produced by the classifier configured under `classification.test`. It constructs the same encoder and data module as classification, loads the checkpoint through `RepositoryClassificationService`, and verifies the saved manifest, checksums, model profile, `k`, labels, and encoder contract.

```bash
argus explain-shap --config-path configs/classification.mlp.yaml --class malicious --split test --output-dir plots/shap
```

The train split is the default SHAP background. Sampling is deterministic: repositories retain data-module order and SHAP uses `classification.test.params.seed` unless `--seed` overrides it. Sample limits, the background split, displayed feature count, configuration path, and compute device are CLI options; run `argus explain-shap --help` for the complete interface.

The current gradient-based explanation path requires floating-point cluster-distribution features. It supports MLP and cluster-distribution Transformer classifiers. It does not reinterpret discrete ordered-token inputs as continuous values, so LSTM and ordered-token Transformer configurations fail before checkpoint explanation with an explicit compatibility error.

Use `--cluster-descriptions PATH` to label plots with a JSON object that maps zero-based cluster IDs to non-empty titles, such as `{"23": "Sorting and Ordering"}`. Omitted IDs are displayed with the generic label `Unknown cluster`. Only use `configs/cluster_descriptions_4093_20261119_170651.json` for assignments from `clusterer_4093_20261119_170651`. Cluster IDs depend on the fitted clusterer, even when two clusterers have the same `k`. The command checks the ID range against the classifier's `k`, and the caller selects the file that matches the cluster assignments.

Artifacts written under the selected output directory are:

- `shap_values.npy`, `inputs.npy`, `labels.npy`, and `ids.npy`
- `summary_bar.png` for global mean absolute importance
- `signed_mean.png` for the direction of average class-probability contributions
- `local_waterfall.png` for the first explained repository
- `meta.json` with the model profile, source splits, seed, class index, base value, and optional cluster descriptions path

## Confusion-matrix plots

`argus confusion-matrix` evaluates the classifier configured under `classification.test` through `RepositoryClassificationService`. It therefore uses the same model factory, encoder, repository split, label mapping, checkpoint loader, and manifest verification as normal test evaluation. Unlike the legacy plotting utility, it does not contain manually entered confusion-matrix values or execute plotting at import time.

```bash
argus confusion-matrix --config-path configs/classification.mlp.yaml --split test --output-dir plots/confusion_matrix
```

The count plot uses logarithmic colors by default so minority-class errors remain visible next to the larger benign counts. Pass `--linear-scale` for a linear count plot. The normalized plot always uses a linear scale and divides each row by its true-class support, making every row interpretable as recall proportions. Empty true-class rows remain zero rather than producing `NaN` values.

The command supports MLP, LSTM, and Transformer classifiers because it explains no input gradients; it performs standard frozen-model inference. It writes:

- `<split>_confusion_matrix_counts.<format>`
- `<split>_confusion_matrix_normalized.<format>`
- `<split>_confusion_matrix.json` with class names, counts, normalized values, sample count, accuracy, macro F1, weighted F1, and model metadata

Supported plot formats are PNG, PDF, and SVG. Use separate output directories when comparing classifier architectures to avoid overwriting plots with the same split name.

## Class imbalance controls

The dataset is usually imbalanced, so classification supports two independent controls:

```yaml
params:
  use_weighted_sampler: true
  use_class_weights: false
```

- `use_weighted_sampler`: balances training batches by sampling rare-class examples more often.
- `use_class_weights`: gives rare classes higher `CrossEntropyLoss` weight.

Using both at the same time can overcorrect minority classes. For LSTM and Transformer experiments, a good starting point is `use_weighted_sampler: true` and `use_class_weights: false`.

Binary labels come from `configs/split.yaml`:

```yaml
binary_labels:
  - 0: "benign"
  - 1: "malicious"
```

## Encoder inspection scripts

Two scripts inspect a single repository from PostgreSQL, print its files/snippets/functionalities, and show exactly how the repository is encoded.

Distribution encoder:

```bash
argus-inspect-distribution --config configs/classification.mlp.yaml --repository-id 123
argus-inspect-distribution --config configs/classification.mlp.yaml --repository-name owner/repo
```

This prints:

- repository metadata
- files and snippets
- functionality ids, tags, descriptions, and cluster ids
- raw cluster counts
- non-zero `ClusterDistributionEncoder` feature values

Time-series encoder:

```bash
argus-inspect-timeseries --config configs/classification.mlp.yaml --repository-id 123
argus-inspect-timeseries --config configs/classification.mlp.yaml --repository-name owner/repo
```

This prints:

- the same repository/file/functionality tree
- the encoded feature shape
- the preserved timestep order
- each timestep's `functionality_id`, source lines, `cluster_id`, and active one-hot column

Useful flags:

```bash
--num-clusters 10661
--show-full-vector
--max-description-chars 240
--max-sequence-length 512
--truncation first
--truncation last
```

`--max-sequence-length` applies only to the time-series script. If a repository has more clustered functionalities than this limit, `--truncation first` keeps the earliest functionality ids and `--truncation last` keeps the latest functionality ids. If the sequence is shorter than the limit, the remaining rows are zero-padding.

## Training flow

## Search flow

`classify --mode search` reads `classification.search.grid_search` from the file passed with `--config-path`, builds every parameter combination, trains one model per combination, and writes:

- search model directories under `classification.search.save_model_dir`
- per-run accuracy plots under `classification.search.save_plots_dir`
- `search_summary.json` under `classification.search.save_plots_dir`
- `train_predictions.json`, `train_metrics.json`, `val_predictions.json`, and `val_metrics.json` inside each search model directory

Each plot contains training and validation accuracy over epochs.

`classify --mode train`:

1. Loads train params and `save_model_dir`.
2. Seeds Lightning and workers.
3. Fetches and encodes the full processed repository dataset.
4. Builds a train/validation/test data module.
5. Splits train repositories into train and validation with validation size `0.1`.
6. Uses stratified train/validation splitting.
7. Trains the configured Lightning model. The supplied YAML files select the MLP or Transformer architecture.
8. Monitors `val_acc`.
9. Uses early stopping with patience `10`.
10. Saves the best checkpoint as `model.ckpt` and its state dictionary as `model.pt`.
11. Exports a candidate ONNX model with a dynamic batch dimension.
12. Verifies ONNX logits and predicted classes against PyTorch on validation and empty/padded inputs.
13. Publishes `model.onnx` and the checksummed bundle manifest after validation passes. The manifest records the model input and label contracts and includes checksums for `config.json` and `meta.json`.
14. Evaluates the saved model on the train split.

Model output directory:

```text
models/classification/trained_models/model_<YYYYMMDD_HHMMSS>/
```

## Test flow

`classify --mode test`:

1. Loads `classification.test.load_model_dir`.
2. Verifies artifact checksums, model configuration, labels, encoder configuration, and `k` when a manifest is present.
3. Loads `model.ckpt` from that directory with Lightning. Test mode does not restore from `model.pt` or `model.onnx`.
4. Runs Lightning test on the data module.
5. Predicts repository classes for the test split.
6. Writes `test_predictions.json`.
7. Computes and writes `test_metrics.json`.

## Metrics

The evaluator computes:

- accuracy
- macro precision/recall/F1
- weighted precision/recall/F1
- per-class support, precision, recall, F1, TP, FP, FN
- confusion matrix
- macro and weighted AUC when possible
- per-class AUC and ROC curve data when possible

Predictions are stored as:

```json
{
  "12": {
    "label": "benign",
    "prediction": "malicious"
  }
}
```

## Output files

| File                     | Meaning                                             |
| ------------------------ | --------------------------------------------------- |
| `model.ckpt`             | saved Lightning checkpoint used by test mode        |
| `model.pt`               | plain PyTorch state dictionary                      |
| `model.onnx`             | portable inference model                            |
| `config.json`            | serialized classifier config                        |
| `meta.json`              | save timestamp, source checkpoint, monitored metric |
| `manifest.json`          | checksums, versions, contracts, and parity results  |
| `train_predictions.json` | optional persisted train predictions                |
| `train_metrics.json`     | train evaluation metrics                            |
| `test_predictions.json`  | test predictions                                    |
| `test_metrics.json`      | test evaluation metrics                             |

## Common failure points

- No repositories are returned if `repositories.processed` is false.
- Train/validation split fails if there are too few examples per class.
- `model.ckpt` must exist for test mode.
- Classification `k` must match clustering `k`.
- Repository ids are converted to dataset indices with `repository_id - 1`; this assumes dense, 1-based repository ids.
