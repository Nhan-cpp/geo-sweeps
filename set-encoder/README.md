# Set-Encoder CPU integration tests

This module implements inference on real documents with the [webis/set-encoder-base checkpoint](https://huggingface.co/webis/set-encoder-base/tree/75749a7fe5025062f6aec0ea0129024a036de415). The integration test covers its input format, list interaction, permutation sensitivity, a direct reference path, reproducibility on CPU and the callback for the [upstream BlitzRank graph scheduler](https://github.com/ContextualAI/BlitzRank/tree/076018cf6153608203029e29562c36f50273b348). It also exercises independent groups of 20, overlapping windows of 20 with stride 10, and a full list of 60. Each comparison uses one common cached scorer.

## Run locally on x86-64 Linux with Python 3.14.10

From this directory run the following commands.

```sh
export PYTHONHASHSEED=20261229
python -m pip install --only-binary=:all: -r requirements.txt
python -B -m unittest discover -v
python -B integration.py --panel 0 --threads 4 --limit 1
```

Select a panel from 0 to 19. Use a fresh output directory and omit the limit for the entire panel. The test fixture contains the initial ordered document IDs, the query ID, the domain, and a digest for the expected input tokens. It contains no text, model weights or labels. The input data come directly from the [TEMPO dataset](https://huggingface.co/datasets/tempo26/Tempo). The test uses the first 32 and 140 WordPieces of each query and document, with real documents only and the interaction token at position one. Inputs follow the pinned revision and are subject to the terms of the upstream sources.

The adapter fetches four unmodified scheduler modules and their MIT license from the upstream commit, verifies each digest before use and passes adjacent edges. A tie is broken using initial position. The only inference path is PyTorch CPU FP32. No remote model code is run. The regression report and the positions and logits used in each unique call are retained in an artifact for one day. These are numerical regression fixtures and carry no relevance judgements.

## Disjoint regression cases

Place the [ordered input files](https://github.com/lenamkhanhh/geo-sweeps/tree/162f312df7788d03ed920bd016e2a12f84b3bbc7/set-encoder/fixtures) in the fixtures directory. This branch
checks group 6 with 20 jobs. Each numbered piece contains one or two
complete questions. For example, run the following command with the environment
specified above.

```sh
python -B partition.py --group 6 --piece 0 --threads 4
```

The larger panel was tested separately. A report with complete_piece set to true covers the entire assigned piece. The complete field refers to the larger input panel. No scores, labels or predictions are consulted when deciding which tests to run.
