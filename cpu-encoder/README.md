# Cross-encoder CPU regression tests

This small Python library prepares paired text inputs for a quantized ONNX cross-encoder. The regression suite checks single and multiple query views, deterministic batching, stable input order, token limits, handling repeated texts, numerical validity and per-query throughput on public data. The exported output can be compared with a second implementation on a different CPU.

## Run panel 6 locally

Use Python 3.14.10. Run these commands from the cpu-encoder directory with the fixtures directory present.

```sh
python -m pip install --only-binary=:all: -r requirements.txt
python -m unittest discover -s . -p 'test_*.py' -v
python suite.py --shard 6 --limit 2 --out check-two
```

Omit the limit for the full shard. Use a new destination for each invocation. This branch tests shard 6 of the 11 public panels. Only its own compressed ID set is provided. The workflow runs on pushes to this test branch. Each shard runs the same tests and validates the public checkpoint and its own input fixture before loading model data. The harness requests no GPU, API key or external model service.

## Fixtures and measurements

The public ID sets in the generated fixtures describe deterministic test panels. They contain no raw text, grades, relevance labels or model weights. Each row identifies the query, a sorted list of candidate document IDs and the subsets needed for each secondary input. These test cases exercise different batch shapes and duplicate texts. Their selection is task-specific. The tests make no claims about model accuracy or population prevalence.

For each row the library sorts jobs by combined token count, document ID and view index. It pads at most 12 pairs to the longest input in that batch and runs a single CPU inference session with two intra-op threads. Query and document token limits are 96 and 140. Every score must be finite. The fixture hash and a digest of the token IDs permit validation independently of timing, rounding and batch-sensitive quantization.

The JSON check file contains the software versions, CPU type, source hashes, number of pairs, elapsed time and artifact digest. The compressed JSON Lines file contains a case key, scores, lengths and token hashes. A repeated document can have a different score when placed in a different batch. Keep that separate from cross-platform drift on the original batch.

## Public inputs

- [MiniLM-L2 cross-encoder](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L2-v2/tree/1b5cd67b15209f24824c50370e0397743aa9b787) with the published quantized AVX2 ONNX graph.
- [TEMPO](https://huggingface.co/datasets/tempo26/Tempo/tree/1dba7027d0afa628993c6dd794e9b68c657a6fac) document and example Parquet files.
- [MultiConIR](https://aclanthology.org/2025.findings-emnlp.726/) case and query CSVs from the [Query-Decompose data release](https://github.com/EIT-NLP/Query-Decompose/tree/9691d35093653de742bebd1856d872fe4d180363).

The suite downloads original resources from their pinned providers and checks their expected length and digest. Original licenses and usage conditions apply. No code from either dataset repository is executed.
