# SPDX-FileCopyrightText: Copyright Logically Magic Inc. <hello@logicallymagic.com>
# SPDX-FileCopyrightText: Copyright Hamid Jahanzad <Hamid@Jahanzad.com>
# SPDX-FileCopyrightText: Copyright Contributors to the LLM8
# SPDX-License-Identifier: Apache-2.0

# Makefile - llm8/ group
#
# Convenience driver for the LLM8 group. Each child repository is an
# independent git checkout; its own Makefile is self-sufficient. This file
# builds the group in DAG order (cuda -> trainer, kb, corpus).

SHELL := /bin/bash
CARGO ?= cargo
PYTHON ?= python3

CUDA_DIR := llm8-cuda
TRAINER_DIR := llm8-trainer
KB_DIR := llm8-kb
CORPUS_DIR := llm8-corpus

.PHONY: help build release test lint corpus seeds errors pack \
        rust-corpus rust-corpus-big smoke rust-tiny rust-train rust-train-big rust-gpu \
        write gpu-step bench-step cuda-test cuda-bench cuda-grad \
        vision-corpus vision-tiny vision-gpu caption clean

help: ## Show this help
	@echo "llm8/ group"
	@grep -E '^[a-z-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-16s\033[0m %s\n", $$1, $$2}'

build: ## Build every child repository
	@$(MAKE) -C $(CUDA_DIR) build
	@$(MAKE) -C $(TRAINER_DIR) build
	@$(MAKE) -C $(KB_DIR) build
	@$(MAKE) -C $(CORPUS_DIR) check

release: ## Build the trainer release binary
	@$(MAKE) -C $(TRAINER_DIR) build RELEASE=--release

test: ## Run every child test suite
	@$(MAKE) -C $(CUDA_DIR) test
	@$(MAKE) -C $(TRAINER_DIR) test
	@$(MAKE) -C $(KB_DIR) test
	@$(MAKE) -C $(CORPUS_DIR) check

lint: ## Check Rust formatting in every child repository
	@$(MAKE) -C $(CUDA_DIR) lint
	@$(MAKE) -C $(TRAINER_DIR) lint
	@$(MAKE) -C $(KB_DIR) lint

# Corpus extraction: scripts live in llm8-corpus, outputs land in the consumer
# repos (trainer data/ and kb seeds/).
corpus: ## Build the smoke corpus from kb seed YAML
	@$(PYTHON) $(CORPUS_DIR)/extractors/smoke_corpus.py \
		$(KB_DIR)/seeds/nodes.yaml $(TRAINER_DIR)/data/smoke.txt 30

rust-corpus: ## Build the curated Rust code corpus
	@$(PYTHON) $(CORPUS_DIR)/extractors/rust_corpus.py \
		--out $(TRAINER_DIR)/data/rust.txt --reps 60 --tiny $(RUST_ARGS)

rust-corpus-big: ## Build the scaled crates.io corpus
	@$(PYTHON) $(CORPUS_DIR)/extractors/rust_corpus.py \
		--out $(TRAINER_DIR)/data/rust_hw2.txt --reps 10 --crates --max-bytes 200000000

# Training runs.
smoke: corpus ## Fast configurable training run on the seed corpus
	@cd $(TRAINER_DIR) && $(CARGO) run --release -- \
		--data data/smoke.txt --out models/smoke \
		--steps 120 --batch 2 --vocab 256 --dim 64 --heads 2 --layers 2 --seq 64

rust-tiny: rust-corpus ## Train the small memorization model
	@cd $(TRAINER_DIR) && $(CARGO) run --release -- \
		--data data/tiny.txt --out models/tiny \
		--steps 3000 --batch 1 --vocab 200 --dim 128 --heads 4 --layers 3 \
		--seq 48 --lr 2e-3

rust-train: rust-corpus ## Train on the full curated Rust corpus
	@cd $(TRAINER_DIR) && $(CARGO) run --release -- \
		--data data/rust.txt --out models/rust \
		--steps 2000 --batch 2 --vocab 512 --dim 128 --heads 4 --layers 4 \
		--seq 64 --lr 3e-3

rust-train-big: rust-corpus-big ## Scale run: d512/L8 on the clean corpus
	@cd $(TRAINER_DIR) && $(CARGO) run --release -- \
		--data data/rust_hw2.txt --out models/rust_hw2 \
		--steps 40000 --batch 8 --vocab 2048 --dim 512 --heads 8 --layers 8 \
		--seq 128 --lr 3e-4 --gpu --val-every 1000 --tok-bytes 4000000

rust-gpu: rust-corpus ## Tiny memorization run on the GPU
	@cd $(TRAINER_DIR) && $(CARGO) run --release -- \
		--data data/tiny.txt --out models/gpu_tiny \
		--steps 300 --batch 2 --vocab 200 --dim 128 --heads 4 --layers 3 \
		--seq 48 --lr 2e-3 --gpu

write: ## Generate Rust from a trained model and verify with cargo check
	@cd $(TRAINER_DIR) && $(CARGO) run --release -- write \
		--model $(or $(MODEL),models/tiny) \
		--prompt "$(or $(PROMPT),// task: square )" --tokens 48 \
		--temperature 0.05 --top-k 2 --check

# Vision prefix (design/llm8-vision-design.md).
vision-corpus: ## Build the synthetic six-shape vision dataset
	@$(PYTHON) $(CORPUS_DIR)/extractors/image_corpus.py \
		--out $(TRAINER_DIR)/data/vision.dat

vision-tiny: vision-corpus ## Train the tiny vision demo model
	@cd $(TRAINER_DIR) && $(CARGO) run --release -- --vision data/vision.dat \
		--out models/vision --steps 800 --batch 4 --vocab 256 --dim 64 \
		--heads 4 --layers 2 --seq 40 --lr 3e-3 --val-every 400

vision-gpu: vision-corpus ## Same vision run on the GPU
	@cd $(TRAINER_DIR) && $(CARGO) run --release -- --vision data/vision.dat \
		--out models/vision_gpu --steps 800 --batch 4 --vocab 256 --dim 64 \
		--heads 4 --layers 2 --seq 40 --lr 3e-3 --gpu --val-every 400

caption: ## Caption one image: make caption IMAGE=path/to/x.pgm EXPECT="..."
	@cd $(TRAINER_DIR) && $(CARGO) run --release -- caption \
		--model $(or $(MODEL),models/vision) --image "$(IMAGE)" \
		--tokens 32 --temperature 0.02 --top-k 2 \
		$(if $(EXPECT),--expect "$(EXPECT)",)

# Knowledge graph.
seeds: ## Load the curated decision graph into kb
	@cd $(KB_DIR) && $(CARGO) run -- load seeds/nodes.yaml

errors: ## Extract rustc error explanations into the kb error seed
	@$(PYTHON) $(CORPUS_DIR)/extractors/error_index.py --out $(KB_DIR)/seeds/error_codes.yaml
	@cd $(KB_DIR) && $(CARGO) run -- load seeds/error_codes.yaml

pack: ## Render a prompt pack, e.g. make pack TAGS="--tag=ownership"
	@cd $(KB_DIR) && $(CARGO) run -- pack $(TAGS)

# GPU gates.
cuda-test: ## Verify CUDA kernels against CPU oracles
	@$(MAKE) -C $(CUDA_DIR) test

cuda-bench: ## Benchmark tiled matmul vs CPU
	@cd $(CUDA_DIR) && $(CARGO) test --release --offline --test bench_matmul -- --nocapture

cuda-grad: ## Verify GPU gradients against on-device finite differences
	@cd $(CUDA_DIR) && $(CARGO) test --offline --test gpu_gradients -- --nocapture

gpu-step: ## Full GPU step vs CPU: correctness gate
	@cd $(TRAINER_DIR) && $(CARGO) test --offline --test gpu_step -- --nocapture

bench-step: ## Full-step GPU vs CPU speedup
	@cd $(TRAINER_DIR) && $(CARGO) test --release --offline --test bench_step -- --nocapture

clean: ## Clean every child repository
	@$(MAKE) -C $(CUDA_DIR) clean
	@$(MAKE) -C $(TRAINER_DIR) clean
	@$(MAKE) -C $(KB_DIR) clean
	@$(MAKE) -C $(CORPUS_DIR) clean
