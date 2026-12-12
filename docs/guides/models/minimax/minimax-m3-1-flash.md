# MiniMax-M3.1-Flash

This guide describes text-only GRPO training of MiniMax-M3.1-Flash with the AutoModel training backend, non-colocated BF16 vLLM generation, and the SingleController runtime.

> [!IMPORTANT]
> **Status: Functionally Ready (BF16).** The AutoModel SingleController recipe builds on the 32-node BF16 training and BF16 vLLM configuration previously validated to step 100 on the non-colocated GRPO path, and its 5-step SingleController functional test is registered in [`release.txt`](../../../../tests/test_suites/release.txt). Long-run convergence has not been established; see [Known Limitations](#known-limitations) for runtime scope and validation coverage.

## Support Status

| Model | Training backend | Validated training parallelism | Generation backend | Runtime | Status |
| --- | --- | --- | --- | --- | --- |
| `MiniMaxAI/MiniMax-M3.1-Flash` | AutoModel | TP1 + CP1 + EP128 (FSDP2) | vLLM with TP16 + EP16 (BF16) | SingleController (full-batch) | Functionally Ready |

## Validated Scope

- **Model**: [`MiniMaxAI/MiniMax-M3.1-Flash`](https://huggingface.co/MiniMaxAI/MiniMax-M3.1-Flash) (60 layers).
- **Algorithm**: GRPO on `DAPOMath17K` through the [SingleController](../../single-controller.md) full-batch path.
- **Training backend**: AutoModel with BF16 training (dequantized on load from the mixed MXFP8/NVFP4 base checkpoint), activation checkpointing, SDPA attention, Transformer Engine linear layers, and the HybridEP expert dispatcher.
- **Training parallelism**: TP1, CP1, and EP128 across 16 nodes (128 GPUs).
- **Generation backend**: Non-colocated async vLLM with TP16, EP16, BF16 weights, and eager execution across 16 nodes (128 GPUs, eight replicas).
- **Sequence length**: Up to 2,048 prompt tokens plus up to 2,048 response tokens, for a maximum total sequence length of 4,096.
- **Reference allocation**: 32 nodes with 8 H100 GPUs per node.
- **Modality**: Text-only generation (`policy.generation.vllm_kwargs.language_model_only: true`) with frozen vision and audio towers.
- **MTP**: Disabled by setting `policy.hf_config_overrides.text_config.num_mtp_modules: 0`.

Recipe YAML files under `examples/configs/recipes/` are the source of truth for resource, parallelism, dataset, and checkpointing settings.

## How to Run

### 1. Prepare the Environment

Use the standard NeMo RL environment described in the [installation guide](../../../about/installation.md). MiniMax-M3.1-Flash support in AutoModel and vLLM is included in the repository lockfile and requires no separate `3rdparty` source checkouts. For container and worker environment details, see [Dependency Management](../../../design-docs/dependency-management.md).

The recipe uses the [`MiniMaxAI/MiniMax-M3.1-Flash`](https://huggingface.co/MiniMaxAI/MiniMax-M3.1-Flash) checkpoint and the `DAPOMath17K` dataset from Hugging Face. Set `HF_HOME` to a shared cache visible from every node:

```bash
export HF_HOME=<path-to-shared-huggingface-cache>
export WANDB_API_KEY=<your-wandb-api-key>
```

The reference recipe enables W&B logging. If W&B is not configured, pass `logger.wandb_enabled=false` when launching.

### 2. Choose the Reference Recipe

| Model | Algorithm | Backend | Scale | Recipe |
| --- | --- | --- | --- | --- |
| MiniMax-M3.1-Flash | GRPO (SingleController) | AutoModel | 32n8g | [`grpo-minimax-m3-1-32n8g-automodel-ep128-single-controller-full-batch.yaml`](../../../../examples/configs/recipes/llm/grpo-minimax-m3-1-32n8g-automodel-ep128-single-controller-full-batch.yaml) |

The associated [`grpo-minimax-m3-1-32n8g-automodel-ep128-single-controller-full-batch.sh`](../../../../tests/test_suites/llm/grpo-minimax-m3-1-32n8g-automodel-ep128-single-controller-full-batch.sh) test runs 5 training steps and is registered in [`release.txt`](../../../../tests/test_suites/release.txt).

### 3. Launch

From the repository root in a 32-node allocation with 8 H100 GPUs per node, launch the SingleController GRPO entry point:

```bash
uv run examples/run_grpo_single_controller.py \
  --config examples/configs/recipes/llm/grpo-minimax-m3-1-32n8g-automodel-ep128-single-controller-full-batch.yaml
```

See the [SingleController guide](../../single-controller.md) and [Cluster Setup](../../../cluster.md) for runtime and multi-node launch details. Before changing the node count, review `policy.automodel_cfg.expert_parallel_size`, `policy.generation.vllm_cfg.tensor_parallel_size`, `policy.generation.vllm_cfg.expert_parallel_size`, and `policy.generation.colocated.resources.num_nodes` instead of changing `cluster.num_nodes` alone.

## Important Recipe Settings

- `policy.hf_config_overrides.quantization_config: null` clears quantization metadata on the generation engine so vLLM allocates BF16 weights for refit, while AutoModel still dequantizes the mixed MXFP8/NVFP4 base checkpoint from `config.json` into BF16 training weights during `from_pretrained`.
- `policy.automodel_cfg.moe_parallelizer.reshard_after_forward: true` reshards expert weights after each forward pass to bound activation and parameter memory across MoE layers at CP1.
- `policy.make_sequence_length_divisible_by: 128` aligns forward batches to the 128-token sparse-attention block size and HybridEP's 64-token chunks.
- The optimizer is Transformer Engine `FusedAdam` with `master_weights: true`, `store_param_remainders: true`, and BF16 moments; `policy.offload_optimizer_for_logprob: true` offloads optimizer states during log-probability computation.
- `async_rl.generation_fleet_health.refit_timeout_s: 900.0` accommodates full-parameter NCCL weight broadcast across 256 GPUs.
- `policy.generation.vllm_kwargs.language_model_only: true` selects text-only generation while `freeze_config` freezes the vision and audio towers; `enforce_eager: true` is used on vLLM.

## Reference Training Curves

The following 100-step reference curves were collected on 32 H100 nodes using the non-colocated BF16 AutoModel + BF16 vLLM baseline configuration (CP2/EP128 with periodic `DAPOMathAIME2024` validation) prior to migrating the recipe onto the SingleController runtime.

![MiniMax-M3.1-Flash GRPO training reward, validation accuracy, mean generated tokens per sample, generation KL error, gradient norm, and approximate entropy across 100 steps](../../../assets/minimax/minimax-m3.1-grpo-100steps.png)

## Known Limitations

- Only text-only GRPO with frozen vision and audio towers is covered; multimodal training and generation have not been validated.
- Sequences beyond the 4,096-token maximum total sequence length have not been validated.
- FP8 rollout generation (`precision: fp8`) is not part of the validated scope.
- Online validation, sequence packing, dynamic batching, Context Parallelism (`context_parallel_size > 1`), Pipeline Parallelism, MTP, and colocated execution are outside the validated AutoModel SingleController scope on `main`.
- Long-run convergence has not been established for this recipe.
