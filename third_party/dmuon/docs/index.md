# DMuon

**Dedicated ownership for matrix optimizers on PyTorch DDP, FSDP2, and HSDP.**

*One owner. One Newton-Schulz. Zero optimizer all-gather.*

---

<div class="dmuon-hero" markdown>

DMuon assigns each matrix parameter to a single **owner rank**. The owner stores the full parameter, reduces gradients from peers, and runs Newton-Schulz alone — eliminating the all-gather and redundant compute of naive FSDP2+Muon.

Scale from a single node to multi-node HSDP clusters with a two-line API change. The 2D mesh, two-stage reduce, and async forward-hidden broadcast are all handled internally.

</div>

---

## What DMuon Can Do

??? abstract "LLM Pretraining — Llama, Qwen, Mistral on FSDP2/HSDP"

    Train transformer language models with Muon at near-AdamW cost.
    Dedicated ownership routes each projection parameter to a single owner;
    Newton-Schulz runs once per step with zero optimizer all-gather.
    Qwen2.5 (1.5B–7B) and Llama-3 (3B–8B) are example target architectures.

    ```python
    import dmuon
    from torch.distributed.fsdp import fully_shard

    dmuon.dedicate_params(
        model, mesh,
        predicate=lambda n, p: "proj" in n and p.ndim == 2,
    )
    for layer in model.layers:
        fully_shard(layer, mesh=mesh)
    fully_shard(model, mesh=mesh)

    optimizer = dmuon.Muon(model, lr=0.02, ns_steps=5, adamw_lr=1e-3)
    ```

??? abstract "Multi-Node HSDP — 2D mesh with async broadcast hiding"

    Scale beyond one node using a `(replicate, shard)` 2D device mesh.
    DMuon performs a two-stage gradient reduce (shard → replicate) and
    dispatches the post-step replicate broadcast on a dedicated CUDA stream,
    hiding it behind the next iteration's forward compute. Use synchronous
    mode when deterministic step boundaries are required for debugging.

    ```python
    hsdp = init_device_mesh(
        "cuda", (replicate_size, shard_size),
        mesh_dim_names=("replicate", "shard"),
    )
    dmuon.dedicate_params(
        model, hsdp["shard"],
        predicate=lambda n, p: "proj" in n and p.ndim == 2,
        replicate_mesh=hsdp["replicate"],
    )
    optimizer = dmuon.Muon(model, lr=0.02, replicate_async=True)
    ```

??? abstract "VLA and VLM — Vision-Language-Action and Vision-Language Models"

    DMuon's predicate-based selection works with any architecture.
    For VLMs and VLAs, start by applying the predicate to trainable attention
    and MLP projection layers that need Muon. Parameters not selected by the
    predicate, such as embeddings, frozen vision towers, or task heads, remain
    under standard FSDP2. If the vision encoder is trainable and uses
    compatible projection layers, include it by extending the predicate and hook
    boundaries.
    TP compatibility via Gram Newton-Schulz (O(d_model²) communication)
    keeps DMuon usable with column/row-parallel tensor parallelism.

??? abstract "MoE — Mixture-of-Experts with expert-parallel layouts"

    Hook boundaries can be set to align with expert modules using
    `hook_boundary_predicate`. Each expert's projection parameters are
    independently assigned to an owner rank; balanced partition ensures
    no single rank becomes a straggler across expert groups.

---

## Key Features

<div class="grid cards" markdown>

-   :material-server-network:{ .lg .middle } **HSDP Native**

    2D `(replicate, shard)` mesh with two-stage reduce and async
    forward-hidden broadcast. Single API change from 1D shard-only.

-   :material-layers-triple:{ .lg .middle } **DMuon-Z2 / DMuon-Z3**

    Mirror FSDP2's `reshard_after_forward` for Muon-target parameters.
    Z3 (default) is memory-optimal; Z2 saves one broadcast per layer.

-   :material-transit-connection-variant:{ .lg .middle } **Hook Boundary Control**

    `hook_boundary_predicate` decouples hook attachment from partition.
    Align exactly with your `fully_shard()` boundaries for any architecture.

-   :material-check-decagram:{ .lg .middle } **Synchronous and Asynchronous Modes**

    The HSDP implementation provides synchronous and asynchronous post-step
    communication paths; use the validation suite to check the selected mode.

-   :material-puzzle:{ .lg .middle } **FSDP2 Compatible**

    No modifications to FSDP2 internals. A lightweight monkey-patch
    makes `fully_shard()` skip dedicated params automatically on import.

-   :material-scale-balance:{ .lg .middle } **Apache 2.0**

    Permissive license. Use in research or production without restriction.

</div>

---

---

## Getting Started

<div class="grid cards" markdown>

-   :material-download:{ .lg .middle } **Installation**

    Install DMuon from source and verify your CUDA environment.

    [:octicons-arrow-right-24: Installation](getting-started/installation.md)

-   :material-rocket-launch:{ .lg .middle } **Quick Start**

    Running scripts for DDP-style, FSDP2, and HSDP — pick your topology.

    [:octicons-arrow-right-24: Quick Start](getting-started/quickstart.md)

-   :material-head-lightbulb:{ .lg .middle } **Core Concepts**

    Dedicated ownership, Z2/Z3 modes, hook boundaries, and HSDP design.

    [:octicons-arrow-right-24: Core Concepts](getting-started/concepts.md)

-   :material-server-network:{ .lg .middle } **HSDP Guide**

    Complete walkthrough: 2D mesh, async mode, and checkpointing.

    [:octicons-arrow-right-24: HSDP Guide](guides/hsdp.md)

</div>

---

DMuon builds on dedicated ownership pioneered by ZeRO-1 (Rajbhandari et al., 2020) and Distributed Shampoo (Shi et al., 2023). Gram Newton-Schulz kernel adapted from Dao et al., 2026.

GitHub: [X-Square-Robot/dmuon](https://github.com/X-Square-Robot/dmuon) &nbsp;·&nbsp; arXiv preprint: [TBD]
