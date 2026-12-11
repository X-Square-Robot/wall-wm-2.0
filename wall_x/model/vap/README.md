# VAP unified joint self-attention

Opt-in `model_type: vap`, architecture `vap.qwen_joint_ivava.v2`.
The legacy `model_type: vap` public training path is removed. Components shared
by VAP's model and training classes live under `runtime/`; they do not expose
a separate legacy model registration.

## Model contract

- Frozen Qwen3.5 (online or versioned raw cache) -> trainable projector -> Text.
- Video width 3072, Action width 1024; independent Video/Action flow timesteps.
- One joint self-attention per block, not condition-joint followed by legacy
  self-attention and text cross-attention. The old cross-attention, text bridge
  and GlobalTimeAnchor are removed from this model's registered parameters.
- Logical sequence: `[Text; Memory; I; A0; V0; A1; V1]`. Physical V/A packing
  is delegated to the original layout. Robust-A0 clean/noisy/robust routing is
  preserved, not approximated by a simple triangular mask.
- Text/valid Memory/I form a bidirectional condition prefix. All generated V/A
  branches see valid Text; prefix queries cannot read ANY generated labels.
- Text has separate Q/K/V/O copied from Wan's self-attention at initialization.
  Text shares the Video-width FFN and uses Video AdaLN at fixed clean time 0.
  Video and Action retain their independent diffusion-time modulation.
- Updated text hidden states are explicit block outputs and next-block inputs,
  including gradient checkpointing. They are not a mutable side-channel.
- Qwen and VAE are frozen; the projector and joint Text/Video/Action backbone
  are trainable. Text predictions do not introduce a new training loss.

## 4D RoPE

Axes stay `(chunk_start, local_time, height, width)` — not camera coordinates.
Camera identity remains a separate embedding. No existing Memory/I/A/V position
is shifted or recalculated. Memory keeps its real negative relative age.

For N valid Qwen tokens, text positions are:
`(-N,0,0,0), ..., (-1,0,0,0)`. Padding positions are zero and masked.
N is the actual valid length, independent of padded capacity. Text Q/K use
exactly the existing 4D RoPE implementation and frequency allocation.
This is a symbolic ordered text lane, not a physical history timestamp.
Its coordinates may overlap memory age; the text projector/type embedding and
separate projections identify the modality. No claim of disjoint coordinates
or empirical superiority is made.

## Memory / Flex / GC

Missing history and padding keys are invisible. Invalid query rows retain only
a self-edge to avoid an empty softmax; their hidden outputs are zeroed each
block. Structural Flex BlockMasks cache only the base layout, text capacity and
device; per-sample validity is an immutable forward-local score_mod snapshot.
A single layout is reused across all blocks and through GC backward.
Memory can read I/Text in VAP's condition prefix, unlike legacy read-only
Memory. The physical memory age encoding itself is unchanged.

## Initialization / compatibility

Fresh runs initialize from the configured Wan2.2 base. No pretrain VAP checkpoint
is required. Hybrid-v1 and old VAP checkpoints are NOT exact-resume compatible:
architecture/text-position contracts fail explicitly rather than dropping keys.
Same-version checkpoints may resume subject to existing data/optimizer checks.
The default VAP wrapper run name includes `jointv2` to avoid old output paths.
VAP materializes independent Video Q/K/V `nn.Linear` parameters when
converting a packed-QKV Wan base. Runtime QKV fusion remains available, but the
parameters must stay separate under DMuon: orthogonalizing one packed `[3D,D]`
matrix is not the same update as orthogonalizing three `[D,D]` matrices, and
packed FQNs cannot restore the original per-projection optimizer state.

The legacy action prefix-KV capture/decode API is explicitly unsupported. Use
full-forward calls with explicit Qwen validity; serving integration/cached decode
needs a separate audit. XM/SOAR and legacy open-loop validation remain rejected.

## Validation

CPU tests cover one-attention topology, multi-layer text propagation, padding
and history perturbation invariance, generated-label isolation, original
robust-A0 submatrix equality, unchanged Memory/A/V RoPE inputs, GC output/gradient
equivalence, unique parameter ownership, real packed training/loss integration,
and DMuon hook-boundary coverage. CUDA Flex-vs-SDPA forward/backward is included
as an optional GPU test. These tests do not establish multi-node throughput or
full-size GPU memory fit. Test commands and current results belong in the
validation procedure rather than this model-contract document.
