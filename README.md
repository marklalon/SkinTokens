<h1 align="center">SkinTokens: A Learned Compact Representation <br/> for Unified Autoregressive Rigging</h1>

<p align="center">
<a href="https://arxiv.org/abs/2602.04805"><img src='https://img.shields.io/badge/arXiv-2602.04805-b31b1b.svg?logo=arxiv' alt='arXiv'></a>
<a href="https://zjp-shadow.github.io/works/SkinTokens/"><img src='https://img.shields.io/badge/Project_Page-Website-green?logo=googlechrome&logoColor=white' alt='Project Page'></a>
<a href="https://huggingface.co/VAST-AI/SkinTokens"><img src='https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Model-blue' alt='HuggingFace Model'></a>
<a href="https://huggingface.co/spaces/VAST-AI/SkinTokens"><img src='https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Demo-yellow' alt='HuggingFace Demo'></a>
<a href="https://www.tripo3d.ai"><img src='https://img.shields.io/badge/Tripo-3D_Studio-ff7a00' alt='Tripo'></a>
</p>

<p align="center">
  <img src="assets/skintokens-teaser.png" width="100%" alt="TokenRig teaser: automated rigging with SkinTokens"/>
</p>

**SkinTokens** is a learned, compact, and discrete representation for skinning weights. Built on this representation, **TokenRig** is a unified autoregressive framework that models the entire rig, i.e., skeleton and skinning weights, as a single token sequence. Given an input 3D mesh, it generates a complete skeleton hierarchy and skin weights that can be directly imported into standard 3D pipelines for character animation and simulation.

This is the [marklalon/SkinTokens fork](https://github.com/marklalon/SkinTokens) of [VAST-AI-Research/SkinTokens](https://github.com/VAST-AI-Research/SkinTokens). The paper, project page, hosted demo and pretrained weights linked above belong to the upstream project; they do not describe or demonstrate this fork's serving behavior.

This fork focuses on inference: native GLB/glTF I/O without Blender, a WebSocket service with separate CPU/GPU workers and per-request batching, CUDA-graph decoding, and compact rig payloads that clients apply to the original asset while keeping its materials and textures. `demo.py` is CLI-only; the local Gradio UI has been removed. Training and GRPO launchers are not included.

SkinTokens is the successor to [UniRig](https://github.com/VAST-AI-Research/UniRig) (SIGGRAPH '25). While UniRig uses separate stages for skeleton prediction and skinning, SkinTokens unifies both into a single autoregressive sequence via learned discrete skin tokens.

## 🔮 Overview

The upstream method takes a **single 3D mesh** as input and autoregressively produces a skeleton hierarchy plus skinning weights in a single sequence. Its research pipeline has three stages (this repository provides inference with pretrained models):

1. **Learn SkinTokens** — An FSQ-CVAE compresses sparse skinning weights into a compact discrete vocabulary.
2. **Unified Autoregressive Modeling** — A Qwen3-0.6B-based Transformer generates the full rig as one sequence: skeleton tokens followed by SkinTokens.
3. **RL Refinement via GRPO** — Tailored geometric and semantic rewards (volumetric joint coverage, bone-mesh containment, skinning sparsity, deformation smoothness) refine the model for out-of-distribution assets.

<p align="center">
  <img src="https://zjp-shadow.github.io/works/SkinTokens/static/images/pipeline.png" width="100%" alt="TokenRig pipeline overview"/>
</p>

<p align="center">
  <img src="assets/compare-skin.jpg" width="100%" alt="Qualitative comparison of skinning prediction: TokenRig vs. Puppeteer vs. UniRig, with average L1 error maps"/>
</p>

<p align="center"><em>Qualitative comparison of skinning prediction. TokenRig produces clean, locally coherent influence maps that closely match the ground truth, while baselines suffer from "bleeding" artifacts across disconnected mesh parts.</em></p>

See the [project page](https://zjp-shadow.github.io/works/SkinTokens/) for the full teaser video and additional qualitative comparisons ([skeleton generation](https://zjp-shadow.github.io/works/SkinTokens/static/images/compare_rigging.png) and [impact of GRPO](https://zjp-shadow.github.io/works/SkinTokens/static/images/compare_grpo.png)).

## 📦 Installation

### Prerequisites
- **Hardware**: An NVIDIA GPU is recommended for inference and required for CUDA-graph decoding. VRAM use depends on the mesh, skeleton, worker count and active batch size; the upstream 14 GB requirement is not a measured minimum for this fork. A CPU fallback is available with `SKINTOKENS_DEVICE=cpu`, without CUDA acceleration.
- **Software**:
  - Python >= 3.11
  - A driver compatible with the installed PyTorch CUDA build (the commands below use CUDA 12.8). A local CUDA toolkit is needed when building CUDA extensions such as optional flash-attn.
  - [uv](https://docs.astral.sh/uv/) is recommended for managing dependencies.

### Installation Steps

1. Clone the repo:
    ```sh
    git clone https://github.com/marklalon/SkinTokens.git
    cd SkinTokens
    ```

2. Create a virtual environment and install PyTorch:
    ```sh
    uv venv --python 3.11
    source .venv/bin/activate
    uv pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
    ```

    > [!NOTE]
    > On Windows PowerShell, activate with `.\.venv\Scripts\Activate.ps1`. The CUDA build must be supported by your NVIDIA driver. Torchvision and torchaudio are not needed for inference.

3. Install dependencies:
    ```sh
    uv pip install -r requirements.txt
    ```

4. (Optional) Install [flash-attn](https://github.com/Dao-AILab/flash-attention):
    ```sh
    uv pip install flash-attn --no-build-isolation
    ```

    > [!NOTE]
    > flash-attn is optional. Without it, the LLM and VAE use PyTorch SDPA
    > (auto-detected). `SKINTOKENS_ATTN_IMPL=sdpa|eager|flash_attention_2` selects the LLM's standard attention backend; fast single-token decode has its own `SKINTOKENS_DECODE_ATTN` setting below.

5. Download pretrained models:
    ```sh
    python download.py --model
    ```

    By default this downloads the TokenRig and FSQ-CVAE checkpoints to `experiments/`, and the Qwen3-0.6B config/tokenizer files to `models/Qwen3-0.6B/` (not the separate Qwen model weights). The downloader places these under `SKINTOKENS_MODEL_ROOT` when set; `SKINTOKENS_EXPERIMENTS_DIR` changes checkpoint lookup, not the download destination.

## 🤖 Pretrained Models

The fork uses the upstream pretrained models on [Hugging Face](https://huggingface.co/VAST-AI/SkinTokens):

| Model | Description | Download |
| --- | --- | --- |
| `articulation_xl_quantization_256_token_4` | TokenRig autoregressive rigging model, trained on ArticulationXL 2.0 + VRoid Hub + ModelsResource and refined with GRPO (**recommended**) | [Download](https://huggingface.co/VAST-AI/SkinTokens/tree/main/experiments/articulation_xl_quantization_256_token_4) |
| `skin_vae_2_10_32768` | FSQ-CVAE (SkinTokens) — skin-weight tokenizer used to encode and decode skinning weights | [Download](https://huggingface.co/VAST-AI/SkinTokens/tree/main/experiments/skin_vae_2_10_32768) |

## 💡 Usage

### Hugging Face Space Demo

The upstream [Hugging Face Space](https://huggingface.co/spaces/VAST-AI/SkinTokens) is linked for reference. It runs independently of this fork.

### WebSocket Server and Python Client

> **Stage 3 of the [inference refactor](docs/inference-refactor.md)** returns one
> rig by default. The GPU generates skeleton candidates. A CPU worker repairs
> and ranks all valid candidates, computes bone heat weights for the selected
> skeleton and checks deformation.
> Use `--skeleton-only` to skip skinning and receive JSON. The offline
> `demo.py` uses the server's CPU binder for repaired hierarchies, verified
> independent wing panels and fluttering wings. Other rigs use model weights.

When separate, paired mesh components provide reliable cross sections, the
repair stage checks thin legs and independent wing panels individually.
It retains supported forks and fits new joints to the length and bends of
missing or damaged paths. On a verified bilateral mesh it can also graft
missing branches from a supported wing fork. The repair log identifies
these edits as `complete_legs`, `complete_panels` and `mirror_fan`. Fused wings
with no predicted fork on either side still depend on the model.

The server and `demo.py` automatically check for four standing legs under
an extra pair of outstretched arms or wings. This requires no `species` tag.
Two horizontal cross sections must show stable left/right pairs at two
distinct positions along the body. The detector assumes Z up and X lateral
in model space. Folded wings, raised feet and rotated poses can miss this check.

With at least two batch slots, the detector reserves half the rows (rounded
down) for a cropped body view. The default batch has two full views and two
body views. The model decodes all four together. Only full views can be
exported. A body view can supply missing leg branches at a nearby trunk
joint (`merge_regional_legs`). A third cross section can guide the last joint
of a short shin. Overlapping terminal tail chains can be reduced to one
(`prune_overlapping_tail`). The CPU binds the original mesh and limits leg
weights on the lateral limbs. Severe stretch triggers a comparison with
another complete rig from the same batch when available.

For this crop, `quality.regional_legs` reaches four when all legs match
and the skeleton extends past both sides of the crop.
If no complete skeleton is available, check `incomplete_regional_coverage`
in the warnings. Slots 0 and 1 keep single-view inference. For detected
meshes, the offline CLI runs one skeleton batch per requested output.

With three or more batch slots, a separate rider and mount are checked
first. The detector groups whole mesh instances around an upright rider
and checks contact with the back between two hanging legs. It traces
connected leg surfaces from the ground to the underside of the mount
below the seat. Toes that join in this gap count as one foot. It can use
paired feet, spread wings, or both. A mount's crest or wings may extend
above the rider. One full view is kept for fallback, one row samples the
mount, and the remaining rows sample the rider. The two parts are bound
independently and joined at a central ancestor of the matched limbs.
For a `merge_rider` result, `quality.regional_legs` and
`quality.regional_wings` count matched foot and wing targets. A flying
mount can have two matched wings and zero standing feet. A rider and
mount fused into one mesh instance cannot use this split.

Each verified independent wing panel takes weights only from its own
branch. The assignment includes both layers of a double-sided membrane and
all UV seam copies. Forewings and hindwings can rotate independently.

Pass `--species "Winged, Fluttering"` to either Python CLI or send
`"species": "Winged,Fluttering"` in the WebSocket header for the MotionBackend
fluttering layout. Each recognized wing has at most a root and one terminal
child (`limit_fluttering`). Ranking uses the full wing span. After ranking,
`place_wing_helpers` places an unskinned control 40% of the way from the root
to the measured tip. Each matched panel is rigidly bound to its own root.
For wings without a panel guide, the control length is estimated from surface
samples along the decoded wing direction. Other species and requests without
species retain the general branching rules and within-panel blending.

```sh
python serve.py
```

The server listens on port 8087 by default. `GET /health` reports readiness and supported output formats, and `GET /limits` reports the configured request limits. Both support cross-origin browser reads without credentials. `WS /ws/generate` accepts generation requests. There is no browser UI or REST generation endpoint. After the model finishes loading, run the client in another terminal:

Health `status` is `"ok"` while requests can be admitted and `"busy"` when `admitted >= max_admitted` (both HTTP 200). It returns `"loading"` with HTTP 503 while the worker pools are unavailable. The separate `working` boolean indicates active generation work (`active_jobs > 0`), even when there is still queue capacity. In `pool` and `cpu_pool`, `working` is the number of workers running a job.

```sh
python skintokens_client.py --server 127.0.0.1:8087 --input examples/giraffe.glb --output results/giraffe.glb
python skintokens_client.py --server 127.0.0.1:8087 --input examples/giraffe.glb --skeleton-only --output results/giraffe.json
```

The client needs `websockets` (included via `uvicorn[standard]`), NumPy, SciPy and this repository's `src` package, but no PyTorch or GPU on the client machine. By default it requests a compact rig payload and adds the rig to the original asset, preserving materials and textures. For GLB inputs it uploads a reduced geometry-only representation; the original file stays on the client for reconstruction.

### Command Line

```sh
# Rig a single model
python demo.py --input examples/giraffe.glb --output results/giraffe.glb

# Recursively process a directory, keeping relative paths under results/
python demo.py --input examples/ --output results/

# Joint hierarchy only, in the original scene coordinates
python demo.py --input examples/ --output results/ --skeleton-only --no-auto-ground
```

Standalone `demo.py` skips decoder and grammar compilation for one-shot runs.
It still uses the GPU and KV cache. Server warmup and imported `demo.run_rig`
keep their configured decode settings.

`demo.py` exports a skinned-mesh-only `.glb`, without materials or textures. For a single file, the default output is `outputs/{input_name}_bind.glb`; specify an explicit output directory for directory inputs. Multiple samples add `_0`, `_1`, etc. to the output stem. Both the CLI and Python client ground the result by default; pass `--no-auto-ground` to preserve placement (the client requires `--output-format rig` for this option).

### Skeleton-only inference

Pass `skeleton_only=True` to `model.predict_step(batch, make_asset=True, skeleton_only=True)` or use `--skeleton-only` with either Python CLI. The predicted asset has no skin. Each JSON file contains parallel arrays of `joint_names`, `parents` (zero-based indices, -1 for roots), and `joints` (world-space XYZ positions in glTF units, `up_axis` is Y). The local demo grounds the skeleton by default. Use `--no-auto-ground` to match the server, which preserves input placement for skeletons.

For WebSocket requests send `"skeleton_only": true` and omit `output`. The done message reports `"format": "skeleton"` and each sample in the binary frame is UTF-8 JSON.

The optional `done.quality` object contains the skeleton `score` (0–100), `confidence`
(`high`, `medium`, or `low`), `warnings`, `repaired`, and a list of accepted
`repairs`. Rig and GLB responses include `quality.skin` with the fraction of
vertices using fallback weights, proxy and solve failure counts, and sampled
stretch and cross-influence measurements. These checks can lower confidence.
The Python client warns on low confidence and still saves the result. Thresholds
are provisional. CPU ray queries use `embreex` from `requirements.txt`.

Inputs may be `.glb` or `.gltf`. Local CLI input can reference adjacent resources; server uploads and the Python client require embedded geometry buffers, since only one file is sent. Embed images as well for a self-contained result. Existing skins are ignored during generation. Only triangle geometry is processed (triangle strips/fans are triangulated); points and lines are ignored during inference, and files without triangles are rejected. Geometry I/O is native Python/NumPy/SciPy (`src/rig_package/glb_io`) — Blender (`bpy`) is not required, and FBX is not supported (convert FBX to GLB first). Draco/meshopt-compressed GLBs and the `EXT_mesh_gpu_instancing` extension are not supported; expand instances before importing.

### Docker (NVIDIA GPU)

The image is self-contained: the `Dockerfile` copies the project source and the
model checkpoints (`experiments/`, `models/`) into the image at build time.
Run `python download.py --model` on the host before building. The default base
image, `torch-runtime:2.11.0-cu128-py3.11`, must also be available locally or
from your registry; this repository does not build it. The image contains only
the service runtime, not `demo.py`, the client or `examples/`. Logs and failure
dumps live on the `skintokens-outputs` Docker volume; generated results are sent
to clients and saved by the client.

```powershell
# Build and start the service
docker compose build
docker compose up -d
```

The image is based on `torch-runtime:2.11.0-cu128-py3.11` (PyTorch 2.11 + CUDA
12.8 + Triton preinstalled). Override it with `$env:SKINTOKENS_BASE_IMAGE`.

Check `http://127.0.0.1:8087/health`, then run the client on the host:

```powershell
python skintokens_client.py --server 127.0.0.1:8087 `
  --input examples/giraffe.glb --skeleton-only --output results/giraffe.json
```

For local Python execution, paths can be overridden with `SKINTOKENS_MODEL_ROOT`,
`SKINTOKENS_EXPERIMENTS_DIR`, and `SKINTOKENS_DATA_ROOT`. This also makes saved
checkpoint references such as `experiments/...` portable between host training
and containers.

Each request delivers one result. The server sets the candidate count.
CUDA cache release is enabled. To disable it for a one-off container:

```powershell
docker compose run --rm --service-ports -e SKINTOKENS_EMPTY_CACHE_AFTER_INFERENCE=0 skintokens
```

Stop the existing service before using `--service-ports`. For the regular
service, edit `environment` in `docker-compose.yml` or use a Compose override.
Only values written as `${...}` in the Compose file inherit host environment
variables; settings such as fast decode, cache release and `shm_size` are
currently literal values.

The server runs each request in three stages on two pools of worker
processes: a CPU worker parses the upload and samples its point clouds, a GPU
worker generates skeleton candidates, and a CPU worker exports the result. The CPU and GPU
stages of different requests overlap: while one request is on the GPU, the
next is parsed and the previous one exported. Each GPU worker has its own copy
of the model; `SKINTOKENS_WORKERS` (default 1) sets the number of GPU workers
**on each visible GPU** (pinned round-robin). `SKINTOKENS_CPU_WORKERS`
(default 0 = twice the GPU workers) sets the number of CPU workers, which load
no model and see no GPU. A request waiting for a stage queues (exports ahead of
new parses; then by the priority [the relay](#accounts-and-credits) gives it,
else in FIFO order) and receives `queue_ahead` heartbeats. Each GPU
worker holds its own model weights and KV caches; memory use grows with active
candidate rows. Measure concurrent throughput on your hardware with:

```powershell
python load_test.py run --output-format skeleton --server http://127.0.0.1:8087 --concurrency 4 --requests 12 --out "$env:TEMP/skintokens-after.json"
python load_test.py compare "$env:TEMP/skintokens-before.json" "$env:TEMP/skintokens-after.json"
```

Save a baseline report as `skintokens-before.json` in the same temporary
directory before changing the server configuration and running the comparison.

CPU workers compile the Numba bone-distance kernel at startup and reuse the
full mesh's surface samples during skeleton scoring. If compilation is
unavailable, scoring uses SciPy. For skinning, symmetric diffusion blocks
with at least 1,024 rows use CHOLMOD through CVXOPT. Smaller or asymmetric
blocks use SuperLU, which also retries a block if CHOLMOD fails.

A GPU worker runs one request at a time. `SKINTOKENS_BATCH_SLOTS` sets the
number of candidate point clouds drawn from that request (1–4, default 4).
The CUDA decoder prefills them together, then replays graphs sized to the
remaining rows. Free rows stay unused until the next request. With fast
decode off or no CUDA decoder, Transformers generates the same number of
candidates in one batch. Legacy `SKINTOKENS_BATCH_SLOTS=0` selects a single
candidate via Transformers. Health reports the width in `candidate_count`
and the total request capacity of ready GPU workers in `pool.slots`.

`SKINTOKENS_FUSE_SKELETON=1` (default) captures additional CUDA graphs with
combined QKV and gate/up projections for Qwen3 skeleton decoding. Prefill
and the local demo keep their original operators. The extra graphs and
packed weights increase startup time and GPU memory use.

With `SKINTOKENS_FAST_DECODE_BACKEND=inductor` (the Compose default), the
step is compiled before it is captured: startup takes longer, but each step
can run faster than the unfused path. Compose keeps the compile cache in the
output volume (`TORCHINDUCTOR_CACHE_DIR`, `TRITON_CACHE_DIR` under
`/data/outputs/cache`), so only the first start compiles in full. Standalone Python defaults to
`SKINTOKENS_FAST_DECODE_BACKEND=cudagraphs`, which does not require Triton.

> [!NOTE]
> Candidate seeds derive from the request seed and row index. For comparisons,
> keep batch width, backend, hardware and library versions fixed. Changes to
> floating-point rounding can alter greedy token choices.

With fast decode on (the default) each decode step replays a CUDA graph, and
these switches control the rest of the step (defaults shown; set them to
compare or to fall back):

| Variable | Default | Effect |
|---|---|---|
| `SKINTOKENS_DECODE_ATTN` | `triton` (`math` without Triton) | Decode attention over the static cache: `triton` skips unfilled cache blocks, `math` uses tensor operations over the whole cache (fused with inductor), and `sdpa` uses PyTorch SDPA. |
| `SKINTOKENS_GPU_GRAMMAR` | `1` | Enforce the rig-token grammar with GPU state tensors instead of copying the sequence to the CPU every token. |
| `SKINTOKENS_GRAMMAR_COMPILE` | `1` with CUDA + Triton | Fuse the grammar step (state update and logit mask) into one compiled function. |
| `SKINTOKENS_DEFERRED_STOP` | `1` | Check for the end of generation one step late on CUDA, so the host never waits for the GPU between tokens. |
| `SKINTOKENS_DETERMINISTIC` | `0` | Enable deterministic kernels at a performance cost. Keep the same execution path when comparing seeds. |

`/dev/shm` can be adjusted with
the `shm_size` field in `docker-compose.yml` (currently `1gb`); there is no
`SKINTOKENS_SHM_SIZE` interpolation in the supplied Compose file.

> [!NOTE]
> This public repository currently contains no training launcher or training
> configuration, and both published model classes leave `training_step()`
> unimplemented. The image includes Lightning but only copies inference runtime
> files and does not bind-mount the source. Training requires additional code,
> configuration and an appropriate image or explicit source mount.

### Generation Parameters

Decoding is fixed to greedy single-beam search: there are no top-k, top-p,
temperature, repetition-penalty or beam settings. The only randomness is where
points are sampled on the input mesh, and that is controlled by the seed.
The sampler keeps the checkpoint's point budget. It reserves local samples
for sparse paired wing surfaces and groups of thin legs when the mesh provides
enough evidence. This can change the result of a seed from an older build.
`demo.py` takes the sampling parameters below; `skintokens_client.py` and the
WebSocket API take those and `output`, the result format:

| Parameter | Default | Description |
| --- | --- | --- |
| `--skeleton-only` (WebSocket `skeleton_only`) | false | Export JSON and skip skinning. Online GPU decoding always stops at the skeleton EOS. |
| `--species` (WebSocket `species`) | unset | Comma-separated body plan and variant. Only `Winged, Fluttering` limits wings to two joints. |
| `--num-samples` (WebSocket `num_samples`) | 1 | The server accepts only 1 for compatibility. The offline demo can still generate multiple samples. |
| `--seed` (WebSocket: `seed`) | random | Seed for point sampling, in `[0, 2**63)`. Without it a random seed is printed by the CLI/client and returned in every server `done` message. Exact rig reproducibility also depends on deterministic kernels, the execution path and batching, as described above. |
| `--output-format` (WebSocket: `output`) | `rig` | What the server sends: `rig`, a rig payload that the client turns into the uploaded file with the skeleton and skin added (see [Server Results: Rig Payloads](#server-results-rig-payloads)); or `glb`, the server's skinned-mesh-only GLB, served only with `SKINTOKENS_ENABLE_GLB_OUTPUT=1`. |

### GLB Weight Encoding

GLB exports use normalized 16-bit integer skin weights by default (8 bytes per
vertex for four influences, versus 16 bytes with float32). Integer weights sum
exactly to 65535 per vertex before decoding, avoiding weight-sum drift during
skinning. Python callers of `transfer_rigging`, `GlbParser.export_asset`, or
`export_skinned_glb` can set `weight_bits=16` (default) or `32` for float32 weights.
`do_not_normalize=True` (`normalize=False` in `export_skinned_glb`) always
keeps float32 weights to preserve the supplied sums. Total file savings depend
on geometry and index sizes.

### Server Results: Rig Payloads

Most of a rigged GLB is the input's own positions, normals and triangles,
which the client already has. So the server returns a **rig payload** by default:
just the skeleton and the per-vertex joint influences, with the binary arrays
zlib-compressed. Payload size depends on the asset. It uses the same four
influences and normalized 16-bit weights as the default server GLB export,
without an additional lossy compression step. The client adds the rig to its
original asset, preserving data that the server's skinned-mesh-only GLB drops.

| Client | How |
| --- | --- |
| Python | `skintokens_client.py` does it by default. In code: `apply_rig(uploaded_bytes, payload, name="input.glb")` from `src.rig_package.glb_io` returns the input as a GLB with the rig added. (`build_glb` with the same arguments returns the server's GLB instead, byte for byte.) |
| three.js | [`clients/threejs/skintokens-rig.js`](clients/threejs/skintokens-rig.js): `await applyRigPayload(gltf, await decodeRigPayload(payload))` turns the meshes `GLTFLoader` loaded from the uploaded file into `SkinnedMesh`es on the new skeleton. |

`apply_rig` preserves the input's node hierarchy, materials, textures, UVs,
animation data, extensions and extras while replacing its skin bindings.
Preserved animations are not retargeted to the generated skeleton. Embedded `.gltf`
buffers move into the GLB's binary chunk, with their bytes unchanged. It only
adds the following:
- **Skeleton:** an armature node holding the joints, added to the default scene.
- **Skins:** each inverse bind matrix includes the mesh node's placement, so vertex data is left as stored. glTF ignores a skinned mesh node's own transform. Skins of the input that no node refers to any more are dropped.
- **`JOINTS_0`/`WEIGHTS_0`:** added to every primitive of the rigged meshes, replacing existing joint/weight attributes (including additional influence sets). Points and lines take the influences of their nearest rigged vertex.
- **Mesh copies:** a mesh used by several nodes gets one copy per extra node, sharing its geometry, so each use can have its own weights.
- **Static props** are excluded from skeleton inference and skinning. When they share a node with a rigged mesh, the exporter moves them to a separate unskinned node.

The Python API `apply_rig` defaults to `auto_ground=False`; the Python CLI
client passes `auto_ground=True` unless `--no-auto-ground` is set. The three.js
helper preserves placement unless passed `{ ground: true }`. Grounding applies
the payload's world-space shift (Y-up in glTF) to the scene roots and armature.
The glTF validator may warn `NODE_SKINNED_MESH_NON_ROOT` or
`NODE_SKINNED_MESH_LOCAL_TRANSFORMS` for preserved transformed hierarchies;
the inverse bind matrices account for mesh placement.

**Protocol.** The request header names the format: `{"filename": ..., "output": "rig"}`.
`output` defaults to `"rig"`, and `/health` lists the formats the server
supports in `output_formats`. The whole GLB (`"output": "glb"`) is served only
when the server sets `SKINTOKENS_ENABLE_GLB_OUTPUT=1`; any other request is
refused before its upload.

The current server sends one `done` message followed by one binary message.

```
server -> {"stage": "done", "num_samples": 1, "payload_sizes": [1200],
           "payload_size": 1200, "format": "rig", "seed": 7, …}
server -> <binary rig payload>
```

- With `"accept_result_chunks": true`, rig results larger than 256 KiB include
  `payload_chunks` in `done`. Concatenate that many binary messages in order
  before splitting samples. Discard incomplete results. Without this field,
  read one binary message.
- `payload_sizes` has one entry per sample, in sample order; `payload_size` is
  their sum and the frame's length.
- The payloads are joined as they are, without an archive or extra header; each
  is a complete rig payload (or GLB). Check that the sizes add up to the frame's
  length, then slice it.
- By default the message size limit must cover the whole batch (the Python client
  accepts 1 GiB).
- Clients written for one frame per sample still work with one sample, but not
  with more.

### Accounts and Credits

MotionCrossOL bills the jobs in its relay (MotionCrossOL
`docs/refactor-relay-billing.md`): it reserves a request's cost in its own
ledger before the request reaches this server, keeps the reservation alive
while it runs, commits it once it has passed the result on, and releases it
otherwise. The server makes no call to the site and checks no token; it only
verifies that a request came from the relay, and applies the queue priority and
the per-user limits the relay's headers give it.

| Variable | Default | Meaning |
|---|---|---|
| `SKINTOKENS_ACCESS` | `relay` | `open` serves every request directly, free and without sign-in (development and self-hosting only). |
| `SKINTOKENS_RELAY_SECRET` | unset | The `rig` backend's key from the website's `/admin` (shown once), which the relay signs its requests with; at least 16 characters. To serve several regions from one backend, list each region's key separated by commas (`mcxsk_a…,mcxsk_b…`): a request signed with any of them is accepted. A secret: set it in the environment or a `.env` file, never in the image or the Compose file. The old `SKINTOKENS_SERVICE_KEY` value works as it. |
| `SKINTOKENS_RELAY_MAX_SKEW_SEC` | `300` | How far a signature's time may be from this server's clock (30–3600). Run NTP on both sides. |
| `SKINTOKENS_ALLOWED_IPS` | unset | Addresses and CIDR ranges that may connect at all (comma- or space-separated), e.g. the website's outgoing addresses; unset, any. Applies in either mode; an invalid entry stops the server at startup. |

The server starts only with `SKINTOKENS_RELAY_SECRET`, or with
`SKINTOKENS_ACCESS=open` and no secret; both, neither, or an invalid value
stops it at startup. The settings of the old charges API
(`SKINTOKENS_BILLING`, `SKINTOKENS_SITE_URL`, `SKINTOKENS_SERVICE_KEY`,
`SKINTOKENS_SITE_TIMEOUT_SEC`, `SKINTOKENS_CHARGE_HEARTBEAT_SEC`) are no longer
read; a warning names any still set.

Unless access is open, clients never reach the server directly: the website
relays their requests after checking who is asking, and signs each, the
WebSocket handshake included:

| Header | Value |
|---|---|
| `X-MCX-Time` | Unix seconds |
| `X-MCX-User` | The site's user id |
| `X-MCX-Client-IP` | The client's address as the site resolved it |
| `X-MCX-Priority` | The request's queue rank, higher first (jobs) |
| `X-MCX-Charge` | The site's charge id, for the log (jobs) |
| `X-MCX-Credits` | The credits reserved, for the log (jobs) |
| `X-MCX-Signature` | Hex HMAC-SHA256 of the canonical string with `SKINTOKENS_RELAY_SECRET` |

The canonical string joins with a newline: `mcx-relay-v1`, the method (`GET`,
or `WS` for a handshake), the path with its query, then the time and the other
headers in the order above, an absent one as empty. A request without a valid
signature, or signed more than `SKINTOKENS_RELAY_MAX_SKEW_SEC` from this
server's clock, is refused before it reaches an endpoint (HTTP 401
`{"error":"relay_required"}`; a WebSocket handshake gets HTTP 403). So is a
job handshake whose `X-MCX-Charge` was already seen within the window: one
reservation runs one job. Only `GET /health` from the server's own host (the
container's health check) needs no signature. The `X-MCX-*` values are read
only from a verified request: the log and the per-address upload limit then
use the relayed address, and the per-user limits count per relayed user.
`SKINTOKENS_ALLOWED_IPS` can also restrict the addresses that may connect (or
use a firewall); behind a TLS proxy on the same host, set `FORWARDED_ALLOW_IPS`
so that uvicorn takes the client from `X-Forwarded-For`. When the website and
the server are in different regions, serve the server over HTTPS. With
`SKINTOKENS_ACCESS=open`, clients connect directly (development) and `X-MCX-*`
headers are ignored.

The relay charges `WS /ws/generate` as operation `rig` with batch
`num_samples`, and commits once it has passed on the result frame that follows
`done`; an `error` or `cancelled` message, or any other end, releases it.
Refusals of the account (`auth_required`, `insufficient_credits`,
`batch_limit`, `concurrency_limit`, `rate_limited`, `account_suspended`) come
from the relay before the server hears of the request. The relay passes the
header on without the client's access token; a direct client's `auth` is taken
out on receipt, unread, so no log or failure dump keeps it. The request's log
line ends with `op=rig charge=… credits=… priority=… user=…`, or has
`access=open`.

**Request limits.** Before opening the WebSocket, clients can query `GET /limits`.
The JSON response reports effective integer values using the environment variable
names with the `SKINTOKENS_` prefix removed.
`MAX_UPLOAD_MB` is measured in MiB (1 MiB = 1,048,576 bytes).
`INPUT_MAX_NODES`, `INPUT_MAX_VERTICES`, `INPUT_MAX_FACES`,
`INPUT_MAX_MESH_INSTANCES`, and `INPUT_MAX_PRIMITIVES` are geometry counts.
CPU skinning uses the same cumulative vertex and triangle limits as upload
validation. Compose defaults both to 1,000,000. Large connected components
use a simplified diffusion graph followed by smoothing on the input mesh.
The response also includes `MAX_NUM_SAMPLES`, `HEADER_TIMEOUT_SEC`,
`UPLOAD_TIMEOUT_SEC`, and `MAX_QUEUE`. Use `/health` for
current admission status and total admission capacity (`max_admitted`).
Only requests whose upload has arrived count against it: a request still
uploading holds an upload slot instead, at most `SKINTOKENS_MAX_UPLOADING`
(default 16) in all and `SKINTOKENS_USER_MAX_UPLOADING` (2) per user, or per
client address in open access. At most `SKINTOKENS_MAX_PENDING_CONNECTIONS`
(64) connections may be waiting to send their header. Refusals by these limits
are `server busy` errors with `"busy": true`, except a user over their own upload
limit, who gets `code` `too_many_requests`.
Successful responses may be cached for 5 minutes.
If an input limit is misconfigured, `/limits` returns HTTP 500 with
`input limits are unavailable`. The configuration details are logged on the server.

**Rejected input and errors.** A request or upload the server cannot use
(invalid parameters, a malformed or unsupported file) is answered with an `error`
message that says why, and logged as a warning without a failure dump. Any other
failure is logged as an error with a dump, and the client gets only the error
type and the request id, or, when the model produced no usable rig, the reason.
A `null` `filename` or generation parameter takes its default, like an omitted
one. In uploads, node transforms must be finite numbers of the glTF size
(`translation` and `scale` 3, `rotation` 4, `matrix` 16), and neither their
values nor world-space vertex positions may exceed 1e9 in magnitude. In server
code, raise `src.errors.InputError` for any new rejection of a user's input: a
plain `ValueError` counts as a server failure.

**Format** (version 1, little-endian; full spec in
[`rig_payload.py`](src/rig_package/glb_io/rig_payload.py)). The container is
laid out like a GLB: `"TRRG"`, `u32 version`, `u32 total length`, then a JSON
chunk and a BIN chunk.
- **JSON chunk:**
  - `format` (`"tokenrig"`) and `version` (`1`).
  - `joint_names`, `parents` (`-1` for roots), and `joint_heads`, which are bind-pose heads in glTF world space (Y-up).
  - `ground_offset`, the shift the server applies to meshes and joints together to put the model on the ground.
  - `vertex_count`, and `influences` (4).
  - The byte ranges of the two arrays, and `bin.compression`, which is `zlib` (RFC 1950, which browsers call `"deflate"` in `DecompressionStream`).
  - `layout`.
- **BIN chunk:** two row-major `(vertex_count, 4)` arrays: `joint_indices` (`uint8`, or `uint16` above 256 joints) and `joint_weights` (normalized `uint16`, each row summing to 65535).

The optional header field `static_ranges` lists pairs `[first_row, count]` in layout order.
Each range covers one complete primitive. Its normalized rows are placeholders for
older clients, which will attach the part to the root. The Python and three.js
decoders clear these rows and keep the primitive outside the skin.

Rows follow `layout`, which spells out the vertex order:
- The default scene's mesh nodes, depth-first.
- Within each node, its triangle primitives in order. Each primitive's `index` is its position in the glTF mesh's `primitives` list; points, lines and primitives without triangles are skipped.
- A mesh used by several nodes appears once per node.
- `skinned_input` marks nodes that were skinned in the input. The server used their vertices as stored and ignored their node transform.

Clients check `layout` against their own copy of the file and reject mismatched
layouts. This is not a content hash: two different files with the same layout
can pass the check. Apply a payload only to the asset used for its request.

### Troubleshooting

- **Missing checkpoints/config**: Run `python download.py --model` before local inference or a Docker build. Check path overrides if models are stored elsewhere.
- **Docker base image unavailable**: Provide the default `torch-runtime:2.11.0-cu128-py3.11` image or set `SKINTOKENS_BASE_IMAGE` to a compatible Linux image with PyTorch, CUDA and Triton installed.
- **Client rejected / still loading**: Check `/health` and server logs. Compose limits uploads to 32 MiB and samples to 4 by default; standalone defaults are 64 MiB and 1 sample. Geometry limits are configured by `SKINTOKENS_INPUT_*` (see [`limits.py`](src/rig_package/glb_io/limits.py)).
- **External glTF buffers rejected**: Embed buffers or convert the asset to a self-contained GLB before sending it to the service.
- **Need materials/textures in the output**: Use `skintokens_client.py` with the default `--output-format rig`. Local `demo.py` and server `output=glb` export only the skinned mesh.

## 🙏 Acknowledgements

- [UniRig](https://github.com/VAST-AI-Research/UniRig) — the predecessor to this work.
- [Qwen3](https://github.com/QwenLM/Qwen3) — the LLM architecture used by the TokenRig autoregressive backbone.
- [Michelangelo](https://github.com/NeuralCarver/Michelangelo) — 3D shape encoder.
- [3DShape2VecSet](https://github.com/1zb/3DShape2VecSet) — shape-representation backbone used by the FSQ-CVAE.
- [FSQ](https://arxiv.org/abs/2309.15505) — Finite Scalar Quantization, the discretization scheme behind SkinTokens.
- [GRPO (DeepSeekMath)](https://arxiv.org/abs/2402.03300) — the policy-optimization method used for RL refinement.
- [Tripo](https://www.tripo3d.ai) — the 3D generative studio from Tripo, a broader context for this line of work.

We sincerely appreciate the contributions of these excellent projects and their authors. We believe open source helps accelerate research, lower barriers to innovation, and make progress more accessible to the broader community.

## License

This project is licensed under the [MIT License](LICENSE).

## 📜 Citation

If you find this work helpful, please consider citing our paper:

```bibtex
@article{zhang2026skintokens,
  title   = {SkinTokens: A Learned Compact Representation for Unified Autoregressive Rigging},
  author  = {Zhang, Jia-Peng and Pu, Cheng-Feng and Guo, Meng-Hao and Cao, Yan-Pei and Hu, Shi-Min},
  journal = {arXiv preprint arXiv:2602.04805},
  year    = {2026}
}
```
