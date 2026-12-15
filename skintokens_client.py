"""SkinTokens / TokenRig WebSocket client — stream progress and save a rigged GLB.

Example:
    python skintokens_client.py --input assets/character.glb --output out.glb
    python skintokens_client.py --input model.glb --server 127.0.0.1:8087

Through MotionCrossOL's relay (``--server https://<site>/relay/rig``) it needs a
signed-in MotionCross user's access token: ``--access-token``, or the
``SKINTOKENS_ACCESS_TOKEN`` environment variable.

By default the server sends a rig payload (skeleton and skin only, several
times smaller than a GLB) and this client adds it to the input file: the output
is the input GLB/glTF (as a GLB) with its node structure, materials, textures
and UVs kept, plus the skeleton and skin. That needs NumPy, SciPy and this
repository's ``src`` package next to the script. ``--output-format glb`` asks
for the server's GLB instead (the skinned mesh only, no materials; served only
with SKINTOKENS_ENABLE_GLB_OUTPUT=1) and needs only ``websockets``.
"""
import argparse
import asyncio
import copy
import json
import os
import sys
import time
from contextlib import suppress
from pathlib import Path


def _websocket_url(server: str) -> str:
    base = server.rstrip("/")
    if base.startswith("https://"):
        base = "wss://" + base[len("https://"):]
    elif base.startswith("http://"):
        base = "ws://" + base[len("http://"):]
    elif not base.startswith(("ws://", "wss://")):
        base = "ws://" + base
    return base + "/ws/generate"


class ProgressDisplay:
    """Render progress in place on a terminal, or as lines when redirected."""

    def __init__(self, width: int = 30):
        self.width = width
        self.last_length = 0
        self.active = False

    def update(self, percent: int, step: str, elapsed: float | None = None) -> None:
        percent = max(0, min(100, int(percent)))
        filled = round(self.width * percent / 100)
        bar = "#" * filled + "-" * (self.width - filled)
        elapsed_text = f"  {elapsed:.1f}s" if elapsed is not None else ""
        line = f"[client] [{bar}] {percent:3d}%  {step}{elapsed_text}"

        if sys.stdout.isatty():
            sys.stdout.write("\r" + line.ljust(self.last_length))
            sys.stdout.flush()
            self.last_length = max(self.last_length, len(line))
            self.active = True
        else:
            print(line)

    def finish(self) -> None:
        if self.active:
            print()
            self.active = False


def _sample_output_path(output_path: str, sample_index: int, total_samples: int) -> str:
    if total_samples <= 1:
        return output_path
    path = Path(output_path)
    return str(path.with_name(f"{path.stem}_{sample_index}{path.suffix or '.glb'}"))


def _split_result(frame: bytes, sizes) -> list[bytes]:
    """The samples of a result frame, sliced by the ``done`` message's
    ``payload_sizes``, which must add up to its length."""
    if (not isinstance(sizes, list) or not sizes
            or any(type(size) is not int or size < 0 for size in sizes)):
        raise RuntimeError(f"server sent no usable payload_sizes: {sizes!r}")
    if sum(sizes) != len(frame):
        raise RuntimeError(f"result frame has {len(frame)} bytes, but its samples "
                           f"add up to {sum(sizes)}")
    samples, start = [], 0
    for size in sizes:
        samples.append(frame[start:start + size])
        start += size
    return samples


def _error_text(message: dict) -> str:
    """An ``error`` message for the user, with its ``code`` when it has one."""
    text = message.get("message") or "unknown server error"
    code = message.get("code")
    return f"[{code}] {text}" if code else text


def _write(path: str, data: bytes) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "wb") as f:
        f.write(data)


def _minimal_glb_for_rig(file_data: bytes) -> bytes:
    """Keep only mesh positions, triangle indices and scene structure.

    The server regenerates normals from the mesh and does not use materials,
    textures, UVs, vertex colors, animation, or existing skin weights. Preserve
    node/mesh/primitive indices and the hierarchy because rig payloads use that
    layout to verify that the client is applying them to the same mesh.
    This is an internal upload representation for our scene reader, not a
    standalone renderable asset: skin attributes and ignored primitive data
    are omitted, while skin markers and primitive slots remain for alignment.
    """
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    try:
        from src.rig_package.glb_io import Builder, Document
    except ImportError as exc:
        raise RuntimeError(f"minimizing the upload needs this repository's src package ({exc})") from exc

    document = Document(file_data, name="input.glb")
    source = document.data
    extension = "EXT_mesh_gpu_instancing"
    if (extension in source.get("extensionsUsed", [])
            or extension in source.get("extensionsRequired", [])
            or any(extension in node.get("extensions", {}) for node in source.get("nodes", []))):
        raise ValueError(f"{extension} is not supported; expand mesh instances before importing")
    builder = Builder()
    data = builder.data
    data["asset"] = copy.deepcopy(source["asset"])

    # Keep transforms, mesh references, names, and the skin marker used by the
    # scene reader to identify bind-pose meshes. Drop unrelated node data.
    node_keys = ("name", "mesh", "skin", "children", "matrix", "translation", "rotation", "scale")
    data["nodes"] = []
    for node in source.get("nodes", []):
        slim_node = {key: copy.deepcopy(node[key]) for key in node_keys if key in node}
        data["nodes"].append(slim_node)
    if "skins" in source:
        data["skins"] = [
            {key: copy.deepcopy(skin[key]) for key in ("name", "joints", "skeleton") if key in skin}
            for skin in source["skins"]
        ]
    # An absent/empty scenes list makes the reader traverse all root nodes.
    # Do not replace that fallback with a scene containing no roots.
    data["scenes"] = copy.deepcopy(source.get("scenes", []))
    data["scene"] = source.get("scene", 0)

    meshes = []
    for mesh in source.get("meshes", []):
        primitives = []
        for primitive in mesh.get("primitives", []):
            mode = primitive.get("mode", 4)
            if mode not in (4, 5, 6):
                # Lines and points are ignored by the server. Keep their slot
                # so triangle primitive indices in the rig payload stay exact.
                primitives.append({"mode": mode})
                continue

            if "KHR_draco_mesh_compression" in primitive.get("extensions", {}):
                raise ValueError("KHR_draco_mesh_compression meshes are not supported; "
                                 "export the GLB without Draco compression")
            attributes = primitive.get("attributes", {})
            if "POSITION" not in attributes:
                raise ValueError("glTF primitive without POSITION is not supported")
            positions = document.accessor(attributes["POSITION"]).astype("float32")
            position_accessor = builder.accessor(positions, "VEC3", bounds=True)
            slim_primitive = {"attributes": {"POSITION": position_accessor}}
            if "indices" in primitive:
                indices = document.accessor(primitive["indices"]).astype("uint32")
                slim_primitive["indices"] = builder.accessor(
                    indices, "SCALAR", component=5125, target=34963
                )
            if "extensions" in primitive:
                # Preserve unsupported geometry markers so the server reports
                # the same actionable error instead of silently changing it.
                slim_primitive["extensions"] = copy.deepcopy(primitive["extensions"])
            if "mode" in primitive:
                slim_primitive["mode"] = mode
            primitives.append(slim_primitive)
        slim_mesh = {key: copy.deepcopy(mesh[key]) for key in ("name",) if key in mesh}
        slim_mesh["primitives"] = primitives
        meshes.append(slim_mesh)
    data["meshes"] = meshes

    for key in ("extensionsUsed", "extensionsRequired"):
        if key in source:
            data[key] = copy.deepcopy(source[key])
    return builder.to_bytes()


def _rebuilder(file_data: bytes, filename: str, auto_ground: bool = True):
    """A function turning a rig payload into ``file_data`` rigged: the input
    file with the skeleton and skin added, its materials, textures and node
    structure kept. With ``auto_ground`` the model is also moved so its bottom
    sits on Z=0.

    The input is parsed once (as the server parsed the upload) for all samples.
    """
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    try:
        from src.rig_package.glb_io import apply_rig, load_scene
        # apply_rig imports SciPy lazily, for primitives without rig rows, so
        # probe it here where the failure can still be explained.
        import scipy.spatial  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(
            f"applying the rig needs NumPy, SciPy and this repository's src package ({exc}); "
            "or pass --output-format glb if the server serves GLBs"
        ) from exc
    scene = load_scene(file_data, name="input" + Path(filename).suffix.lower())
    return lambda payload: apply_rig(scene, payload, auto_ground=auto_ground)


async def _run(args) -> None:
    try:
        import websockets
    except ImportError as exc:
        raise RuntimeError(
            "missing dependency 'websockets'; install it with: pip install websockets"
        ) from exc

    skeleton_only = getattr(args, "skeleton_only", False)
    ws_url = _websocket_url(args.server)
    with open(args.input, "rb") as f:
        file_data = f.read()

    filename = os.path.basename(args.input)
    upload_data = file_data
    if Path(filename).suffix.lower() == ".glb" and args.output_format == "rig":
        upload_data = _minimal_glb_for_rig(file_data)
        print(f"[client] minimized GLB upload: {len(file_data)} -> {len(upload_data)} bytes "
              f"({100 * len(upload_data) / max(1, len(file_data)):.1f}%)")

    payload = {
        "filename": filename,
        "seed": args.seed,
        "output": args.output_format,
    }
    if args.num_samples != 1:  # Legacy servers only.
        payload["num_samples"] = args.num_samples
    if skeleton_only:
        payload["skeleton_only"] = True
    if getattr(args, "species", None):
        payload["species"] = args.species
    if token := getattr(args, "access_token", None):
        payload["auth"] = {"access_token": token}
    # Parsed before connecting, so an input that cannot be rigged fails early.
    rebuild = _rebuilder(file_data, filename, args.auto_ground) if args.output_format == "rig" and not skeleton_only else None

    progress = ProgressDisplay()
    started_at = time.monotonic()
    print(f"[client] connecting {ws_url}")
    try:
        async with websockets.connect(
            ws_url,
            # Rigged GLBs grow with the mesh (about 70 bytes per vertex).
            max_size=1024 * 1024 * 1024,
            open_timeout=args.timeout,
            # GLB data barely compresses; deflating it costs seconds. Rig
            # payloads arrive compressed already.
            compression=None,
        ) as ws:
            try:
                await ws.send(json.dumps(payload))
                await ws.send(upload_data)
            except websockets.ConnectionClosed:
                # The server refused the request while it was still uploading:
                # its error frame has arrived and is read below.
                pass

            payload_sizes = None  # of the result frame, from the done message
            result_format = args.output_format
            try:
                async for raw_message in ws:
                    if isinstance(raw_message, bytes):
                        samples = _split_result(raw_message, payload_sizes)
                        for index, sample in enumerate(samples):
                            sample_output = _sample_output_path(args.output, index, len(samples))
                            if result_format == "rig":
                                glb = rebuild(sample)
                                print(f"[client] received {len(sample)} bytes (rig payload); "
                                      f"added the rig to the input ({len(glb)} bytes GLB)")
                            else:
                                glb = sample
                            _write(sample_output, glb)
                            print(f"[client] saved {len(glb)} bytes -> {sample_output}")
                        return

                    message = json.loads(raw_message)
                    stage = message.get("stage", "unknown")

                    if stage == "queued":
                        if message.get("queued"):
                            print("[client] queued; waiting for the GPU")
                        else:
                            print("[client] GPU is available; starting generation")
                    elif stage == "processing":
                        progress.update(
                            message.get("progress", 0),
                            message.get("step", "processing"),
                            message.get("elapsed_sec"),
                        )
                    elif stage == "done":
                        payload_sizes = message.get("payload_sizes")
                        result_format = message.get("format", args.output_format)
                        if skeleton_only and result_format != "skeleton":
                            raise RuntimeError("server did not return a skeleton")
                        if result_format not in ("rig", "glb", "skeleton"):
                            raise RuntimeError(f"server sent an unknown format {result_format!r}")
                        if result_format == "rig" and rebuild is None:
                            rebuild = _rebuilder(file_data, filename, args.auto_ground)
                        progress.update(100, "complete", message.get("elapsed_sec"))
                        progress.finish()
                        if message.get("seed") is not None:
                            print(f"[client] seed {message['seed']} (pass --seed to reproduce)")
                        quality = message.get("quality") or {}
                        if quality.get("confidence") == "low":
                            review = "skeleton" if skeleton_only else "skeleton and skin weights"
                            print(f"[client] Low confidence. Check the {review} before use.",
                                  ", ".join(quality.get("warnings", [])))
                        # The result frame with every sample follows the done message
                        continue
                    elif stage == "cancelled":
                        raise asyncio.CancelledError(message.get("message"))
                    elif stage == "error":
                        raise RuntimeError(_error_text(message))
                    else:
                        print(f"[client] server stage: {stage}")
            except asyncio.CancelledError:
                with suppress(Exception):
                    await asyncio.shield(ws.send(json.dumps({"type": "cancel"})))
                raise

            raise RuntimeError("WebSocket closed before the result was received")
    finally:
        progress.finish()
        print(f"[client] request elapsed: {time.monotonic() - started_at:.2f}s")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="SkinTokens / TokenRig WebSocket client with live progress"
    )
    parser.add_argument("--input", required=True, help="Input 3D file path (GLB/GLTF)")
    parser.add_argument(
        "--output",
        default=None,
        help="Output GLB path (default: outputs/<input_name>_skined.glb)",
    )
    parser.add_argument("--server", default="127.0.0.1:8087", metavar="HOST:PORT",
                        help="Server IP or hostname and port (default: 127.0.0.1:8087)")

    parser.add_argument("--num-samples", type=int, choices=(1,), default=1,
                        help="Compatibility option. The server delivers one result.")
    parser.add_argument("--seed", type=int, default=None,
                        help="Seed for point sampling (default: random, printed after the run)")

    parser.add_argument("--skeleton-only", action="store_true", help="Request joint hierarchy JSON in input coordinates")
    parser.add_argument("--species", help='Body plan and variant, e.g. "Winged, Fluttering"')
    parser.add_argument("--output-format", choices=("rig", "glb"), default="rig",
                        help="What the server sends: 'rig' (default), the skeleton and skin, "
                             "added here to the input file (materials and textures kept); "
                             "'glb', the server's skinned-mesh-only GLB (served only with "
                             "SKINTOKENS_ENABLE_GLB_OUTPUT=1)")
    parser.add_argument("--auto-ground", action=argparse.BooleanOptionalAction, default=True,
                        help="Move the rigged model so its bottom sits on Z=0 (default: on; "
                             "--no-auto-ground keeps the model in place; needs --output-format rig, "
                             "as the server's GLB is always grounded)")
    parser.add_argument("--access-token", default=os.environ.get("SKINTOKENS_ACCESS_TOKEN"),
                        help="Access token of a signed-in MotionCross user, needed through the "
                             "site's relay (default: SKINTOKENS_ACCESS_TOKEN)")
    parser.add_argument("--timeout", type=int, default=30, help="Connection timeout seconds")
    args = parser.parse_args()
    if args.skeleton_only and args.output_format == "glb":
        parser.error("--skeleton-only returns JSON and cannot be combined with --output-format glb")
    if not args.auto_ground and args.output_format == "glb":
        parser.error("--no-auto-ground needs --output-format rig (the server's GLB is always grounded)")

    if args.output is None:
        input_name = os.path.splitext(os.path.basename(args.input))[0]
        args.output = (f"outputs/{input_name}_skeleton.json" if args.skeleton_only
                       else f"outputs/{input_name}_skined.glb")

    try:
        asyncio.run(_run(args))
    except KeyboardInterrupt:
        print("\n[client] cancelled", file=sys.stderr)
        raise SystemExit(130)
    except Exception as exc:
        err_msg = str(exc).strip()
        if not err_msg:
            err_msg = f"{type(exc).__name__} (no detail – check server logs)"
        print(f"[client] error: {err_msg}", file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
