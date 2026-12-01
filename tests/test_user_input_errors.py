"""A request the user got wrong is an ``InputError``, which the server answers
with its message and logs as a warning without a failure dump; any other failure
is the server's. The bundled clients report why a request was refused."""
import argparse
import asyncio
import base64
import json
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient

import load_test
import serve
import skintokens_client
from src.errors import GenerationError, InputError
from src.rig_package.glb_io import Builder, InputLimits, load_scene, write_skinned_glb
from src.rig_package.glb_io.scene import prepare_skinned_rig

LIMITS = InputLimits()
TRIANGLE = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], "<f4")


def triangle_doc(vertices=TRIANGLE) -> dict:
    data = np.asarray(vertices, "<f4").tobytes()
    return {
        "asset": {"version": "2.0"},
        "buffers": [{"byteLength": len(data),
                     "uri": "data:;base64," + base64.b64encode(data).decode()}],
        "bufferViews": [{"buffer": 0, "byteLength": len(data)}],
        "accessors": [{"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3"}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}}]}],
        "nodes": [{"mesh": 0}],
        "scenes": [{"nodes": [0]}],
    }


def load(doc, limits=LIMITS):
    return load_scene(json.dumps(doc).encode(), name="input.gltf", limits=limits)


def _set(*path, value):
    def mutate(doc):
        for key in path[:-1]:
            doc = doc[key]
        doc[path[-1]] = value
    return mutate


@pytest.mark.parametrize("mutate", [
    _set("bufferViews", 0, "byteOffset", value=10**30),     # OverflowError
    _set("accessors", 0, "count", value=float("inf")),      # OverflowError
    _set("accessors", 0, "count", value=float("nan")),      # ValueError
    _set("accessors", 0, "type", value="VEC2"),             # NumPy's ValueError
    _set("accessors", 0, "componentType", value=1),         # KeyError
    _set("nodes", 0, "rotation", value=[0, 0, 0, 0]),       # SciPy's ValueError
    _set("asset", value={"version": "1.0"}),
], ids=["huge-offset", "inf-count", "nan-count", "vec2", "component", "zero-quat", "version"])
def test_every_unusable_file_is_an_input_error(mutate):
    doc = triangle_doc()
    mutate(doc)
    with pytest.raises(InputError):
        load(doc)


@pytest.mark.parametrize("data", [b"", b"glTF", b"\xff\xfe not json"])
def test_unreadable_bytes_are_an_input_error(data):
    for name in ("input.glb", "input.gltf"):
        with pytest.raises(InputError):
            load_scene(data, name=name, limits=LIMITS)


@pytest.mark.parametrize("key, value", [
    ("translation", [1]), ("translation", []), ("translation", ["1", "2", "3"]),
    ("translation", None), ("translation", [0, float("nan"), 0]), ("translation", [1e30, 0, 0]),
    ("translation", [10**400, 0, 0]), ("rotation", [0, 0, 1]), ("scale", [2]), ("scale", 2),
    ("matrix", [1.0] * 15), ("matrix", [10**400] * 16),
])
@pytest.mark.parametrize("referenced", [True, False])
def test_upload_node_transforms_must_be_bounded_numbers_of_the_gltf_size(key, value, referenced):
    doc = triangle_doc()
    if referenced:
        doc["nodes"][0][key] = value
    else:
        doc["nodes"].append({key: value})
    with pytest.raises(InputError, match=f"node {key} must be"):
        load(doc)


@pytest.mark.parametrize("extent", [1e-40, 0.0])
def test_a_mesh_too_small_to_normalize_is_refused(extent):
    """A subnormal extent used to reach the model as NaN."""
    with pytest.raises(InputError, match="zero extent"):
        load(triangle_doc(TRIANGLE.astype(np.float64) * extent))


def test_upload_vertex_positions_are_bounded():
    """Positions near the float32 maximum used to fail at export (LinAlgError)."""
    far = triangle_doc(TRIANGLE.astype(np.float64) * 1e37 + 3e38)
    with pytest.raises(InputError, match="vertex positions"):
        load(far)
    assert load(triangle_doc(TRIANGLE * 1e8)).vertex_count == 3
    assert load(triangle_doc(TRIANGLE * 1e10), limits=None).vertex_count == 3  # trusted


@pytest.mark.parametrize("normal, match", [
    ({"bufferView": 99, "componentType": 5126, "count": 3, "type": "VEC3"}, "Malformed glTF"),
    ({"componentType": 5126, "count": 3, "type": "VEC2"}, "matmul"),
    ({"componentType": 5126, "count": 2, "type": "VEC3"}, "NORMAL count"),
])
def test_unusable_normals_found_at_export_are_an_input_error(tmp_path, normal, match):
    doc = triangle_doc()
    doc["accessors"].append(normal)
    doc["meshes"][0]["primitives"][0]["attributes"]["NORMAL"] = 1
    scene = load(doc)
    rig = prepare_skinned_rig(scene, np.zeros((1, 3)), [-1], ["root"], np.ones((3, 1)))
    with pytest.raises(InputError, match=match):
        write_skinned_glb(scene, tmp_path / "out.glb", rig)


def test_a_bad_rig_is_not_blamed_on_the_input():
    scene = load(triangle_doc())
    with pytest.raises(ValueError) as caught:
        prepare_skinned_rig(scene, np.zeros((1, 3)), [5], ["root"], np.ones((3, 1)))
    assert not isinstance(caught.value, InputError)


def test_null_parameters_take_their_defaults():
    request = {"filename": None, "num_samples": None, "seed": None, "output": None}
    assert serve._request_filename(request) == "input.glb"
    params = serve._request_params(request)
    assert (params.num_samples, params.seed, params.output) == (1, None, "rig")
    with pytest.raises(InputError, match="num_samples"):
        serve._request_params({"num_samples": 9999})


@pytest.mark.parametrize("error, message, dumped", [
    (InputError("bad mesh"), "bad mesh", False),
    (GenerationError("no rig"), "no rig; request ", True),
    (ValueError("do not have faces"), "internal error (ValueError); request ", True),
])
def test_only_input_errors_are_the_users(monkeypatch, tmp_path, error, message, dumped):
    monkeypatch.setenv("SKINTOKENS_OUTPUT_ROOT", str(tmp_path))
    pool = SimpleNamespace(would_queue=lambda: False)
    monkeypatch.setattr(serve.state, "pool", pool)
    monkeypatch.setattr(serve.state, "cpu_pool", pool)
    monkeypatch.setattr(serve, "_admission_limit", lambda: 1)

    async def generate(*args, **kwargs):
        raise error

    monkeypatch.setattr(serve, "_generate", generate)
    with TestClient(serve.app).websocket_connect("/ws/generate") as ws:
        ws.send_json({"filename": "mesh.glb"})
        ws.send_bytes(b"glTF")
        answer = ws.receive_json()
        while answer["stage"] in {"queued", "processing"}:
            answer = ws.receive_json()
    assert answer["stage"] == "error" and answer["message"].startswith(message)
    assert bool(list(tmp_path.glob("dump/*/*"))) is dumped


class _RefusingSocket:
    """The server answered and dropped the connection during the upload."""

    def __init__(self):
        self.sent = 0

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return False

    async def send(self, data):
        import websockets

        self.sent += 1
        if self.sent == 2:
            raise websockets.ConnectionClosedError(None, None)

    async def __aiter__(self):
        yield json.dumps({"stage": "error", "message": "server busy: retry later"})


def test_client_reports_a_refusal_that_arrives_during_the_upload(monkeypatch, tmp_path):
    import websockets

    monkeypatch.setattr(websockets, "connect", lambda *args, **kwargs: _RefusingSocket())
    source = tmp_path / "mesh.gltf"
    source.write_text(json.dumps(triangle_doc()))
    args = argparse.Namespace(server="127.0.0.1:1", timeout=1, input=str(source), num_samples=1,
                              seed=None, output_format="glb", auto_ground=True,
                              output=str(tmp_path / "out.glb"))
    with pytest.raises(RuntimeError, match="server busy"):
        asyncio.run(skintokens_client._run(args))


def test_load_test_reports_a_refusal_that_arrives_during_the_upload(monkeypatch):
    import websockets

    monkeypatch.setattr(websockets, "connect", lambda *args, **kwargs: _RefusingSocket())
    row = asyncio.run(load_test.one_request("127.0.0.1:1", "mesh.glb", b"data", 1, "rig", 0.0))
    assert row["ok"] is False and row["error"] == "server busy: retry later"
