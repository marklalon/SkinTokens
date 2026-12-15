"""A GPU worker owns one entire batch, including cancellation and cleanup."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from src.errors import GenerationError
from src.server import pipeline, stages
from src.server.stages import InferInput, pack, unpack
from src.server.worker import Cancellation, GenerationCancelled


@pytest.mark.parametrize("slots", [0, 1, 2, 3, 4])
def test_batch_width(monkeypatch, slots):
    monkeypatch.setenv("SKINTOKENS_BATCH_SLOTS", str(slots))
    assert pipeline.config.candidate_count(pipeline.config._batch_slots()) == (slots or 1)


class FakeDecoder:
    def __init__(self):
        self.active = 0
        self.started = []
        self.on_step = None

    def insert_batch(self, keys, inputs_embeds, start_tokens, skeleton_only=False):
        assert skeleton_only and not self.active
        self.started.append(list(keys))
        self.active = len(keys)
        self.steps = 0

    def step(self):
        if self.on_step:
            self.on_step()
        self.steps += 1
        if self.steps % 10:
            return []
        self.active -= 1
        return [SimpleNamespace(key=self.active, generated_ids=torch.tensor([self.active]))]

    def reset(self):
        self.active = 0


class FakeModel:
    device = "cpu"

    def prepare_prompts(self, vertices, normals, cls, skeleton_only=False):
        assert skeleton_only
        return [dict(inputs_embeds=v, start_tokens=[10]) for v in vertices]

    def generate(self, vertices, normals, **kwargs):
        assert kwargs["skeleton_only"] and kwargs["only_ids"]
        assert len(vertices) == 4
        return [SimpleNamespace(output_ids=torch.tensor([10, i])) for i in range(4)]

    def detokenize_skeleton(self, ids):
        i = ids[-1]
        if i == 0:
            raise GenerationError("missing EOS")
        if i == 2:
            raise ValueError("bad token")
        return SimpleNamespace(joints=np.array([[0, 0, 0], [i, 0, 0]]),
                               parents=[-1, 0 if i == 1 else 1], joint_names=["a", "b"])


@pytest.fixture
def worker(monkeypatch):
    decoder = FakeDecoder()
    monkeypatch.setattr(pipeline.state, "candidate_count", 4)
    monkeypatch.setattr(pipeline.state, "decoder", decoder)
    monkeypatch.setattr(pipeline.state, "model", FakeModel())
    monkeypatch.setattr(pipeline.state, "release_pending", False)
    monkeypatch.setattr(pipeline.config, "FAST_DECODE", False)
    return decoder


def run(cancel, progress=None, skeleton_only=False):
    cloud = np.zeros((4, 8, 3), np.float32)
    return unpack(pipeline.run_job(dict(seed=7, skeleton_only=skeleton_only),
                                   pack(InferInput(cloud, cloud, "test")), cancel, progress))


@pytest.mark.parametrize("skeleton_only", [True, False])
@pytest.mark.parametrize("fallback", [True, False])
def test_one_batch_keeps_partial_results_in_seed_order(worker, monkeypatch, skeleton_only, fallback):
    assert pipeline.SERVICE.serve is None
    if fallback:
        monkeypatch.setattr(pipeline.state, "decoder", None)
    events = []
    rows = run(Cancellation(), events.append, skeleton_only)
    assert [row.index for row in rows] == [0, 1, 2, 3]
    assert [row.error for row in rows] == ["missing EOS", None, "bad token",
                                            "invalid skeleton hierarchy"]
    assert rows[1].joints[1, 0] == 1
    assert not worker.active
    if not fallback:
        assert worker.started == [[0, 1, 2, 3]]
    progress = [e["progress"] for e in events]
    assert progress == sorted(progress) and progress[-1] == 85
    with pytest.raises(GenerationError, match="no valid skeleton"):
        stages.select_candidate([rows[0], rows[2]], None)


@pytest.mark.parametrize("failure", [GenerationCancelled, RuntimeError])
def test_request_failure_releases_all_rows_for_next_job(worker, failure):
    cancel = Cancellation()

    def interrupt():
        if failure is GenerationCancelled:
            cancel.cancel()
        else:
            raise RuntimeError("device failure")

    worker.on_step = interrupt
    with pytest.raises(failure):
        run(cancel)
    assert worker.active == 0
    worker.on_step = None
    assert run(Cancellation())[1].error is None
    assert worker.started == [[0, 1, 2, 3]] * 2


def test_selected_row_keeps_its_seed_index_and_uses_cpu_mesh(worker):
    rows = run(Cancellation())
    mesh = SimpleNamespace(vertices=np.zeros((3, 3)), faces=np.array([[0, 1, 2]]),
                           cls="test", path="input.glb")
    selection = stages.select_candidate(rows[::-1], mesh)
    assert selection.index == 1
    assert selection.asset.vertices is mesh.vertices
    assert selection.asset.parents.tolist() == [-1, 0]
    assert selection.asset.skin is None


def test_skeleton_checkpoint_keeps_transformer_layout_and_strips_only_vae():
    from src.server.spec import _skeleton_checkpoint

    weights = {"transformer.model.embed_tokens.weight": torch.empty(32, 8),
               "transformer.lm_head.weight": torch.empty(31, 8),
               "vae.model.decoder.weight": torch.empty(8),
               "mesh_encoder.weight": torch.empty(8)}
    with pytest.raises(ValueError, match="vocabulary"):
        _skeleton_checkpoint(weights)
    weights["transformer.lm_head.weight"] = torch.empty(32, 8)
    assert _skeleton_checkpoint(weights) == {"skeleton_vocab_size": 32}
    assert len(weights) == 3 and "mesh_encoder.weight" in weights


def test_fallback_prewarm_is_skeleton_only_and_uses_configured_width(worker, monkeypatch):
    calls = []
    monkeypatch.setattr(pipeline, "_get_fast_decode_compile_config", lambda: None)
    monkeypatch.setattr(pipeline, "_set_llm_attention", lambda *args: None)

    def predict(batch, **kwargs):
        assert kwargs["skeleton_only"] and not kwargs["make_asset"]
        assert batch["generate_kwargs"]["only_ids"]
        calls.append(batch["vertices"].shape[:2])

    monkeypatch.setattr(pipeline.state.model, "predict_step", predict, raising=False)
    pipeline._prewarm_fast_decode()
    assert calls == [(1, 4), (1, 4)]
