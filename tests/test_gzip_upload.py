import gzip

import pytest

from src.errors import InputError
from src.server import stages


def test_prepare_decodes_gzip_once(monkeypatch):
    raw = b"glTF" + bytes(range(256)) * 200
    monkeypatch.setattr(stages.config, "MAX_UPLOAD_BYTES", len(raw))
    monkeypatch.setitem(stages.STAGES, "prepare", lambda source, *_: (source, None))
    for header, data in [({}, raw), ({"upload_encoding": "gzip"}, gzip.compress(raw))]:
        result = stages.run_job(dict(seed=7, stage="prepare", suffix=".glb", **header),
                                data, stages.Cancellation())
        assert stages.unpack(result["infer"]) == stages.Upload(raw, "input.glb")


def test_bounded_gzip_rejects_bad_or_oversized_streams(monkeypatch):
    monkeypatch.setattr(stages.config, "MAX_UPLOAD_BYTES", 512)
    valid = gzip.compress(b"a" * 512)
    for data in (b"invalid", valid[:-1], valid + b"junk", valid * 2,
                 valid[:-8] + bytes(8)):
        with pytest.raises(InputError, match="gzip"):
            stages._decode_gzip(data)
    with pytest.raises(InputError, match="size limit"):
        stages._decode_gzip(gzip.compress(b"a" * 1_000_000))
