import json

import numpy as np
import pytest
from vc_reader.reader import ZarrWriter

from vesuvius.data.zarr_chunk_index import ENV_OVERRIDE_URL, build_chunk_occupancy


def test_sidecar_cache_hit_is_materialized_to_override(tmp_path, monkeypatch):
    array_path = tmp_path / "volume.zarr" / "0"
    array_path.mkdir(parents=True)
    (array_path / ".zarray").write_text(
        json.dumps(
            {
                "zarr_format": 2,
                "shape": [4, 4, 4],
                "chunks": [2, 2, 2],
                "dtype": "|u1",
                "compressor": None,
                "fill_value": 0,
                "order": "C",
                "filters": None,
                "dimension_separator": ".",
            }
        ),
        encoding="ascii",
    )
    (array_path / "0.0.0").write_bytes(b"non-empty")

    monkeypatch.setenv("VESUVIUS_CACHE_DIR", str(tmp_path / "cache"))
    first = build_chunk_occupancy(
        str(array_path),
        chunks=(2, 2, 2),
        shape=(4, 4, 4),
        use_cache=True,
    )
    assert first is not None
    assert (array_path / ".chunk_occupancy.npz").exists()

    override = tmp_path / "shared" / "chunk-occupancy.npz"
    monkeypatch.setenv(ENV_OVERRIDE_URL, str(override))
    second = build_chunk_occupancy(
        str(array_path),
        chunks=(2, 2, 2),
        shape=(4, 4, 4),
        use_cache=True,
    )

    assert second is not None
    assert second.shape == first.shape
    assert override.exists()


@pytest.mark.parametrize("version,shards", [(2, None), (3, None), (3, (8, 8, 8))])
def test_occupancy_of_every_layout(tmp_path, monkeypatch, version, shards):
    monkeypatch.setenv("VESUVIUS_CACHE_DIR", str(tmp_path / "cache"))
    path = tmp_path / "volume.zarr" / "0"
    writer = ZarrWriter.create(path, shape=(16, 16, 12), chunks=(4, 4, 4), dtype="u1", version=version, shards=shards)
    expected = np.zeros((4, 4, 3), dtype=bool)
    for chunk in ((0, 1, 2), (3, 0, 0), (3, 3, 2)):
        writer.write_chunk(chunk, np.ones((4, 4, 4), np.uint8))
        expected[chunk] = True

    for source in ("listed", "cached"):
        found = build_chunk_occupancy(str(path), chunks=(4, 4, 4), shape=(16, 16, 12))
        np.testing.assert_array_equal(found, expected, err_msg=source)
    assert (path / ".chunk_occupancy.npz").exists()
