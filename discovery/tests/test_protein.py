"""Disk integration, registration scope and authenticated marker acquisition."""

import numpy as np
import pytest

from arborst import acquire
from arborst.common import sha, writej
from discovery import protein, protein_checked, protein_tiles
from discovery import protein_ranges as streams


def brute(x, y, r, z, valid):
    n, used = 0, []
    for i in range(-10, z.shape[0] + 10):
        for j in range(-10, z.shape[1] + 10):
            if (j + 0.5 - x) ** 2 + (i + 0.5 - y) ** 2 <= r * r:
                n += 1
                if 0 <= i < z.shape[0] and 0 <= j < z.shape[1] and valid[i, j]:
                    used.append(z[i, j])
    if not (0 <= y < z.shape[0] and 0 <= x < z.shape[1] and valid[int(y), int(x)]):
        return np.nan, 0.0
    return (np.mean(used) if len(used) >= n * 0.8 else np.nan), len(used) / n


def test_fractional_disk_ownership_and_clipping():
    rng = np.random.default_rng(20261220)
    z = rng.integers(0, 65536, (29, 24), dtype=np.uint16)
    valid = rng.random(z.shape) >= 0.12
    points = rng.uniform([-2, -1], [25, 30], (62, 2))
    points[:4] = [(0, 0), (4.5, 3.5), (12.5, 19.5), (24.01, 7.5)]
    origin = np.array([200.0, -43.0])
    values, support = protein.measure_disks(points + origin, origin, valid, {"signal": z}, batch_size=7)
    for r in protein.RADII:
        truth, expected = np.array([brute(x, y, r, z, valid) for x, y in points]).T
        np.testing.assert_allclose(values[r]["signal"], truth, equal_nan=True)
        np.testing.assert_allclose(support[r], expected)


def test_threshold_handles_boundary_and_zero_signal():
    points = np.array([(7.5, 7.5), (7.5, 8.5)])
    valid = np.ones((16, 16), bool)
    valid[8, 7] = False
    z = np.zeros_like(valid, dtype=np.uint16)
    vals, qc = protein.measure_disks(points, [0, 0], valid, {"z": z}, radii=(1,))
    assert qc[1].tolist() == [0.8, 0.0]
    assert vals[1]["z"][0] == 0 and np.isnan(vals[1]["z"][1])


def test_shift_coordinates_are_physical_and_row_order_is_preserved():
    y, x = np.indices((184, 184), dtype=np.uint16)
    z = x + 100 * y
    pts = np.array([[84.5, 90.5], [110.5, 72.5], [83.5, 41.5]])
    tbl = protein.measurements(pts, [0.0, 0.0], np.ones(z.shape, bool), {"cd3e": z, "cd45": z * 2})
    assert np.array_equal(tbl.cell_id, [0, 1, 2])
    assert np.array_equal(tbl.cd3e, [9084, 7310, 4183])
    assert np.array_equal(tbl.cd3e, tbl.cd3e_r2) and np.array_equal(tbl.cd3e, tbl.cd3e_r6)
    assert (tbl.cd3e_s1 - tbl.cd3e == 40).all()
    assert (tbl.cd3e_s2 - tbl.cd3e == -40).all()
    assert (tbl.cd3e_s3 - tbl.cd3e == 4000).all()
    assert tbl.cd3e_s4.isna().tolist() == [False, False, True]
    assert (tbl.cd45 == 2 * tbl.cd3e).all()


def test_bad_grids_and_missing_signal():
    pts = np.array([[2.0, 2.0]])
    with pytest.raises(ValueError):
        protein.measure_disks(pts, [0, 0], np.ones((4, 4), bool), {"z": np.ones((4, 4))})
    with pytest.raises(ValueError):
        protein.measure_disks(
            pts, [0, 0], np.ones((4, 4), bool), {"z": np.ones((2, 3), dtype=np.uint16)}
        )
    with pytest.raises(ValueError):
        protein.channel_stats(np.ones((4, 4), np.uint16), np.zeros((4, 4), bool))


def test_channel_extremes():
    z = np.array([[65535, 0, 1], [65535, 0, 7]], dtype=np.uint16)
    stats = protein.channel_stats(z, np.array([[1, 0, 0], [1, 1, 1]], bool))
    assert (stats["pixels"], stats["saturated"], stats["zero"]) == (4, 2, 1)


def test_private_cache_switch_never_changes_header_and_restores_on_failure():
    original = streams.q.RAW
    scan = streams.SCANS[0]
    header = streams.q.header(scan)
    with pytest.raises(RuntimeError), streams.private_ranges():
        assert streams.q.header(scan) == header
        assert streams.q.RAW == streams.CACHE / "raw"
        p = streams.q.partpath({"scan": scan, "ifd": 78, "start": 4985, "level": 1})
        assert p.is_relative_to(streams.CACHE)
        with pytest.raises(ValueError), streams.private_ranges():
            pytest.fail("Unexpected nested cache switch")
        raise RuntimeError("Expected test interruption")
    assert streams.q.RAW == original
    assert streams.q.header(scan) == header
    with pytest.raises(ValueError):
        streams.schedule(scan, "CD45RO")


def test_tiled_cover_uses_exact_box(monkeypatch):
    monkeypatch.setattr(streams.q, "range_rows", lambda run: run)
    assert streams.overlaps((0, 512), [0, 1023.75, 999, 1500])
    assert not streams.overlaps((0, 512), [0, 1024.0, 999, 1500])
    assert not streams.overlaps((512, 1024), [0, 0, 999, 1024.0])
    assert streams.overlaps((512, 1024), [0, 0, 999, 1024.25])


def test_transfer_error_rejected():
    protein_checked.check_payload(b"clean binary contents")
    with pytest.raises(ValueError):
        protein_checked.check_payload(b"compressed<Error><Code>ConnectionClosedException")


def test_transport_recovery_requires_agreeing_repeats(tmp_path, monkeypatch):
    scan = streams.SCANS[1]
    monkeypatch.setattr(streams, "CACHE", tmp_path)
    monkeypatch.setattr(protein_tiles, "ROOT", tmp_path / "audit")
    row = {"scan": scan, "level": 1, "ifd": 106, "start": 0, "end": 7}
    src = {"url": "local fixture", "etag": "same-tag", "remote_size": 200}
    with streams.private_ranges():
        bad = streams.q.partpath(row)
    bad.parent.mkdir(exist_ok=True, parents=True)
    bad.write_bytes(b"<Error>")
    item = {"row": row, "original": sha(bad), "errors": [1]}

    def copy(idx, buf):
        path = protein_tiles.ROOT / "repeat" / scan / str(idx) / bad.name
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_bytes(buf)
        writej(acquire.receipt(path), {**src, "sha256": sha(path), "start": 0, "end": 7, "bytes": 7})
        item[f"repeat{idx}"] = {"path": str(path), "sha256": sha(path), "errors": []}

    copy(1, b"good123")
    copy(2, b"changed")
    with pytest.raises(ValueError, match="No consensus"):
        protein_checked.replacement(item, src)
    copy(2, b"good123")
    old, new = protein_checked.replacement(item, src)
    previous = streams.q.partpath
    with protein_checked.use_checked({old: new}):
        assert streams.q.partpath(row).read_bytes() == b"good123"
        assert streams.q.partpath({**row, "start": 5}) != new
    assert streams.q.partpath == previous and bad.read_bytes() == b"<Error>"
    with pytest.raises(ValueError):
        protein_checked.replacement(item, {**src, "etag": "other"})
