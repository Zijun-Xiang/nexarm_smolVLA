import pytest

from lerobot_robot_nexarm import protocol, units


def test_frame_roundtrip():
    frame = protocol.build_frame(0xFF, protocol.CMD_WRITE_POS, bytes(range(12)))
    buf = bytearray(b"\x00\x12" + frame + b"\xff")
    assert protocol.extract_frames(buf) == [(0xFF, protocol.CMD_WRITE_POS, bytes(range(12)))]
    assert buf == bytearray(b"\xff")  # a trailing header byte is kept for the next read


def test_leader_short_checksum_is_accepted():
    body = bytes([0xFF, 14, protocol.CMD_READ_POS]) + bytes(12)
    short = (~sum(body[:3])) & 0xFF
    assert protocol.extract_frames(bytearray(b"\xff\xff" + body + bytes([short])))


def test_bad_checksum_is_dropped():
    frame = bytearray(protocol.build_frame(0xFF, protocol.CMD_READ_POS, bytes([1, 2, 3, 4])))
    frame[-1] ^= 0x55
    assert protocol.extract_frames(frame) == []


def test_units_roundtrip():
    raw = [2048, 1500, 2600, 3000, 1000, 2000]
    back = units.units_to_raw(units.raw_to_units(raw))
    assert back == pytest.approx(raw)


def test_units_convention():
    u = units.raw_to_units([2048, 2048, 2048, 2048, 2048, units.GRIPPER_OPEN_RAW])
    assert u[:5] == [0, 0, 0, 0, 0]
    assert u[5] == pytest.approx(100)
    assert units.raw_to_units([0] * 5 + [units.GRIPPER_CLOSED_RAW])[5] == pytest.approx(0)
    quarter_turn = units.raw_to_units([2048 + 1024] * 6)[0]
    assert abs(quarter_turn) == pytest.approx(90)


def test_units_to_raw_is_clamped():
    raw = units.units_to_raw([1000, -1000, 0, 0, 0, 500])
    assert raw[0] == protocol.POS_MAX - units.EDGE_KEEPOUT or raw[0] == protocol.POS_MIN + units.EDGE_KEEPOUT
    assert raw[5] == max(units.GRIPPER_OPEN_RAW, units.GRIPPER_CLOSED_RAW)


def test_leader_mapping_matches_vendor():
    # joint 2 mirrored, gripper rescaled, multi-turn readings folded
    assert units.leader_to_follower_raw([2108, 2833, 2729, 3033, 1098, 2043]) == [2108, 1263, 2729, 3033, 1098, 2813]
    assert units.leader_to_follower_raw([1288, -335, 1579, 2761, 880, 1595])[1] == 4096 - (-335 % 4096)
    assert units.leader_to_follower_raw([0, 0, 0, 0, 0, 0])[5] == units.GRIPPER_CLOSED_RAW


def test_glitch_filter():
    f = units.GlitchFilter(reject_edges=True)
    assert f([2000] * 6) == [2000] * 6
    assert f([2010, 4095, 2000, 2000, 2000, 2000])[1] == 2000  # edge value is never believed
    assert f([2010, 3000, 2000, 2000, 2000, 2000])[1] == 2000  # single jump is held back
    f([2010, 3000, 2000, 2000, 2000, 2000])
    assert f([2010, 3000, 2000, 2000, 2000, 2000])[1] == 3000  # confirmed on the third tick
