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
    assert raw[5] == units.GRIPPER_OPEN_RAW


def test_leader_mapping_matches_vendor():
    # joint 2 mirrored, gripper rescaled, multi-turn readings folded
    assert units.leader_to_follower_raw([2108, 2833, 2729, 3033, 1098, 2043]) == [2108, 1263, 2729, 3033, 1098, 2813]
    assert units.leader_to_follower_raw([1288, -335, 1579, 2761, 880, 1595])[1] == 4096 - (-335 % 4096)
    assert units.leader_to_follower_raw([0, 0, 0, 0, 0, 0])[5] == 1195


def test_gripper_follows_the_so100_convention():
    # 0 = closed (fingers touch at raw 2833), 100 = open (raw 1195); the leader's trigger rests closed
    assert units.raw_to_units([2048] * 5 + [2833])[5] == pytest.approx(0)
    assert units.raw_to_units([2048] * 5 + [1195])[5] == pytest.approx(100)
    assert units.units_to_raw([0, 0, 0, 0, 0, 150])[5] == 1195
    rest = units.leader_to_follower_raw([2048] * 6)
    assert units.raw_to_units(rest)[5] == pytest.approx(0)


def test_glitch_filter():
    f = units.GlitchFilter(reject_edges=True)
    assert f([2000] * 6) == [2000] * 6
    assert f([2010, 4095, 2000, 2000, 2000, 2000])[1] == 2000  # edge value is never believed
    assert f([2010, 3000, 2000, 2000, 2000, 2000])[1] == 2000  # single jump is held back
    f([2010, 3000, 2000, 2000, 2000, 2000])
    assert f([2010, 3000, 2000, 2000, 2000, 2000])[1] == 3000  # confirmed on the third tick


def _follower_with_fake_bus(positions):
    from lerobot_robot_nexarm import NexArmFollower, NexArmFollowerConfig

    robot = NexArmFollower(NexArmFollowerConfig(port="COM_FAKE", id="test_fake"))
    sent = []
    robot.bus.write_positions = sent.append
    robot.bus.read_positions = lambda **_: list(positions)
    robot._filter.reset(positions)
    robot._cmd = [float(p) for p in positions]
    robot._set_default_calibration()
    robot._caught_up = True
    return robot, sent


def test_stall_guard_stops_pushing_a_joint_that_does_not_move(monkeypatch):
    from lerobot_robot_nexarm import nexarm_follower as nf

    positions = [2048, 2500, 2048, 2048, 2048, 2000]
    robot, sent = _follower_with_fake_bus(positions)
    monkeypatch.setattr(type(robot), "is_connected", property(lambda self: True))
    clock = [0.0]
    monkeypatch.setattr(nf.time, "perf_counter", lambda: clock[0])
    target = dict(zip([f"{n}.pos" for n in protocol.JOINT_NAMES], units.raw_to_units([2048, 1800, 2048, 2048, 2048, 2000])))
    for _ in range(60):  # two seconds at 30 Hz without reading the positions: nothing to judge by
        clock[0] += 1 / 30
        robot._last_read_t = nf.time.monotonic() - 1.0
        robot.send_action(target)
    assert robot.stalled == [False] * 6
    robot._cmd = [float(p) for p in positions]
    for _ in range(60):  # two seconds at 30 Hz with fresh readings, the joint never moves
        clock[0] += 1 / 30
        robot._last_read_t = nf.time.monotonic()
        robot.send_action(target)
    assert robot.stalled == [False, True, False, False, False, False]
    assert sent[-1][1] == 2500  # the command went back to where the joint really is
    back = dict(target)
    back["shoulder_lift.pos"] = units.raw_to_units(positions)[1]
    clock[0] += 1 / 30
    robot._last_read_t = nf.time.monotonic()
    robot.send_action(back)
    assert robot.stalled[1] is False


def test_targets_stay_inside_the_range_the_follower_reaches():
    roll = units.JOINT_NAMES.index("wrist_roll")
    elbow = units.JOINT_NAMES.index("elbow_flex")
    # leader wrist turned past the follower's -120 deg stop, elbow stretched past its stop
    mapped = units.leader_to_follower_raw([2048, 2048, 3000, 2048, 300, 2048])
    assert mapped[roll] == 683 and mapped[elbow] == 2833
    assert round(units.raw_to_units(mapped)[roll]) == -120
    raw = units.units_to_raw([0, 0, -90, 0, 170, 50])
    assert raw[roll] == 3413 and raw[elbow] == 2833

