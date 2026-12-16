import socket
import threading
import time

import numpy as np
import pytest

from openpilot.selfdrive.modeld import laptop
from openpilot.selfdrive.modeld.laptop import Watchdog, LaptopModel, REPLY, FRAME_TIMEOUT


def feed_dts(wd, dts):
  for dt in dts:
    wd.frame(dt)


class TestWatchdog:
  def test_fast_frames(self):
    wd = Watchdog()
    feed_dts(wd, [0.02] * 60)
    assert not wd.lagging

  def test_sustained_lag_warns_without_raising(self):
    wd = Watchdog()
    feed_dts(wd, [0.047] * 60)
    assert wd.lagging
    feed_dts(wd, [0.02] * 20)
    assert not wd.lagging

  def test_three_slow_frames_raise(self):
    wd = Watchdog()
    feed_dts(wd, [0.06, 0.06, 0.02, 0.06, 0.06])  # not consecutive
    with pytest.raises(RuntimeError):
      feed_dts(wd, [0.06])


class FakeBuf:
  data = bytes(16)


class FakeSmall:
  """The parts of ModelState the laptop client drives: camera copy, inputs, warp, and its own run as the standby."""
  vision_input_names = ["img"]
  frame_copy_size = 16

  def __init__(self):
    self.frames = [np.zeros(16, dtype=np.uint8)]
    self.npy = {'tfm': [None], 'desire': np.zeros(8, np.float32), 'traffic_convention': np.zeros(2, np.float32),
                'action_t': np.zeros(2, np.float32)}
    self.prev_desire = np.zeros(8, np.float32)
    self.input_device = self
    self.input_host = None
    self.warp_inputs, self.input_queues = {}, {}
    self.outputs, self.output_slices = {'outputs': self}, {}
    self.parser = type("P", (), {"parse_outputs": staticmethod(lambda o: o)})()
    self.runs = 0

  def copy_from(self, _):
    pass

  def run_warp(self, **_):
    return self

  def numpy(self):
    return np.zeros(4, dtype=np.uint8)

  def run_model(self, output_buffers, **_):
    self.runs += 1

  def slice_outputs(self, outputs, slices):
    return {"small_run": self.runs}


def make_model(server_fn):
  """LaptopModel over a socketpair; server_fn(sock, model) plays the laptop."""
  a, b = socket.socketpair()
  a.settimeout(FRAME_TIMEOUT)
  hello = {"output_slices": {"x": [0, 2]}, "output_numel": 2, "feed": [
    ["new_img", [4], "uint8"], ["desire", [8], "float32"], ["traffic_convention", [2], "float32"], ["action_t", [2], "float32"]]}
  m = LaptopModel(FakeSmall(), a, hello)
  m.parser.parse_outputs = lambda o: o
  threading.Thread(target=server_fn, args=(b, m), daemon=True).start()
  return m


def run(m):
  inputs = {'desire_pulse': np.zeros(8, dtype=np.float32),
            'traffic_convention': np.zeros(2, np.float32), 'action_t': np.zeros(2, np.float32)}
  return m.run({"img": FakeBuf()}, {"img": np.eye(3)}, inputs)


def serve(delay=0., seq_off=0, close_after=None):
  def fn(sock, m):
    n = 0
    while close_after is None or n < close_after:
      try:
        sock.recv_into(bytearray(len(m.tx)), len(m.tx), socket.MSG_WAITALL)
      except OSError:
        return
      n += 1
      time.sleep(delay)
      sock.sendall(REPLY.pack(n + seq_off) + np.ones(2, np.float32).tobytes())
    sock.close()
  return fn


class TestLaptopModel:
  def test_ok(self):
    m = make_model(serve())
    for _ in range(5):
      assert run(m)["x"].shape == (1, 2)
    assert not m.lagging

  def test_sustained_lag_flags_but_runs(self):
    m = make_model(serve(delay=0.047))
    for _ in range(25):
      run(m)
    assert m.lagging

  def test_three_slow_frames_raise(self):
    m = make_model(serve(delay=0.055))
    with pytest.raises(RuntimeError):
      for _ in range(3):
        run(m)

  def test_timeout_raises(self):
    m = make_model(serve(delay=0.3))
    with pytest.raises(TimeoutError):
      run(m)

  def test_disconnect_raises(self):
    m = make_model(serve(close_after=1))
    run(m)
    with pytest.raises(OSError):
      run(m)

  def test_small_model_runs_every_frame_and_covers_a_failed_one(self):
    m = make_model(serve(close_after=2))
    run(m)
    run(m)
    assert m.standby == {"small_run": 2}  # the comma's own model kept up with every laptop frame
    with pytest.raises(OSError):
      run(m)
    assert m.standby == {"small_run": 3}  # and has the failed frame's output ready for modeld

  def test_timed_out_frame_has_the_small_model_output(self):
    m = make_model(serve(delay=0.3))
    with pytest.raises(TimeoutError):
      run(m)
    assert m.standby == {"small_run": 1}

  def test_bad_seq_raises(self):
    m = make_model(serve(seq_off=5))
    with pytest.raises(RuntimeError):
      run(m)


class TestUsbLink:
  def test_ffs_descriptors_meet_4_9_f_fs_rules(self):
    import struct
    blob = laptop.ffs_descriptors()
    magic, length, flags = struct.unpack_from("<3I", blob)
    assert (magic, length, flags) == (3, len(blob), 15)
    counts = struct.unpack_from("<4I", blob, 12)
    off = 28
    for speed, n in enumerate(counts[:3]):
      eps = []
      for _ in range(n):
        blen, btype = blob[off], blob[off + 1]
        if btype == 5:
          eps.append((blob[off + 2], struct.unpack_from("<H", blob, off + 4)[0]))
        off += blen
      assert eps == [(0x81, (64, 512, 1024)[speed]), (0x02, (64, 512, 1024)[speed])]
    for _ in range(counts[3]):
      iface, dwlen, bcd, windex = struct.unpack_from("<BIHH", blob, off)
      assert (iface, bcd) == (0, 1) and windex in (4, 5) and off + dwlen <= len(blob)
      body = blob[off + 11:off + dwlen]
      if windex == 4:
        assert blob[off + 9:off + 11] == b"\x01\x00" and body[1] == 1 and body[2:10] == b"WINUSB\0\0" and body[10:] == bytes(14)
      else:
        size, ptype, pnl = struct.unpack_from("<IIH", body)
        pdl, = struct.unpack_from("<I", body, 10 + pnl)
        assert size == len(body) == 14 + pnl + pdl and ptype == 1
        assert body[10:10 + pnl] == b"DeviceInterfaceGUID\0" and body[14 + pnl:] == laptop.WINUSB_GUID.encode() + b"\0"
      off += dwlen
    assert off == len(blob)
    s = laptop.ffs_strings()
    assert struct.unpack_from("<4I", s) == (2, len(s), 1, 1)

  @staticmethod
  def pipes():
    """A UsbConn whose endpoints are pipes; returns it and the laptop's (read fd, write fd)."""
    import os
    to_laptop, from_laptop = os.pipe(), os.pipe()
    return laptop.UsbConn(to_laptop[1], from_laptop[0]), to_laptop[0], from_laptop[1]

  def test_handshake_skips_stale_bytes_and_answers(self):
    import json
    import os
    import struct
    conn, rd, wr = self.pipes()
    def laptop_side():
      head = os.read(rd, 8)
      assert head[:4] == laptop.MAGIC
      req = json.loads(os.read(rd, struct.unpack("<I", head[4:])[0]))
      for nonce in ("stale", req["nonce"]):  # a late answer to an earlier attempt, then this one, after garbage
        data = json.dumps({"ok": True, "nonce": nonce}).encode()
        os.write(wr, b"\x07garbage" + laptop.MAGIC + struct.pack("<I", len(data)) + data)
    t = threading.Thread(target=laptop_side, daemon=True)
    t.start()
    assert laptop.handshake(conn, "ref", "name")["ok"]
    t.join(2)

  def test_silent_laptop_times_out_and_close_ends_the_session(self):
    conn, _, _ = self.pipes()
    conn.settimeout(0.05)
    with pytest.raises(TimeoutError):
      laptop.recv_into(conn, memoryview(bytearray(4)))
    conn.close()
    with pytest.raises(ConnectionError):
      conn.sendall(b"x")
    conn.reset().sendall(b"x")  # the next session on the same endpoints

  def test_dead_endpoint_raises(self):
    import os
    conn, _, wr = self.pipes()
    os.close(wr)
    conn.settimeout(1)
    with pytest.raises(ConnectionError):
      laptop.recv_into(conn, memoryview(bytearray(4)))


def test_default_model_when_none_picked():
  assert laptop.selected_model(None) == laptop.selected_model({}) == laptop.DEFAULT_MODEL
  assert laptop.selected_model({"ref": "abc", "display_name": "Picked"}) == ("abc", "Picked")


def test_slow_comma_model_does_not_count_as_laptop_lag():
  """modeld's own model runs while the laptop computes: a fast laptop reply waiting behind it is not laptop lag."""
  import os
  conn, rd, wr = TestUsbLink.pipes()
  hello = {"output_slices": {"x": [0, 2]}, "output_numel": 2, "feed": [
    ["new_img", [4], "uint8"], ["desire", [8], "float32"], ["traffic_convention", [2], "float32"], ["action_t", [2], "float32"]]}
  small = FakeSmall()
  small.run_model = lambda output_buffers, **_: time.sleep(0.08)  # comma model slower than LAG_FRAME
  m = LaptopModel(small, conn, hello)
  m.parser.parse_outputs = lambda o: o
  conn.settimeout(FRAME_TIMEOUT)
  def laptop_side():
    for n in range(1, 4):
      got = 0
      while got < len(m.tx):
        got += len(os.read(rd, len(m.tx) - got))
      os.write(wr, REPLY.pack(n) + np.ones(2, np.float32).tobytes())
  threading.Thread(target=laptop_side, daemon=True).start()
  for _ in range(3):
    run(m)  # three frames, each 80 ms on the comma: must not trip the 3-in-a-row watchdog
  assert m.watchdog.slow == 0


def test_reconnect_constants_and_reset_handshake():
  """After a timeout closes a session, UsbConn.reset() + handshake() starts a fresh session cleanly."""
  import json
  import os
  import struct
  assert laptop.MAX_FAILURES >= 2 and laptop.RECOVERY_FRAMES >= 200 and laptop.RETRY_BACKOFF_S > 0
  assert 5. <= laptop.HANDSHAKE_TIMEOUT <= 20.
  conn, rd, wr = TestUsbLink.pipes()
  conn.close()
  # Late bytes arriving while closed must not accumulate in _rx
  os.write(wr, b"stale_late_reply")
  time.sleep(0.05)
  assert len(conn._rx) == 0
  # Stale queued frames dropped while closed and drained on reset() before the next handshake
  conn._tx.put(b"stale_frame_bytes")
  time.sleep(0.02)
  assert conn._tx.empty()
  def laptop_side():
    head = os.read(rd, 8)
    assert head[:4] == laptop.MAGIC
    req = json.loads(os.read(rd, struct.unpack("<I", head[4:])[0]))
    data = json.dumps({"ok": True, "nonce": req["nonce"]}).encode()
    os.write(wr, b"late_reply" + laptop.MAGIC + struct.pack("<I", len(data)) + data)
  t = threading.Thread(target=laptop_side, daemon=True)
  t.start()
  assert laptop.handshake(conn.reset(), "ref", "name")["ok"]
  t.join(2)


def test_immediate_disconnect_still_produces_standby():
  """When the laptop turns off or closes before frame 1, LaptopModel.run() raises but standby covers the frame."""
  m = make_model(serve(close_after=0))
  with pytest.raises((ConnectionError, OSError)):
    run(m)
  assert m.standby == {"small_run": 1}


def test_standby_swaps_recurrent_state_buffers():
  """openpilot 1.0 (#39534) swaps input_queues[k] with outputs[next_k] after each run_model call."""
  m = make_model(serve())
  s = m.small
  in_buf, out_buf = object(), object()
  s.state_pairs = {"state_x": "next_state_x"}
  s.input_queues["state_x"] = in_buf
  s.outputs["next_state_x"] = out_buf
  run(m)
  assert s.input_queues["state_x"] is out_buf
  assert s.outputs["next_state_x"] is in_buf
  run(m)
  assert s.input_queues["state_x"] is in_buf
  assert s.outputs["next_state_x"] is out_buf
