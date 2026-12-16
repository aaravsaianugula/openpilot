#!/usr/bin/env python3
"""
Round trip of the laptop GPU protocol (openpilot/selfdrive/modeld/laptop.py) against a fake server
that speaks it like .elantra/laptop_gpu/server.py, on a socketpair: no GPU, no cereal.

    python .elantra/test_laptop_gpu.py
"""
import itertools
import socket
import sys
import threading
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from openpilot.selfdrive.modeld import laptop as link

FEED = [["new_img", [1, 12, 128, 256], "uint8"], ["desire", [1, 8], "float32"],
        ["traffic_convention", [1, 2], "float32"], ["action_t", [1, 2], "float32"]]
HELLO = {"ok": True, "model": "fake", "dev": "CUDA", "feed": FEED, "output_slices": {"meta": [0, 4]}, "output_numel": 16}


class FakeSmall:  # the parts of the small ModelState the laptop client reuses: camera copy, inputs, warp, its own run as standby
  vision_input_names = ("img", "big_img")
  frame_copy_size = 64

  def __init__(self):
    self.frames = np.zeros((2, self.frame_copy_size), dtype=np.uint8)
    self.npy = {"tfm": np.zeros((2, 3, 3), dtype=np.float32), "desire": np.zeros((1, 8), np.float32),
                "traffic_convention": np.zeros((1, 2), np.float32), "action_t": np.zeros((1, 2), np.float32)}
    self.prev_desire = np.zeros(8, np.float32)
    self.input_device = type("Buf", (), {"copy_from": lambda self, src: None})()
    self.input_host, self.warp_inputs, self.input_queues = None, {}, {}
    self.warped = np.arange(12 * 128 * 256, dtype=np.uint8).reshape(2, 6, 128, 256)
    self.outputs, self.output_slices, self.runs = {"outputs": type("O", (), {"numpy": lambda _: np.zeros((1, 4), np.float32)})()}, {}, 0
    self.parser = type("P", (), {"parse_outputs": staticmethod(lambda o: o)})()

  def run_warp(self):
    return type("T", (), {"numpy": lambda _: self.warped})()

  def run_model(self, output_buffers, **_):
    self.runs += 1

  def slice_outputs(self, outputs, slices):
    return {"small_runs": self.runs}


def serve(sock, frames):
  offsets, size = link.layout(FEED)
  buf = bytearray(size)
  for i in range(frames):
    link.recv_into(sock, memoryview(buf))
    seq, = link.FRAME.unpack_from(buf)
    assert seq == i + 1, seq
    new_img = np.frombuffer(buf, np.uint8, 12 * 128 * 256, offsets["new_img"])
    assert np.array_equal(new_img, FakeSmall().warped.reshape(-1)), "warped frames arrive intact"
    desire = np.frombuffer(buf, np.float32, 8, offsets["desire"])
    assert desire[3] == (1. if i == 0 else 0.), f"desire is a rising-edge pulse, frame {i}: {desire}"
    sock.sendall(link.REPLY.pack(seq) + np.full(16, i, np.float32).tobytes())


def main():
  offsets, size = link.layout(FEED)
  assert all(o % link.ALIGN == 0 for o in offsets.values()) and offsets["new_img"] >= link.FRAME.size, offsets
  ends = sorted((o, o + int(np.prod(s)) * np.dtype(d).itemsize) for (_, s, d), o in zip(FEED, offsets.values(), strict=True))
  assert all(a[1] <= b[0] for a, b in itertools.pairwise(ends)) and ends[-1][1] <= size, "inputs do not overlap"

  client, server = socket.socketpair()
  t = threading.Thread(target=serve, args=(server, 3), daemon=True)
  t.start()
  model = link.LaptopModel(FakeSmall(), client, HELLO)
  model.parser = type("P", (), {"parse_outputs": staticmethod(lambda outs: outs)})()  # the real one needs every head
  bufs = {k: type("B", (), {"data": bytes(64)})() for k in ("img", "big_img")}
  desire = np.zeros(8, np.float32)
  desire[3] = 1
  for i in range(3):  # desire held on: the model sees it on the first frame only
    out = model.run(bufs, dict.fromkeys(("img", "big_img"), np.eye(3)), {"desire_pulse": desire.copy(), "traffic_convention": np.array([1., 0.]),
                    "action_t": np.array([.2, .3], np.float32)})
    assert out["meta"].shape == (1, 4) and np.all(out["meta"] == i), out["meta"]
  t.join()

  # the laptop drops out mid-drive: modeld must see an exception, not a hang or a stale frame
  client.settimeout(link.FRAME_TIMEOUT)
  server.close()
  try:
    model.run(bufs, dict.fromkeys(("img", "big_img"), np.eye(3)), {"desire_pulse": desire.copy(), "traffic_convention": np.zeros(2),
              "action_t": np.zeros(2, np.float32)})
    raise AssertionError("a dead link must raise")
  except (ConnectionError, OSError):
    pass
  assert model.standby == {"small_runs": 4}, "the comma's own model covers the frame the laptop dropped"

  bad = dict(HELLO, feed=[["new_img", [1, 12, 128, 128], "uint8"]] + FEED[1:])
  try:
    link.LaptopModel(FakeSmall(), socket.socketpair()[0], bad)
    raise AssertionError("a model whose frames differ from the comma warp must be refused")
  except RuntimeError:
    pass
  check_offline_resolve()
  check_link_bench_stats()
  check_reconnect_policy()
  print("laptop gpu protocol: ok")


def check_reconnect_policy():
  assert link.MAX_FAILURES >= 2 and link.RECOVERY_FRAMES >= 200 and link.RETRY_BACKOFF_S > 0
  assert 5. <= link.HANDSHAKE_TIMEOUT <= 20.
  # UsbConn recovers cleanly after close() via reset() + handshake(), matching modeld auto-reconnect
  import json
  import os
  import struct
  to_laptop, from_laptop = os.pipe(), os.pipe()
  conn = link.UsbConn(to_laptop[1], from_laptop[0])
  conn.close()
  conn._tx.put(b"stale_queued_frame")
  def laptop_side():
    head = os.read(to_laptop[0], 8)
    assert head[:4] == link.MAGIC
    req = json.loads(os.read(to_laptop[0], struct.unpack("<I", head[4:])[0]))
    data = json.dumps({"ok": True, "nonce": req["nonce"]}).encode()
    os.write(from_laptop[1], link.MAGIC + struct.pack("<I", len(data)) + data)
  t = threading.Thread(target=laptop_side, daemon=True)
  t.start()
  assert link.handshake(conn.reset(), "ref", "name")["ok"]
  t.join(2)


def check_offline_resolve():
  """The car has no internet: a ref looked up once must still resolve with GitHub unreachable."""
  import tempfile
  import urllib.request
  sys.path.insert(0, str(REPO / ".elantra/laptop_gpu"))
  import server
  pointer = f"version https://git-lfs.github.com/spec/v1\noid sha256:{'a' * 64}\nsize 5\n".encode()
  online = lambda url, timeout: type("R", (), {"__enter__": lambda s: s, "__exit__": lambda s, *a: None, "read": lambda s: pointer})()  # noqa: E731
  real = urllib.request.urlopen
  with tempfile.TemporaryDirectory() as d:
    server.REFS = Path(d) / "lfs/refs.json"
    try:
      urllib.request.urlopen = online
      assert server.resolve("abc") == ("a" * 64, 5)
      urllib.request.urlopen = lambda url, timeout: (_ for _ in ()).throw(OSError("offline"))
      assert server.resolve("abc") == ("a" * 64, 5), "cached ref resolves offline"
      assert server.resolve("never-seen") is None
      assert server.resolve(next(iter(server.HF_ONNX))) == next(iter(server.HF_ONNX.values())), "HF-published ONNX resolves offline"
      assert server.resolve(link.DEFAULT_MODEL[0]) == server.HF_ONNX[link.DEFAULT_MODEL[0]], "the comma's default model resolves offline"
    finally:
      urllib.request.urlopen = real


def check_link_bench_stats():
  import link_bench
  s = link_bench.stats(np.array([.02] * 10 + [.06] * 3 + [.02] * 5 + [.06] * 2 + [.2]))
  assert ">50 ms 6, >100 ms 1, fallbacks (3 in a row >50 ms) 2," in s, s
  import server
  s = server.step_stats("m", [.02, .02, .06])
  assert s.startswith("m: 3 frames, GPU median 20.0 ms") and s.endswith(">50 ms 1"), s


if __name__ == "__main__":
  main()
