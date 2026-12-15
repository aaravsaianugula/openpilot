#!/usr/bin/env python3
"""
Round trips through the real link, on the comma: full-size frames to the laptop server at 20 Hz,
timed like modeld's watchdog (openpilot/selfdrive/modeld/laptop.py), without touching modeld.

    python link_bench.py [--frames 6000] [--ref <upstream ref>]   (default ref: the chestnut model selected on the comma)
    python link_bench.py --host 127.0.0.1 --ref <ref>            (on the laptop: the server alone, no cable)

Brings the aux-port gadget up if it is down (and then holds its ep0: run it while hardwared does not, i.e. on a comma
still on another branch, or it waits for hardwared's link). Loads laptop.py from this checkout by path, so it runs
from a copy of the two files.
"""
import argparse
import importlib.util
import socket
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("laptop", REPO / "openpilot/selfdrive/modeld/laptop.py")
link = importlib.util.module_from_spec(spec)
spec.loader.exec_module(link)


def stats(dts: np.ndarray) -> str:
  ms = dts * 1e3
  slow = ms > link.LAG_FRAME * 1e3
  runs = np.diff(np.concatenate(([0], slow.astype(int), [0])))
  fallbacks = int(np.sum((np.flatnonzero(runs == -1) - np.flatnonzero(runs == 1)) >= link.LAG_FRAMES))
  w = link.LAG_WINDOW
  warn = int(np.sum(np.convolve(dts, np.ones(w) / w, "valid") > link.LAG_MEAN)) if len(dts) >= w else 0
  return (f"{len(ms)} frames: median {np.median(ms):.1f} ms, p99 {np.percentile(ms, 99):.1f} ms, max {ms.max():.1f} ms, "
          + f">{link.LAG_FRAME * 1e3:.0f} ms {int(slow.sum())}, >{link.FRAME_TIMEOUT * 1e3:.0f} ms {int(np.sum(ms > link.FRAME_TIMEOUT * 1e3))}, "
          + f"fallbacks ({link.LAG_FRAMES} in a row >{link.LAG_FRAME * 1e3:.0f} ms) {fallbacks}, lag-warning windows {warn}")


def main() -> int:
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("--frames", type=int, default=6000)
  ap.add_argument("--ref")
  ap.add_argument("--host", help="skip the comma's gadget link and connect here")
  args = ap.parse_args()
  ref = args.ref
  if ref is None:
    from openpilot.common.params import Params
    ref = link.selected_model(Params().get("ModelManager_ActiveBundleChestnut"))[0]
  for _ in range(0 if args.host else 30):
    if link.ensure_link():
      break
    time.sleep(1)
  else:
    if not args.host:
      udc = (link.UDC / "state").read_text().strip() if link.UDC.exists() else "no UDC"
      print(f"no laptop on the aux port: gadget bound {link._bound()}, UDC state {udc}, bring-up error: {link.last_error or 'none'}")
      return 1

  for attempt in range(3):  # Windows restarts the device once on first plug (start.ps1 registering its interface GUID)
    try:
      if args.host:
        sock = socket.create_connection((args.host, link.PORT), timeout=5)
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
      else:
        sock = link.usb_conn()
      hello = link.handshake(sock, ref, ref)
      break
    except (ConnectionError, TimeoutError) as e:
      print(f"handshake failed: {e!r}" + ("" if attempt == 2 or args.host else ", retrying"), flush=True)
      if attempt == 2 or args.host:
        return 1
      for _ in range(30):
        if link.ensure_link():
          break
        time.sleep(1)
  if not hello.get("ok"):
    print(f"laptop refused: {hello.get('error')}")
    return 1
  print(f"{hello['model']} on {hello['dev']}", flush=True)
  offsets, size = link.layout(hello["feed"])
  tx = bytearray(size)
  for name, shape, dtype in hello["feed"]:  # a realistic payload; the server does not care what is in it
    np.ndarray(shape, dtype=dtype, buffer=tx, offset=offsets[name])[...] = np.random.default_rng(0).random(shape) * (255 if dtype == "uint8" else 1)
  rx = bytearray(link.REPLY.size + hello["output_numel"] * 4)
  sock.settimeout(2)  # time late frames instead of dropping them, so one stall does not desync the stream
  dts = []
  next_t = time.monotonic()
  for seq in range(1, args.frames + 1):
    next_t += 0.05
    link.FRAME.pack_into(tx, 0, seq)
    t0 = time.perf_counter()
    sock.sendall(tx)
    link.recv_into(sock, memoryview(rx))
    dts.append(time.perf_counter() - t0)
    if link.REPLY.unpack_from(rx)[0] != seq:
      print(f"bad seq at frame {seq}")
      return 1
    if seq % 1200 == 0:
      print(stats(np.array(dts)), flush=True)
    time.sleep(max(0., next_t - time.monotonic()))
  print("total", stats(np.array(dts)), flush=True)
  return 0


if __name__ == "__main__":
  sys.exit(main())
