"""
A laptop GPU in place of a chestnut.

The comma's aux USB-C port runs a FunctionFS gadget with one vendor interface (two bulk endpoints)
that Windows binds to its inbox WinUSB driver through MS OS descriptors; the laptop plugged into it
runs .elantra/laptop_gpu/server.py, which holds the chestnut-class model and its recurrent state on
its own GPU. Each frame the comma warps both cameras on its own GPU exactly as for the small model
and sends only the warped frames plus the float inputs (~400 KB); the laptop answers with the
model's output vector. (Not CDC-NCM: Windows always picks NTB-32, which this 4.9 kernel's f_ncm
mangles, upstream fix 550eef0c "f_ncm: Fix NTP-32 support". No IP link, so no ssh over the cable.)

Top-level imports are stdlib + numpy only: the laptop server imports the protocol from here.
"""
import errno
import json
import os
import queue
import socket
import struct
import subprocess
import sys
import threading
import time
from collections import deque
from pathlib import Path

import numpy as np

HOST, PORT = "127.0.0.1", 8390  # the laptop server's TCP listener: loopback only, for link_bench --host
MAGIC = b"LGPU"  # starts every hello, so either end can find a new session in a stream left mid-frame
# With no chestnut model picked, the laptop runs openpilot 1.0's Springbock big model (fetched as ONNX from
# comma's HuggingFace store by .elantra/laptop_gpu/server.py), not comma's AMD-only chestnut binary.
DEFAULT_MODEL = ("2acfece9d7154f096c6ea80fb6a12a2923c0fa50", "Springbock Model (December 08, 2026)")
FRAME = struct.Struct("<I")  # seq: client -> server, then each feed input at its layout() offset
REPLY = struct.Struct("<I")  # seq: server -> client, followed by the float32 outputs
FRAME_TIMEOUT = 0.1  # a late frame drops to the small model, like a chestnut fault
FIRST_FRAME_TIMEOUT = 0.25  # the first frame of a session only: the laptop may still be ramping its GPU clocks
HANDSHAKE_TIMEOUT = 15.  # fail fast if the laptop is closed/asleep while USB stays enumerated
LAG_MEAN = 0.045  # rolling-mean round trip above this warns the driver
LAG_FRAME = 0.05  # this many frames in a row above it fall back
LAG_FRAMES = 3
LAG_WINDOW = 20  # frames, 1 s at 20 Hz
MAX_FAILURES = 5  # stay on small model after this many failures without a clean recovery window
RECOVERY_FRAMES = 1200  # 60 s at 20 Hz of clean frames resets the failure counter
RETRY_BACKOFF_S = 15.  # backoff per consecutive failure: 15 s, 30 s, 45 s, 60 s
FEED = ("new_img", "desire", "traffic_convention", "action_t")  # what this modeld fills each frame
ALIGN = 128  # the laptop GPU reads each input in place, so each starts aligned

UDC = Path("/sys/class/udc/a600000.dwc3")
GADGET = Path("/sys/kernel/config/usb_gadget/laptop")
FFS = Path("/dev/ffs-laptop")  # ep0 control, ep1 bulk IN (comma -> laptop), ep2 bulk OUT
USB_ID = (0x1d6b, 0x0105, 0x0201)  # Linux Foundation "FunctionFS Gadget"; a bcdDevice Windows has not cached as descriptor-less
WINUSB_GUID = "{82cbba0c-55a3-4913-b292-6e4f6ac35408}"  # DeviceInterfaceGUID the laptop opens the link by
CHUNK = 65536  # per bulk read/write: one kernel buffer each, a multiple of every max packet size
GADGET_UP = f"""set -e
grep -qs " /sys/kernel/config " /proc/mounts || mount -t configfs none /sys/kernel/config
g={GADGET}
mkdir -p $g/strings/0x409 $g/configs/c.1/strings/0x409 $g/functions/ffs.laptop
echo {USB_ID[0]:#06x} > $g/idVendor; echo {USB_ID[1]:#06x} > $g/idProduct; echo {USB_ID[2]:#06x} > $g/bcdDevice; echo 0x0200 > $g/bcdUSB
echo comma.ai > $g/strings/0x409/manufacturer; echo "laptop gpu link" > $g/strings/0x409/product
echo laptop-gpu > $g/strings/0x409/serialnumber; echo link > $g/configs/c.1/strings/0x409/configuration
echo 1 > $g/os_desc/use; echo 0xcd > $g/os_desc/b_vendor_code; echo MSFT100 > $g/os_desc/qw_sign
[ -e $g/os_desc/c.1 ] || ln -s $g/configs/c.1 $g/os_desc/
[ -e $g/configs/c.1/ffs.laptop ] || ln -s $g/functions/ffs.laptop $g/configs/c.1/
mkdir -p {FFS}
grep -qs " {FFS} " /proc/mounts || mount -t functionfs laptop {FFS} -o uid={{uid}},gid={{gid}}
"""
_next_bring_up = 0.
_ep0: int | None = None  # held open for the process's life: closing it removes the function
_usb = None


def _bulk_descs(mps: int, ss: bool) -> list[bytes]:
  iface = struct.pack("<9B", 9, 4, 0, 0, 2, 0xff, 0, 0, 1)  # one vendor interface, 2 endpoints, string 1
  comp = [struct.pack("<4BH", 6, 0x30, 0, 0, 0)] if ss else []  # SuperSpeed companion: no bursts
  return [iface, struct.pack("<4BHB", 7, 5, 0x81, 2, mps, 0), *comp, struct.pack("<4BHB", 7, 5, 0x02, 2, mps, 0), *comp]


def ffs_descriptors() -> bytes:
  """FunctionFS v2 blob: full/high/super-speed descriptors and the MS OS 1.0 descriptors for WinUSB.
  4.9 f_fs rules: OS bcdVersion 1, ext-compat Reserved1 1 (mainline 4.9 rejects 0; AGNOS forces 1), names and REG_SZ data as NUL-terminated ASCII."""
  speeds = [_bulk_descs(64, False), _bulk_descs(512, False), _bulk_descs(1024, True)]
  compat = struct.pack("<BIHHBB", 0, 11 + 24, 1, 4, 1, 0) + struct.pack("<BB8s8s6s", 0, 1, b"WINUSB", b"", b"")
  name, data = b"DeviceInterfaceGUID\0", WINUSB_GUID.encode() + b"\0"
  prop = struct.pack("<IIH", 14 + len(name) + len(data), 1, len(name)) + name + struct.pack("<I", len(data)) + data
  prop = struct.pack("<BIHHH", 0, 11 + len(prop), 1, 5, 1) + prop
  body = struct.pack("<4I", *(len(s) for s in speeds), 2) + b"".join(b"".join(s) for s in speeds) + compat + prop
  return struct.pack("<3I", 3, 12 + len(body), 1 | 2 | 4 | 8) + body  # MAGIC_V2, HAS_FS | HS | SS | MS_OS


def ffs_strings() -> bytes:
  s = struct.pack("<H", 0x0409) + b"laptop gpu link\0"
  return struct.pack("<4I", 2, 16 + len(s), 1, 1) + s  # STRINGS_MAGIC, length, 1 string, 1 language


def _ep0_events(fd: int) -> None:
  """Drain ep0: the host's class/vendor requests to the interface (WinUSB sends none) are stalled."""
  while True:
    try:
      ev = os.read(fd, 12 * 4)
      if not ev:
        return
    except OSError as e:
      if e.errno in (errno.EINTR, errno.EAGAIN, errno.ESHUTDOWN):
        time.sleep(0.05)
        continue
      return
    for i in range(0, len(ev) - 11, 12):
      if ev[i + 8] == 4:  # FUNCTIONFS_SETUP
        try:
          os.read(fd, 0) if ev[i] & 0x80 else os.write(fd, b"")  # the opposite direction stalls
        except OSError:
          pass


class UsbConn:
  """Socket-like comma end of the bulk link. A thread per direction, so a stalled laptop costs modeld a timeout, never a blocked
  frame. One per process: two readers on one endpoint would split its data. close() ends the session, not the threads."""
  def __init__(self, ep_in: int, ep_out: int):
    self.timeout: float | None = None
    self.dead: BaseException | None = None
    self._rx = bytearray()
    self._cv = threading.Condition()
    self._tx: queue.Queue = queue.Queue()
    self._open = True
    self.rx_time = 0.  # when the latest bytes arrived: the laptop's round trip, however long modeld's own model ran meanwhile
    sys.setswitchinterval(0.001)  # these threads must not wait 5 ms for the GIL behind modeld's main thread at every chunk
    self._read_thread = threading.Thread(target=self._read, args=(ep_out,), daemon=True)
    self._write_thread = threading.Thread(target=self._write, args=(ep_in,), daemon=True)
    self._read_thread.start()
    self._write_thread.start()

  def _fail(self, e: BaseException) -> None:
    with self._cv:
      self.dead = e
      self._cv.notify_all()
    self._tx.put(None)

  def _read(self, fd: int) -> None:
    try:
      while data := os.read(fd, CHUNK):
        with self._cv:
          if self._open:
            self._rx += data
            self.rx_time = time.perf_counter()
            self._cv.notify_all()
      raise ConnectionError("laptop link closed")
    except Exception as e:
      self._fail(e)
    finally:
      os.close(fd)

  def _write(self, fd: int) -> None:
    try:
      while (data := self._tx.get()) is not None:
        if not self._open:
          continue
        view = memoryview(data)
        for i in range(0, len(view), CHUNK):
          os.write(fd, view[i:i + CHUNK])
    except Exception as e:
      self._fail(e)
    finally:
      os.close(fd)

  def reset(self) -> "UsbConn":
    while True:
      try:
        self._tx.get_nowait()
      except queue.Empty:
        break
    with self._cv:
      self._rx.clear()
      self._open = True
    return self

  def settimeout(self, t: float | None) -> None:
    self.timeout = t

  def setsockopt(self, *args) -> None:
    pass

  def _check(self) -> None:
    if not self._open:
      raise ConnectionError("laptop session closed")
    if self.dead is not None:
      raise ConnectionError(f"laptop link down: {self.dead!r}")

  def sendall(self, data) -> None:
    self._check()
    self._tx.put(bytes(data))

  def recv_into(self, view) -> int:
    with self._cv:
      if not self._cv.wait_for(lambda: self._rx or self.dead is not None or not self._open, self.timeout):
        raise TimeoutError("laptop link timed out")
      if not self._rx:
        self._check()
      n = min(len(view), len(self._rx))
      view[:n] = self._rx[:n]
      del self._rx[:n]
      return n

  def close(self) -> None:
    with self._cv:
      self._open = False
      self._rx.clear()
      self._cv.notify_all()


def usb_conn() -> UsbConn:
  """This process's link to the laptop, a fresh session on it."""
  global _usb
  if _usb is None or _usb.dead is not None:
    if _usb is not None:
      _usb._read_thread.join(0.5)
      _usb._write_thread.join(0.5)
    ep_in = os.open(FFS / "ep1", os.O_RDWR)
    try:
      ep_out = os.open(FFS / "ep2", os.O_RDWR)
    except OSError:
      os.close(ep_in)
      raise
    _usb = UsbConn(ep_in, ep_out)
  return _usb.reset()


def send_msg(sock: socket.socket, obj) -> None:
  data = json.dumps(obj).encode()
  sock.sendall(struct.pack("<I", len(data)) + data)


def send_hello(sock, obj) -> None:
  data = json.dumps(obj).encode()
  sock.sendall(MAGIC + struct.pack("<I", len(data)) + data)


def recv_hello(sock, seen: bytes = b""):
  """The next hello, skipping anything before its MAGIC (the tail of an abandoned session)."""
  one = bytearray(1)
  while seen[-4:] != MAGIC:
    recv_into(sock, memoryview(one))
    seen = seen[-3:] + bytes(one)
  return recv_msg(sock)


def handshake(sock, ref, name) -> dict:
  """Ask the laptop for a model; the answer to this request, not a late one to an earlier attempt."""
  nonce = os.urandom(8).hex()
  send_hello(sock, {"ref": ref, "name": name, "nonce": nonce})
  sock.settimeout(HANDSHAKE_TIMEOUT)
  while (hello := recv_hello(sock)).get("nonce") != nonce:
    pass
  return hello


def recv_into(sock: socket.socket, view: memoryview) -> None:
  while view:
    n = sock.recv_into(view)
    if not n:
      raise ConnectionError("laptop closed the link")
    view = view[n:]


def recv_msg(sock: socket.socket):
  size = bytearray(4)
  recv_into(sock, memoryview(size))
  data = bytearray(struct.unpack("<I", size)[0])
  recv_into(sock, memoryview(data))
  return json.loads(data)


def layout(feed) -> tuple[dict[str, int], int]:
  """Byte offset of each feed input in a frame message, and the message size."""
  offsets, end = {}, ALIGN
  for name, shape, dtype in feed:
    offsets[name] = end
    end += -(-int(np.prod(shape)) * np.dtype(dtype).itemsize // ALIGN) * ALIGN
  return offsets, end


def _bound() -> bool:
  try:
    return (GADGET / "UDC").read_text().strip() == UDC.name
  except OSError:
    return False


def link_up() -> bool:
  """True when a laptop has configured the aux-port gadget (any process: sysfs, not this one's state)."""
  try:
    return _bound() and (UDC / "state").read_text().strip() == "configured"
  except OSError:
    return False


def ensure_link() -> bool:
  """link_up(), bringing the gadget up first if needed. Only hardwared (or link_bench) calls this: the caller holds ep0."""
  global _next_bring_up, _ep0, last_error
  if UDC.exists() and not _bound() and time.monotonic() > _next_bring_up:
    _next_bring_up = time.monotonic() + 30
    try:
      subprocess.run(["sudo", "sh", "-c", GADGET_UP.format(uid=os.getuid(), gid=os.getgid())], capture_output=True, timeout=10, check=True)
      if _ep0 is None:
        fd = os.open(FFS / "ep0", os.O_RDWR)
        try:
          os.write(fd, ffs_descriptors())
          os.write(fd, ffs_strings())
        except OSError:
          os.close(fd)
          raise
        _ep0 = fd
        threading.Thread(target=_ep0_events, args=(fd,), daemon=True).start()
      subprocess.run(["sudo", "sh", "-c", f"echo {UDC.name} > {GADGET}/UDC"], capture_output=True, timeout=10, check=True)
    except (OSError, subprocess.SubprocessError) as e:  # retried in 30 s; a laptop that never links leaves the chestnut path as it was
      last_error = f"{e!r} {getattr(e, 'stderr', b'') or b''!r}"
  return link_up()


last_error = ""  # why the last gadget bring-up failed, for link_bench and ssh debugging


class Watchdog:
  """Per-frame round-trip latency: .lagging on a high rolling mean, raises after consecutive slow frames."""
  def __init__(self):
    self.window: deque[float] = deque(maxlen=LAG_WINDOW)
    self.slow = 0
    self.lagging = False

  def frame(self, dt: float) -> None:
    self.window.append(dt)
    self.slow = self.slow + 1 if dt > LAG_FRAME else 0
    if self.slow >= LAG_FRAMES:
      raise RuntimeError(f"laptop gpu slow: {LAG_FRAMES} frames over {LAG_FRAME * 1e3:.0f} ms")
    self.lagging = len(self.window) == LAG_WINDOW and sum(self.window) / LAG_WINDOW > LAG_MEAN


class LaptopModel:
  chestnut = True  # modeld treats it as the big model: modelV2.big, and any failure falls back to the small model

  def __init__(self, small, sock: socket.socket, hello: dict):
    from openpilot.selfdrive.modeld.parse_model_outputs import Parser
    self.small, self.sock = small, sock
    self.vision_input_names = small.vision_input_names
    self.output_slices = {k: slice(*v) for k, v in hello["output_slices"].items()}
    self.output_bytes = hello["output_numel"] * 4
    self.parser = Parser()
    self.standby: dict[str, np.ndarray] | None = None  # the small model's output for the frame in flight
    self.seq = 0
    self.watchdog = Watchdog()
    offsets, size = layout(hello["feed"])
    self.tx = bytearray(size)
    self.slots = {name: np.ndarray(shape, dtype=dtype, buffer=self.tx, offset=offsets[name]) for name, shape, dtype in hello["feed"]}
    self.rx = bytearray(REPLY.size)
    warped = small.run_warp(**small.warp_inputs).numpy()
    if warped.size != self.slots['new_img'].size or warped.dtype != self.slots['new_img'].dtype:
      raise RuntimeError(f"comma warp gives {warped.dtype}{warped.shape}, laptop model takes {self.slots['new_img'].dtype}{self.slots['new_img'].shape}")

  @property
  def lagging(self) -> bool:
    return self.watchdog.lagging

  def run(self, bufs, transforms, inputs, after_enqueue=None) -> dict[str, np.ndarray]:
    # The comma's small model takes every frame too, exactly as ModelState.run would, while the laptop computes (its GPU
    # would idle waiting): on any laptop failure modeld drives this same frame on self.standby, temporal state current.
    s = self.small
    for i, key in enumerate(self.vision_input_names):
      np.copyto(s.frames[i], np.frombuffer(bufs[key].data, dtype=np.uint8, count=s.frame_copy_size))
      s.npy['tfm'][i] = transforms[key]
    inputs['desire_pulse'][0] = 0  # the model decides when an action completes: desire is a rising-edge pulse
    desire = np.where(inputs['desire_pulse'] - s.prev_desire > .99, inputs['desire_pulse'], 0)
    s.prev_desire[:] = inputs['desire_pulse']
    s.npy['desire'][:] = desire
    s.npy['traffic_convention'][:] = inputs['traffic_convention']
    s.npy['action_t'][:] = inputs['action_t']
    if hasattr(s, 'copy_inputs'):
      s.copy_inputs()
    else:
      s.input_device.copy_from(s.input_host)
    s.input_queues['new_img'] = s.run_warp(**s.warp_inputs)  # one warp feeds both models
    self.slots['new_img'][...] = s.input_queues['new_img'].numpy().reshape(self.slots['new_img'].shape)
    self.slots['desire'][...] = desire
    self.slots['traffic_convention'][...] = inputs['traffic_convention']
    self.slots['action_t'][...] = inputs['action_t']

    self.seq += 1
    self.standby = None
    t0 = time.perf_counter()
    FRAME.pack_into(self.tx, 0, self.seq)
    try:
      self.sock.sendall(self.tx)
      if after_enqueue is not None:
        after_enqueue()
    finally:
      s.run_model(output_buffers=s.outputs, **s.input_queues)
      raw_standby = s.copy_outputs().numpy()[0] if hasattr(s, 'copy_outputs') else s.outputs['outputs'].numpy()[0]
      for name, next_name in getattr(s, 'state_pairs', {}).items():
        s.input_queues[name], s.outputs[next_name] = s.outputs[next_name], s.input_queues[name]
      self.standby = s.parser.parse_outputs(s.slice_outputs(raw_standby, s.output_slices))
    self.sock.settimeout(FIRST_FRAME_TIMEOUT if self.seq == 1 else FRAME_TIMEOUT)
    recv_into(self.sock, memoryview(self.rx))
    seq, = REPLY.unpack(self.rx)
    model_output = np.empty(self.output_bytes // 4, dtype=np.float32)
    recv_into(self.sock, memoryview(model_output).cast('B'))
    done = time.perf_counter()
    self.watchdog.frame((self.sock.rx_time if t0 < getattr(self.sock, "rx_time", 0.) < done else done) - t0)
    if seq != self.seq or not np.all(np.isfinite(model_output)):
      raise RuntimeError(f"laptop sent a bad frame (seq {seq} != {self.seq} or not finite)")
    outputs = self.parser.parse_outputs({k: model_output[np.newaxis, v] for k, v in self.output_slices.items()})
    if os.getenv('SEND_RAW_PRED'):
      outputs['raw_pred'] = model_output.copy()
    return outputs


def selected_model(bundle: dict | None) -> tuple[str, str]:
  """(ref, name) the laptop should run: the chestnut model picked on the comma or in sunnylink, else DEFAULT_MODEL."""
  return (bundle["ref"], bundle.get("display_name") or bundle["ref"]) if bundle and bundle.get("ref") else DEFAULT_MODEL


def connect() -> tuple[UsbConn, dict]:
  """Handshake with the laptop server (blocks up to ~65 s); raises on any problem."""
  from openpilot.common.params import Params
  sock = usb_conn()
  try:
    hello = handshake(sock, *selected_model(Params().get("ModelManager_ActiveBundleChestnut")))
    if not hello.get("ok"):
      raise RuntimeError(hello.get("error"))
    if sorted(name for name, _, _ in hello["feed"]) != sorted(FEED):
      raise RuntimeError(f"laptop model takes {[n for n, _, _ in hello['feed']]}, this modeld fills {FEED}")
    sock.settimeout(FRAME_TIMEOUT)
    return sock, hello
  except BaseException:
    sock.close()
    raise
