"""
The laptop end of the comma's aux-port bulk link (openpilot/selfdrive/modeld/laptop.py's FunctionFS gadget),
through Windows' inbox WinUSB driver by ctypes: nothing to install. Socket-like, so the protocol code is shared.
"""
import ctypes
import struct
import sys
import uuid

SHORT_PACKET_TERMINATE, PIPE_TRANSFER_TIMEOUT, ALLOW_PARTIAL_READS, AUTO_FLUSH, RAW_IO = 0x01, 0x03, 0x05, 0x06, 0x07
ERROR_SEM_TIMEOUT, ERROR_INSUFFICIENT_BUFFER = 121, 122


class GUID(ctypes.Structure):
  _fields_ = [("Data1", ctypes.c_ulong), ("Data2", ctypes.c_ushort), ("Data3", ctypes.c_ushort), ("Data4", ctypes.c_ubyte * 8)]


class SP_DEVICE_INTERFACE_DATA(ctypes.Structure):
  _fields_ = [("cbSize", ctypes.c_ulong), ("InterfaceClassGuid", GUID), ("Flags", ctypes.c_ulong), ("Reserved", ctypes.c_void_p)]


class USB_INTERFACE_DESCRIPTOR(ctypes.Structure):
  _fields_ = [(n, ctypes.c_ubyte) for n in ("bLength", "bDescriptorType", "bInterfaceNumber", "bAlternateSetting", "bNumEndpoints",
                                             "bInterfaceClass", "bInterfaceSubClass", "bInterfaceProtocol", "iInterface")]


class WINUSB_PIPE_INFORMATION(ctypes.Structure):
  _fields_ = [("PipeType", ctypes.c_int), ("PipeId", ctypes.c_ubyte), ("MaximumPacketSize", ctypes.c_ushort), ("Interval", ctypes.c_ubyte)]


def guid(s: str) -> GUID:
  u = uuid.UUID(s)
  return GUID(u.time_low, u.time_mid, u.time_hi_version, (ctypes.c_ubyte * 8)(*u.bytes[8:]))


def _dlls():
  k32 = ctypes.WinDLL("kernel32", use_last_error=True)
  sa = ctypes.WinDLL("setupapi", use_last_error=True)
  wu = ctypes.WinDLL("winusb", use_last_error=True)
  k32.CreateFileW.restype = ctypes.c_void_p
  k32.CreateFileW.argtypes = [ctypes.c_wchar_p, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_void_p, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_void_p]
  k32.CloseHandle.argtypes = [ctypes.c_void_p]
  sa.SetupDiGetClassDevsW.restype = ctypes.c_void_p
  sa.SetupDiGetClassDevsW.argtypes = [ctypes.POINTER(GUID), ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong]
  sa.SetupDiEnumDeviceInterfaces.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(GUID), ctypes.c_ulong, ctypes.POINTER(SP_DEVICE_INTERFACE_DATA)]
  sa.SetupDiGetDeviceInterfaceDetailW.argtypes = [ctypes.c_void_p, ctypes.POINTER(SP_DEVICE_INTERFACE_DATA), ctypes.c_void_p, ctypes.c_ulong,
                                                  ctypes.POINTER(ctypes.c_ulong), ctypes.c_void_p]
  sa.SetupDiDestroyDeviceInfoList.argtypes = [ctypes.c_void_p]
  wu.WinUsb_Initialize.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
  wu.WinUsb_Free.argtypes = [ctypes.c_void_p]
  wu.WinUsb_QueryInterfaceSettings.argtypes = [ctypes.c_void_p, ctypes.c_ubyte, ctypes.POINTER(USB_INTERFACE_DESCRIPTOR)]
  wu.WinUsb_QueryPipe.argtypes = [ctypes.c_void_p, ctypes.c_ubyte, ctypes.c_ubyte, ctypes.POINTER(WINUSB_PIPE_INFORMATION)]
  wu.WinUsb_SetPipePolicy.argtypes = [ctypes.c_void_p, ctypes.c_ubyte, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_void_p]
  for f in (wu.WinUsb_ReadPipe, wu.WinUsb_WritePipe):
    f.argtypes = [ctypes.c_void_p, ctypes.c_ubyte, ctypes.c_void_p, ctypes.c_ulong, ctypes.POINTER(ctypes.c_ulong), ctypes.c_void_p]
  return k32, sa, wu


def find(interface_guid: str) -> str | None:
  """Device path of the first present device that registered this WinUSB interface GUID, or None."""
  if sys.platform != "win32":
    return None
  _, sa, _ = _dlls()
  g = guid(interface_guid)
  h = sa.SetupDiGetClassDevsW(ctypes.byref(g), None, None, 0x02 | 0x10)  # DIGCF_PRESENT | DIGCF_DEVICEINTERFACE
  if h in (None, ctypes.c_void_p(-1).value):
    return None
  try:
    ifd = SP_DEVICE_INTERFACE_DATA(cbSize=ctypes.sizeof(SP_DEVICE_INTERFACE_DATA))
    if not sa.SetupDiEnumDeviceInterfaces(h, None, ctypes.byref(g), 0, ctypes.byref(ifd)):
      return None
    need = ctypes.c_ulong()
    sa.SetupDiGetDeviceInterfaceDetailW(h, ctypes.byref(ifd), None, 0, ctypes.byref(need), None)
    buf = ctypes.create_string_buffer(need.value)
    struct.pack_into("<I", buf, 0, 8 if ctypes.sizeof(ctypes.c_void_p) == 8 else 6)  # cbSize of SP_DEVICE_INTERFACE_DETAIL_DATA_W
    if not sa.SetupDiGetDeviceInterfaceDetailW(h, ctypes.byref(ifd), buf, need, None, None):
      return None
    return ctypes.wstring_at(ctypes.addressof(buf) + 4)
  finally:
    sa.SetupDiDestroyDeviceInfoList(h)


class UsbHost:
  """Socket-like: sendall / recv_into / settimeout / close. Reads ask for exactly what the protocol needs; WinUSB keeps the rest
  of a packet for the next read (ALLOW_PARTIAL_READS, its default). Writes end with a zero-length packet when they fill the
  last packet exactly, so the comma's chunked reads always complete."""
  def __init__(self, path: str):
    self.k32, _, self.wu = _dlls()
    self.file = self.k32.CreateFileW(path, 0xC0000000, 0x3, None, 3, 0x40000080, None)  # R|W, share R|W, OPEN_EXISTING, OVERLAPPED
    if self.file in (None, ctypes.c_void_p(-1).value):
      raise OSError(f"open {path}: error {ctypes.get_last_error()}")
    self.h = ctypes.c_void_p()
    if not self.wu.WinUsb_Initialize(self.file, ctypes.byref(self.h)):
      e = ctypes.get_last_error()
      self.k32.CloseHandle(self.file)
      raise OSError(f"WinUsb_Initialize: error {e}")
    try:
      desc = USB_INTERFACE_DESCRIPTOR()
      self._ok(self.wu.WinUsb_QueryInterfaceSettings(self.h, 0, ctypes.byref(desc)), "QueryInterfaceSettings")
      self.pipe_in = self.pipe_out = None
      for i in range(desc.bNumEndpoints):
        p = WINUSB_PIPE_INFORMATION()
        self._ok(self.wu.WinUsb_QueryPipe(self.h, 0, i, ctypes.byref(p)), "QueryPipe")
        if p.PipeType == 2:  # bulk
          if p.PipeId & 0x80:
            self.pipe_in = p.PipeId
          else:
            self.pipe_out = p.PipeId
      if self.pipe_in is None or self.pipe_out is None:
        raise OSError("comma link has no bulk IN/OUT pair")
      for pipe, policy, value in ((self.pipe_out, SHORT_PACKET_TERMINATE, 1),
                                  # exact-size reads: keep the rest of a packet for the next read (WinUSB's defaults, set anyway)
                                  (self.pipe_in, ALLOW_PARTIAL_READS, 1), (self.pipe_in, AUTO_FLUSH, 0), (self.pipe_in, RAW_IO, 0)):
        v = ctypes.c_ubyte(value)
        self._ok(self.wu.WinUsb_SetPipePolicy(self.h, pipe, policy, 1, ctypes.byref(v)), "SetPipePolicy")
      self._set_timeout(self.pipe_out, 2.)  # a comma that stops reading ends the session instead of hanging the server
      self.settimeout(None)
    except BaseException:
      self.close()
      raise

  def _ok(self, ok, what: str) -> None:
    if not ok:
      e = ctypes.get_last_error()
      raise (TimeoutError if e == ERROR_SEM_TIMEOUT else ConnectionError)(f"WinUsb_{what}: error {e}")

  def _set_timeout(self, pipe: int, t: float | None) -> None:
    ms = ctypes.c_ulong(0 if t is None else max(1, int(t * 1000)))  # 0: wait forever
    self._ok(self.wu.WinUsb_SetPipePolicy(self.h, pipe, PIPE_TRANSFER_TIMEOUT, 4, ctypes.byref(ms)), "SetPipePolicy")

  def settimeout(self, t: float | None) -> None:
    self._set_timeout(self.pipe_in, t)

  def setsockopt(self, *args) -> None:
    pass

  def recv_into(self, view) -> int:
    n = min(len(view), 1 << 22)
    buf = (ctypes.c_ubyte * n).from_buffer(view)
    got = ctypes.c_ulong()
    while not got.value:  # a zero-length packet carries nothing: read on
      self._ok(self.wu.WinUsb_ReadPipe(self.h, self.pipe_in, buf, n, ctypes.byref(got), None), "ReadPipe")
    return got.value

  def sendall(self, data) -> None:
    buf = (ctypes.c_ubyte * len(data)).from_buffer_copy(data)
    done = ctypes.c_ulong()
    self._ok(self.wu.WinUsb_WritePipe(self.h, self.pipe_out, buf, len(data), ctypes.byref(done), None), "WritePipe")
    if done.value != len(data):
      raise ConnectionError(f"WinUsb_WritePipe wrote {done.value} of {len(data)}")

  def close(self) -> None:
    if self.h:
      self.wu.WinUsb_Free(self.h)
      self.h = ctypes.c_void_p()
    if self.file:
      self.k32.CloseHandle(self.file)
      self.file = None
