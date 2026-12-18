"""Negotiate the Mac or iOS cable while parked. The last working mode persists."""
import time

from jetlink.comma import gadget
from jetlink.comma.owner import Owner

# Leave time for USB enumeration, DHCP on iOS and the initial Jetlink hello.
PROBE_SECONDS = 18.0
UNPLUG_SECONDS = 2.0


class CableOwner(Owner):
  confirmed = False
  probe_at = None
  unplugged_at = None

  def note_server(self, borrower, fields):
    self.confirmed = True
    super().note_server(borrower, fields)

  def far_end_sleeps(self):
    # Keep the USB interface available for a cable attached after startup.
    return False

  def step(self):
    if self.settings.offroad() and self.settings.params.get_bool('jetlink/manual') is not True:
      self.probe_cable(time.monotonic())
    else:
      self.probe_at = None
    super().step()

  def probe_cable(self, now):
    mode = self.settings.mode()
    if mode not in ('usb', 'ios') or self.shutting_down or gadget.pending_shutdown():
      self.probe_at = None
      return

    orientation = gadget.cc_orientation()
    connected = bool(orientation) if orientation is not None else gadget.host_attached()
    if not connected:
      self.probe_at = None
      if self.unplugged_at is None:
        self.unplugged_at = now
      if now - self.unplugged_at >= UNPLUG_SECONDS:
        self.confirmed = False
        self.had_host = False
      return

    self.unplugged_at = None
    if self.confirmed or self._peer or self.dialed:
      self.probe_at = None
      return
    if self.probe_at is None:
      self.probe_at = now + PROBE_SECONDS
      return
    if now < self.probe_at or self.built_ios != (mode == 'ios'):
      return

    # A Mac speaks directly over FunctionFS. An iPhone needs a USB network.
    # Let the normal owner stop its worker and rebuild only while offroad.
    if self.settings.params.get_bool(self.settings.keys.offroad) is not True:
      return
    if self.confirmed or self.settings.mode() != mode:
      return
    gadget.write_record(self.settings.params.path(self.settings.keys.link), 2 if mode == 'usb' else 1)
    self.seen = {}
    self.probe_at = None
