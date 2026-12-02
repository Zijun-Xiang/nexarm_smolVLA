"""Find the OpenCV (DirectShow) index of each camera of this desk by its USB identity.

Windows renumbers the cameras whenever one is plugged in or out, so a fixed index silently ends
up on the wrong camera. This looks the cameras up by a piece of their USB device path instead.

    python scripts/find_cameras.py                       list all cameras
    python scripts/find_cameras.py top=pid_9221 wrist=a&2a08c1e1
        prints "top=0 wrist=2"; exits with an error if one is missing or matches twice
"""

from __future__ import annotations

import sys


def list_cameras() -> list[tuple[str, str]]:
    """(friendly name, device path) of every video input, in the order OpenCV numbers them."""
    from comtypes import GUID, client
    from comtypes.persist import IPropertyBag
    from pygrabber.dshow_core import ICreateDevEnum
    from pygrabber.dshow_ids import DeviceCategories, clsids

    dev_enum = client.CreateObject(clsids.CLSID_SystemDeviceEnum, interface=ICreateDevEnum)
    monikers = dev_enum.CreateClassEnumerator(GUID(DeviceCategories.VideoInputDevice), dwFlags=0)
    found = []
    moniker, count = monikers.Next(1)
    while count > 0:
        bag = moniker.BindToStorage(0, 0, IPropertyBag._iid_).QueryInterface(IPropertyBag)
        name = bag.Read("FriendlyName", pErrorLog=None)
        try:
            path = bag.Read("DevicePath", pErrorLog=None)
        except Exception:  # noqa: BLE001  virtual cameras have no device path
            path = ""
        found.append((str(name), str(path).lower()))
        moniker, count = monikers.Next(1)
    return found


def main() -> int:
    cameras = list_cameras()
    wanted = dict(arg.split("=", 1) for arg in sys.argv[1:])
    if not wanted:
        for i, (name, path) in enumerate(cameras):
            print(f"{i}: {name}  {path}")
        return 0
    result = []
    for role, needle in wanted.items():
        hits = [i for i, (_, path) in enumerate(cameras) if needle.lower() in path]
        if len(hits) != 1:
            problem = "is not plugged in" if not hits else f"matches {len(hits)} cameras"
            print(f"The '{role}' camera ({needle}) {problem}. Connected cameras:", file=sys.stderr)
            for i, (name, path) in enumerate(cameras):
                print(f"  {i}: {name}  {path}", file=sys.stderr)
            return 1
        result.append(f"{role}={hits[0]}")
    print(" ".join(result))
    return 0


if __name__ == "__main__":
    sys.exit(main())
