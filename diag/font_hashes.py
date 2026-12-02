"""Checksums of Helvetica.ttc and native-hinting failures per face (temporary).

Prints SHA-1 (as macOS `shasum` gives it) and SHA-256 of the file, the SHA-1
of each face's hinting tables, and the sizes at which any ASCII letter or
digit fails to load with LoadFlags.DEFAULT.
"""

import hashlib
import os
import platform
import string

import matplotlib
import matplotlib.ft2font as ft
from fontTools.ttLib import TTCollection

FONT = os.environ.get("DIAG_FONT", "/System/Library/Fonts/Helvetica.ttc")
CHARS = string.ascii_letters + string.digits

data = open(FONT, "rb").read()
print("macOS", platform.mac_ver()[0], platform.machine(), "| matplotlib",
      matplotlib.__version__, "| FreeType", ft.__freetype_version__)
print(f"{FONT}: {len(data)} bytes")
print("sha1  ", hashlib.sha1(data).hexdigest())
print("sha256", hashlib.sha256(data).hexdigest())
for i, face in enumerate(TTCollection(FONT, lazy=True).fonts):
    name = face["name"]
    print(f"face {i}: {name.getDebugName(1)!r} {name.getDebugName(2)!r},"
          f" version {name.getDebugName(5)!r}")
    for tag in ("fpgm", "prep", "cvt "):
        if tag in face.reader:
            raw = face.reader[tag]
            print(f"  {tag!r}: {len(raw)} bytes, sha1 {hashlib.sha1(raw).hexdigest()}")
    font = ft.FT2Font(FONT, face_index=i)
    failing = {}
    for ppem in range(1, 16):
        font.set_size(ppem, 72)
        bad = []
        for c in CHARS:
            try:
                font.load_glyph(font.get_char_index(ord(c)), flags=ft.LoadFlags.DEFAULT)
            except RuntimeError:
                bad.append(c)
        if bad:
            failing[ppem] = len(bad)
    print("  px/em with failures (count of", len(CHARS), "characters):", failing or "none")
