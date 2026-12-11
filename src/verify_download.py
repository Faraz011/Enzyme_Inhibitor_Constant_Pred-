"""Verify a downloaded BindingDB archive against its published md5.

Why this exists: as of 2026-11-30 bindingdb.org serves an EXPIRED TLS
certificate, so an HTTPS download fails verification and a plain-HTTP download
is unauthenticated. BindingDB publishes an md5 for every archive, so whichever
route the file arrives by, its integrity can be checked before it is trusted.

A same-channel md5 does not defend against a determined man-in-the-middle (it
could be altered too). For independent confirmation, open the md5 URL in a
browser over HTTPS, accept the certificate warning once, and compare the digest
by eye against what this prints.

Usage:
    python -I src/verify_download.py data/raw/BindingDB_All_202611_tsv.zip
    python -I src/verify_download.py data/raw/x.zip --md5 d41d8cd98f00b204e9800998ecf8427e
"""

from __future__ import annotations

import argparse
import hashlib
import re
import sys
import urllib.request
from pathlib import Path

BASE = "bindingdb.org/rwd/bind/downloads"


def md5_of(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.md5()
    total = path.stat().st_size
    seen = 0
    next_mark = 10  # report every 10%, so captured output stays readable
    with path.open("rb") as fh:
        while True:
            buf = fh.read(chunk)
            if not buf:
                break
            h.update(buf)
            seen += len(buf)
            pct = 100.0 * seen / total if total else 100.0
            if pct >= next_mark:
                print(f"  hashing {pct:3.0f}%", flush=True)
                next_mark += 10
    return h.hexdigest()


def published_md5(name: str, scheme: str) -> str | None:
    url = f"{scheme}://www.{BASE}/{name.replace('.zip', '.md5')}"
    print(f"  fetching {url}")
    try:
        with urllib.request.urlopen(url, timeout=60) as r:  # noqa: S310
            body = r.read(4096).decode("utf-8", "replace")
    except Exception as e:
        print(f"  could not fetch published md5: {e.__class__.__name__}: {e}")
        return None
    m = re.search(r"\b([0-9a-fA-F]{32})\b", body)
    if not m:
        print(f"  no md5 found in response: {body[:120]!r}")
        return None
    return m.group(1).lower()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("path", type=Path)
    ap.add_argument("--md5", help="expected digest, if you have it by hand")
    ap.add_argument("--scheme", default="http", choices=["http", "https"],
                    help="scheme for fetching the published md5 (default http, "
                         "because the site's certificate is expired)")
    args = ap.parse_args()

    if not args.path.exists():
        print(f"ERROR: {args.path} does not exist", file=sys.stderr)
        return 2

    size = args.path.stat().st_size
    print(f"file   : {args.path}")
    print(f"size   : {size:,} bytes ({size / 1e6:.2f} MB)")

    actual = md5_of(args.path)
    print(f"md5    : {actual}")

    expected = args.md5.lower() if args.md5 else published_md5(args.path.name, args.scheme)
    if not expected:
        print("\nRESULT : UNVERIFIED - no expected digest available.")
        print("         Compare the md5 above against the value shown on the "
              "BindingDB download page before using this file.")
        return 1

    print(f"expected: {expected}")
    if actual == expected:
        print("\nRESULT : OK - digest matches.")
        return 0
    print("\nRESULT : MISMATCH - do not use this file. Re-download it.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
