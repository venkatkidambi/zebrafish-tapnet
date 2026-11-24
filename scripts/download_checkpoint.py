"""Download the official model with a pinned SHA256; never load unverified weights."""
import argparse
import hashlib
from pathlib import Path
import urllib.request
import uuid

URL = "https://storage.googleapis.com/dm-tapnet/bootstap/bootstapir_checkpoint_v2.pt"
SHA256 = "8493c7a69e02c85b9382fbb3c7b8b539b36bc08ede744b9e99feb739a0129f4b"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", nargs="?", type=Path, default=Path("checkpoints/bootstapir_checkpoint_v2.pt"))
    args = parser.parse_args()
    if args.output.exists():
        with args.output.open("rb") as handle:
            if hashlib.file_digest(handle, "sha256").hexdigest() != SHA256:
                raise ValueError("Existing checkpoint has the wrong checksum; refusing to overwrite")
        print("Existing checkpoint checksum verified")
        return
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(args.output.name + ".partial." + uuid.uuid4().hex)
    digest = hashlib.sha256()
    try:
        with urllib.request.urlopen(URL, timeout=60) as response, temporary.open("xb") as handle:
            while block := response.read(1024 * 1024):
                handle.write(block)
                digest.update(block)
        if digest.hexdigest() != SHA256:
            raise ValueError("Downloaded checkpoint checksum mismatch")
        # link() refuses to replace an existing output.
        args.output.hardlink_to(temporary)
        temporary.unlink()
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    print(f"Verified {args.output}: {SHA256}")


if __name__ == "__main__":
    main()
