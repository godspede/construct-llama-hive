"""Export the flag offset (relay/evals.py puzzle writes flag.pt) to the raw file the patched llama-server reads as FLAG_FILE.

Layout of flag.f32 (no header): little-endian float32, C order of the torch tensor [n_core, 4, hidden], i.e. layer-major
(the 12 looped layers in order), then the message input (q, k, v, ffn), then the hidden unit. 12 x 4 x 2304 = 110,592 floats =
442,368 bytes. In llama.cpp (src/models/inkling2-loop.cpp, `relay_flag_input`) it is one tensor ggml [n_embd, 4, n_core], and layer l
reads the slice [:, :, l]; the same bytes, read with ggml's fastest-first order.

usage: python relay/export_flag.py [--src <HIVE_SCRATCH_ROOT>\\relay\\results\\flag.pt] [--out <HIVE_SCRATCH_ROOT>\\relay\\results\\flag.f32]
       python relay/export_flag.py --check FILE.f32      read it back and print its shape and norm
"""

import os
import sys
from pathlib import Path as _Path

_REPO_ROOT = _Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
from hive import local_config as _lc  # noqa: E402

_SCRATCH = str(_lc.get_path("scratch_root", "HIVE_SCRATCH_ROOT", _REPO_ROOT / "build"))
import argparse  # noqa: E402
import struct  # noqa: E402

import torch  # noqa: E402

SRC = os.path.join(_SCRATCH, "relay", "results", "flag.pt")
OUT = os.path.join(_SCRATCH, "relay", "results", "flag.f32")
SHAPE = (12, 4, 2304)


def to_bytes(t):
    """Raw little-endian float32 bytes of a [n_core, 4, hidden] tensor, C order."""
    if t.dim() != 3 or t.shape[1] != 4:
        raise ValueError(f"flag must be [n_core, 4, hidden], got {tuple(t.shape)}")
    a = t.detach().to(torch.float32).contiguous().cpu().numpy()
    return a.astype("<f4").tobytes()


def from_bytes(b, shape=SHAPE):
    n = shape[0] * shape[1] * shape[2]
    if len(b) != 4 * n:
        raise ValueError(f"{len(b)} bytes, expected {4 * n} for {shape}")
    return torch.tensor(struct.unpack(f"<{n}f", b), dtype=torch.float32).reshape(shape)


def main(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--src", default=SRC)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--check", default=None)
    a = ap.parse_args(argv)
    if a.check:
        t = from_bytes(_Path(a.check).read_bytes())
        print(tuple(t.shape), "mean per-vector norm", float(t.norm(dim=-1).mean()))
        return 0
    t = torch.load(a.src)
    if tuple(t.shape) != SHAPE:
        raise SystemExit(f"{a.src} is {tuple(t.shape)}, expected {SHAPE}")
    with open(a.out, "wb") as f:
        f.write(to_bytes(t))
    print(f"wrote {a.out} ({os.path.getsize(a.out)} bytes) from {a.src}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
