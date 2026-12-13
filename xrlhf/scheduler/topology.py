"""GPU order that keeps NVLink-bridged GPUs next to each other.

Ray hands out GPUs in the order of ``CUDA_VISIBLE_DEVICES``, two per TP-2 actor and two for the
learner's ranks. On a node whose bridges do not join neighbouring indices (for example 0-3, 1-4,
2-7, 5-6), the default order puts every pair on PCIe, so the engines' tensor-parallel all-reduce
and the learner's FSDP traffic cross the host bridge.

    python -m xrlhf.scheduler.topology          # prints e.g. 0,3,1,4,2,7,5,6

``scripts/run.sh`` uses it for ``GPU_ORDER=auto``.
"""

from __future__ import annotations

import re
import subprocess
import sys

_ANSI = re.compile(r"\x1b\[[0-9;]*m")
_ROW = re.compile(r"^GPU(\d+)\s")
_LINK = re.compile(r"^NV(\d+)$")


def nvlink_matrix(topo_text: str) -> dict[int, dict[int, int]]:
    """``nvidia-smi topo -m`` output -> {gpu: {peer: bonded NVLinks}} (no entry without a bridge)."""
    links: dict[int, dict[int, int]] = {}
    for raw in topo_text.splitlines():
        line = _ANSI.sub("", raw).strip()
        row = _ROW.match(line)
        if not row:
            continue
        gpu = int(row.group(1))
        links.setdefault(gpu, {})
        # one cell per GPU column, then affinity columns; a cell is "X", "NV4", "NODE", ...
        for peer, cell in enumerate(line.split()[1:]):
            match = _LINK.match(cell)
            if match:
                links[gpu][peer] = int(match.group(1))
    return links


def paired_order(topo_text: str) -> list[int]:
    """All GPUs, lowest index first, each followed by its best-connected free NVLink peer."""
    links = nvlink_matrix(topo_text)
    order: list[int] = []
    for gpu in sorted(links):
        if gpu in order:
            continue
        order.append(gpu)
        peers = [(count, -peer) for peer, count in links[gpu].items() if peer not in order and peer in links]
        if peers:
            order.append(-max(peers)[1])
    return order


def main() -> int:
    try:
        topo = subprocess.run(["nvidia-smi", "topo", "-m"], capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError) as exc:
        print(f"nvidia-smi topo -m failed: {exc}", file=sys.stderr)
        return 1
    order = paired_order(topo)
    if not order:
        print("no GPU rows in nvidia-smi topo -m", file=sys.stderr)
        return 1
    print(",".join(str(g) for g in order))
    return 0


if __name__ == "__main__":
    sys.exit(main())
