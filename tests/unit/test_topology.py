from xrlhf.scheduler.topology import nvlink_matrix, paired_order

# `nvidia-smi topo -m` on the 8x A6000 testbed (header underlined with ANSI codes, tab-separated)
A6000 = (
    "\t\x1b[4mGPU0\tGPU1\tGPU2\tGPU3\tGPU4\tGPU5\tGPU6\tGPU7\tCPU Affinity\tNUMA Affinity\tGPU NUMA ID\x1b[0m\n"
    "GPU0\t X \tNODE\tNODE\tNV4\tSYS\tSYS\tSYS\tSYS\t0-63,128-191\t0\t\tN/A\n"
    "GPU1\tNODE\t X \tNODE\tNODE\tNV4\tSYS\tSYS\tSYS\t0-63,128-191\t0\t\tN/A\n"
    "GPU2\tNODE\tNODE\t X \tNODE\tSYS\tSYS\tSYS\tNV4\t0-63,128-191\t0\t\tN/A\n"
    "GPU3\tNV4\tNODE\tNODE\t X \tSYS\tSYS\tSYS\tSYS\t0-63,128-191\t0\t\tN/A\n"
    "GPU4\tSYS\tNV4\tSYS\tSYS\t X \tNODE\tNODE\tNODE\t64-127,192-255\t1\t\tN/A\n"
    "GPU5\tSYS\tSYS\tSYS\tSYS\tNODE\t X \tNV4\tNODE\t64-127,192-255\t1\t\tN/A\n"
    "GPU6\tSYS\tSYS\tSYS\tSYS\tNODE\tNV4\t X \tNODE\t64-127,192-255\t1\t\tN/A\n"
    "GPU7\tSYS\tSYS\tNV4\tSYS\tNODE\tNODE\tNODE\t X \t64-127,192-255\t1\t\tN/A\n"
    "\nLegend:\n\n  X    = Self\n  NV#  = Connection traversing a bonded set of # NVLinks\n"
)


def test_nvlink_matrix_reads_the_bridges():
    links = nvlink_matrix(A6000)
    assert sorted(links) == list(range(8))
    assert links[0] == {3: 4} and links[3] == {0: 4}
    assert links[2] == {7: 4} and links[5] == {6: 4}


def test_paired_order_puts_bridged_gpus_together():
    assert paired_order(A6000) == [0, 3, 1, 4, 2, 7, 5, 6]


def test_paired_order_without_bridges_keeps_the_index_order():
    plain = "\tGPU0\tGPU1\tGPU2\tCPU Affinity\nGPU0\t X \tPIX\tSYS\t0-15\nGPU1\tPIX\t X \tSYS\t0-15\nGPU2\tSYS\tSYS\t X \t16-31\n"
    assert nvlink_matrix(plain) == {0: {}, 1: {}, 2: {}}
    assert paired_order(plain) == [0, 1, 2]


def test_paired_order_prefers_the_wider_bridge_and_uses_each_gpu_once():
    # every GPU bridged to every other (a switch-based server): pair by link count, then by index
    full = (
        "\tGPU0\tGPU1\tGPU2\tGPU3\n"
        "GPU0\t X \tNV1\tNV2\tNV1\n"
        "GPU1\tNV1\t X \tNV1\tNV2\n"
        "GPU2\tNV2\tNV1\t X \tNV1\n"
        "GPU3\tNV1\tNV2\tNV1\t X \n"
    )
    assert paired_order(full) == [0, 2, 1, 3]
    assert paired_order("no gpu rows here") == []
