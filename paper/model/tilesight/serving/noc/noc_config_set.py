from tilesight.serving.noc.noc_topo import Hierarchy
from tilesight.serving.noc.noc_topo import PortSpread
from tilesight.serving.noc.noc_topo import make_all2all
from tilesight.serving.noc.noc_topo import make_switch


def h200x8():
    avg_single_bw = 370e9
    L1 = make_switch(8, hop_latency=2.5/2/1e6, link_bandwidth=avg_single_bw, switch_center_in_bw=avg_single_bw*8, switch_center_out_bw=avg_single_bw*8)
    # padding
    L2 = make_switch(1, hop_latency=0, link_bandwidth=avg_single_bw*10, switch_center_in_bw=avg_single_bw*10*8, switch_center_out_bw=avg_single_bw*10*8)
    L3 = make_switch(1, hop_latency=0, link_bandwidth=avg_single_bw*10, switch_center_in_bw=avg_single_bw*10*8, switch_center_out_bw=avg_single_bw*10*8)

    topo = Hierarchy(layers=[L3, L2, L1], port_spread=PortSpread.EVEN, node_mapper=None, name="h200x8")
    return topo


def mi325x_all2all(num_nodes: int):
    # MI325X XGMI: model the inner GPU island as pairwise direct links so
    # concurrent all-to-all pairs do not share a synthetic switch center.
    xgmi_bw = 49e9
    hop_latency = 4.85 / 1e6
    L1 = make_all2all(1, num_nodes, hop_latency=hop_latency, link_bandwidth=xgmi_bw)
    # Padding layers keep the three-level hierarchy shape expected elsewhere.
    no_inter_bw = xgmi_bw * 10
    L2 = make_switch(
        1,
        hop_latency=0,
        link_bandwidth=no_inter_bw,
        switch_center_in_bw=no_inter_bw * num_nodes,
        switch_center_out_bw=no_inter_bw * num_nodes,
    )
    L3 = make_switch(
        1,
        hop_latency=0,
        link_bandwidth=no_inter_bw,
        switch_center_in_bw=no_inter_bw * num_nodes,
        switch_center_out_bw=no_inter_bw * num_nodes,
    )
    topo = Hierarchy(layers=[L3, L2, L1], port_spread=PortSpread.EVEN, node_mapper=None, name=f"mi325x{num_nodes}_all2all")
    return topo


def mi325x4_all2all():
    return mi325x_all2all(4)


def mi325x8_all2all():
    return mi325x_all2all(8)


def b200_8x1_8():
    # from nvbandwidth test, 757.02GB/s
    nvlink_bw = 757.02e9
    ib_bw = 800e9 
    node_num=1

    L1 = make_switch(8, hop_latency=2.5/2/1e6, link_bandwidth=nvlink_bw, switch_center_in_bw=nvlink_bw*8, switch_center_out_bw=nvlink_bw*8)
    L2 = make_switch(1, hop_latency=5/1e6, link_bandwidth=ib_bw, switch_center_in_bw=ib_bw*node_num, switch_center_out_bw=ib_bw*node_num)
    L3 = make_switch(1, hop_latency=0, link_bandwidth=ib_bw*10, switch_center_in_bw=ib_bw*10*8, switch_center_out_bw=ib_bw*10*8)


    topo = Hierarchy(layers=[L3, L2, L1], port_spread=PortSpread.EVEN, node_mapper=None, name="b200_8x1_8")
    return topo


def A100x1():
    nvlink_bw = 225e9
    ib_bw = 400e9 
    node_num=1

    L1 = make_switch(1, hop_latency=2.5/2/1e6, link_bandwidth=nvlink_bw, switch_center_in_bw=nvlink_bw*1, switch_center_out_bw=nvlink_bw*1)
    L2 = make_switch(1, hop_latency=5/1e6, link_bandwidth=ib_bw, switch_center_in_bw=ib_bw*node_num, switch_center_out_bw=ib_bw*node_num)
    L3 = make_switch(1, hop_latency=0, link_bandwidth=ib_bw*10, switch_center_in_bw=ib_bw*10*8, switch_center_out_bw=ib_bw*10*8)

    topo = Hierarchy(layers=[L3, L2, L1], port_spread=PortSpread.EVEN, node_mapper=None, name="A100x1")
    return topo


def B6000x2():
    nvlink_bw = 50.8e9
    ib_bw = 50.8e9
    node_num=2

    L1 = make_switch(2, hop_latency=2.5/2/1e6, link_bandwidth=nvlink_bw, switch_center_in_bw=nvlink_bw*2, switch_center_out_bw=nvlink_bw*2)
    L2 = make_switch(1, hop_latency=5/1e6, link_bandwidth=ib_bw, switch_center_in_bw=ib_bw*node_num, switch_center_out_bw=ib_bw*node_num)
    L3 = make_switch(1, hop_latency=0, link_bandwidth=ib_bw*10, switch_center_in_bw=ib_bw*10*8, switch_center_out_bw=ib_bw*10*8)
    topo = Hierarchy(layers=[L3, L2, L1], port_spread=PortSpread.EVEN, node_mapper=None, name="B6000x2")
    return topo


def b200x16():
    """B200 multi-node, 2 nodes x 8 cards each = 16 cards.
    Intra-node NVLink (~370 GB/s avg per card); inter-node IB (~50 GB/s per card)."""
    nvlink_bw = 757.02e9
    ib_bw = 200e9
    L1 = make_switch(8, hop_latency=2.5/2/1e6, link_bandwidth=nvlink_bw,
                     switch_center_in_bw=nvlink_bw*8, switch_center_out_bw=nvlink_bw*8)
    L2 = make_switch(2, hop_latency=25.1/2/1e6, link_bandwidth=ib_bw,
                     switch_center_in_bw=ib_bw*2, switch_center_out_bw=ib_bw*2)
    L3 = make_switch(1, hop_latency=0, link_bandwidth=ib_bw*10,
                     switch_center_in_bw=ib_bw*10*8, switch_center_out_bw=ib_bw*10*8)
    topo = Hierarchy(layers=[L3, L2, L1], port_spread=PortSpread.EVEN,
                     node_mapper=None, name="b200x16")
    return topo


def h200x8_ic_no_nvswitch_machine():
    """H200 multi-node, 2 nodes x 8 cards each = 16 cards.
    Intra-node NVLink (~370 GB/s avg per card); inter-node IB (~50 GB/s per card)."""
    nvlink_bw = 133e9
    ib_bw = 38*4e9
    L1 = make_switch(4, hop_latency=2.5/2/1e6, link_bandwidth=nvlink_bw,
                     switch_center_in_bw=nvlink_bw*4, switch_center_out_bw=nvlink_bw*4)
    L2 = make_switch(2, hop_latency=5/1e6, link_bandwidth=ib_bw,
                     switch_center_in_bw=ib_bw*2, switch_center_out_bw=ib_bw*2)
    L3 = make_switch(1, hop_latency=0, link_bandwidth=ib_bw*10,
                     switch_center_in_bw=ib_bw*10*8, switch_center_out_bw=ib_bw*10*8)
    topo = Hierarchy(layers=[L3, L2, L1], port_spread=PortSpread.EVEN,
                     node_mapper=None, name="h200x8_ic_no_nvswitch")
    return topo


def h200x4_ic_no_nvswitch_machine():
    """H200 multi-node, 2 nodes x 8 cards each = 16 cards.
    Intra-node NVLink (~370 GB/s avg per card); inter-node IB (~50 GB/s per card)."""
    nvlink_bw = 133e9
    ib_bw = 38*4e9
    L1 = make_switch(4, hop_latency=2.5/2/1e6, link_bandwidth=nvlink_bw,
                     switch_center_in_bw=nvlink_bw*4, switch_center_out_bw=nvlink_bw*4)
    L2 = make_switch(1, hop_latency=5/1e6, link_bandwidth=ib_bw,
                     switch_center_in_bw=ib_bw*10, switch_center_out_bw=ib_bw*10)
    L3 = make_switch(1, hop_latency=0, link_bandwidth=ib_bw*10,
                     switch_center_in_bw=ib_bw*10*8, switch_center_out_bw=ib_bw*10*8)
    topo = Hierarchy(layers=[L3, L2, L1], port_spread=PortSpread.EVEN,
                     node_mapper=None, name="h200x4_ic_no_nvswitch")
    return topo
