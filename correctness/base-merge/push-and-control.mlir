// A cross-column multicast base (group 23, sent from column 0 to tiles (0,2) and (1,3)) that resets S2MM channel 0
// on each member tile (tile offset 0x1DE00 <- 2), and one residual packet, sent from column 1 to tile (1,3), that
// pushes the same channel's start queue (0x1DE04 <- 0). Lowered by
//   aie-opt -aie-ctrl-packet-to-dma="parallel-shims=true"
// The push is followed by the channel's control write (0x1DE00 <- 1).
// Expected: a drain-merge remark; the base's chain started and awaited, then the residual's.

aie.device(npu2) {
  %tile_0_0 = aie.tile(0, 0)
  %tile_1_0 = aie.tile(1, 0)
  %tile_0_2 = aie.tile(0, 2) {ctrl_pkt_mcast_group = 23 : i32, ctrl_pkt_mcast_src_col = 0 : i32, ctrl_pkt_shim_chan = 0 : i32}
  %tile_1_3 = aie.tile(1, 3) {ctrl_pkt_mcast_group = 23 : i32, ctrl_pkt_mcast_src_col = 0 : i32, ctrl_pkt_shim_chan = 0 : i32}
  aie.packet_flow(23) {
    aie.packet_source<%tile_0_0, DMA : 0>
    aie.packet_dest<%tile_0_2, TileControl : 0>
  } {ctrl_pkt_pinned_route = [array<i32: 0, 0, 1, 0, 9, 0, 0, 3, 1, 0, 5, 3, 1, 0, 6, 1, 1, 0, 10, 0, 0, 1, 2, 3, 3, 5, 3, 3, 3, 10, 0, 0, 2, 2, 3, 3, 5, 3, 3, 3, 10, 0, 0, 3, 2, 3, 3, 5, 2, 3, 3, 10, 0, 0, 4, 2, 3, 2, 5, 4, 3, 2, 10, 0, 0, 5, 1, 3, 4, 10, 0, 1, 0, 1, 4, 1, 5, 0, 1, 1, 1, 3, 0, 5, 0, 1, 2, 1, 3, 0, 10, 0>], keep_pkt_header = true, priority_route = true}
  aie.runtime_sequence @m() {
    aiex.control_packet {address = 2219520 : ui32, ctrl_pkt_xcol_prefix, data = array<i32: 2>, mcast_pkt_id = 23 : ui32, opcode = 0 : i32, stream_id = 0 : i32}
    aiex.control_packet {address = 36822532 : ui32, data = array<i32: 0>, opcode = 0 : i32, stream_id = 0 : i32}
    aiex.control_packet {address = 36822528 : ui32, data = array<i32: 1>, opcode = 0 : i32, stream_id = 0 : i32}
  }
  aie.shim_dma_allocation @ctrlpkt_col0_mm2s_chan0 (%tile_0_0, MM2S, 0)
  aie.shim_dma_allocation @ctrlpkt_col1_mm2s_chan0 (%tile_1_0, MM2S, 0)
} {has_ctrl_pkt_overlay = true}
