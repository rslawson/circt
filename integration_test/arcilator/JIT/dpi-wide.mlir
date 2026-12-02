// RUN: split-file %s %t
// RUN: %host_cc %t/shared_lib.c --shared -o %t/shared_lib.so
// RUN: arcilator %t/dpi.mlir --run --jit-entry=main --shared-libs=%t/shared_lib.so | FileCheck --match-full-lines %s
// REQUIRES: arcilator-jit

// Packed arrays wider than 64 bits are passed to DPI functions through a
// pointer to their 32-bit words, least significant word first.

//--- shared_lib.c
#include <stdint.h>

void rotate_words(uint8_t tag, const uint32_t *in, uint32_t *out) {
  out[0] = in[1];
  out[1] = in[2];
  out[2] = in[0] + tag;
}

//--- dpi.mlir
// CHECK: c = 111111163333333322222222
sim.func.dpi @rotate_words(in %tag : i8, in %in : i96, out out : i96)

hw.module @Top(in %clock : i1, in %tag : i8, in %in : i96, out c : i96) {
  %seq_clk = seq.to_clock %clock
  %0 = sim.func.dpi.call @rotate_words(%tag, %in) clock %seq_clk : (i8, i96) -> i96
  hw.output %0 : i96
}

func.func @main() {
  %tag = arith.constant 5 : i8
  %in = arith.constant 0x333333332222222211111111 : i96
  %one = arith.constant 1 : i1
  %zero = arith.constant 0 : i1
  arc.sim.instantiate @Top as %arg0 {
    arc.sim.set_input %arg0, "tag" = %tag : i8, !arc.sim.instance<@Top>
    arc.sim.set_input %arg0, "in" = %in : i96, !arc.sim.instance<@Top>
    arc.sim.set_input %arg0, "clock" = %zero : i1, !arc.sim.instance<@Top>
    arc.sim.step %arg0 : !arc.sim.instance<@Top>
    arc.sim.set_input %arg0, "clock" = %one : i1, !arc.sim.instance<@Top>
    arc.sim.step %arg0 : !arc.sim.instance<@Top>
    %0 = arc.sim.get_port %arg0, "c" : i96, !arc.sim.instance<@Top>
    arc.sim.emit "c", %0 : i96
  }
  return
}
