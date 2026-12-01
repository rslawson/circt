// RUN: circt-verilog --ir-moore --ignore-assertions %s | FileCheck %s
// REQUIRES: slang

// Assertions, including their action blocks, are ignored.
// CHECK-LABEL: moore.module @IgnoreAssertions(
// CHECK-NOT: verif.
// CHECK-NOT: moore.builtin.display
// CHECK-NOT: moore.builtin.severity
// CHECK: moore.output
module IgnoreAssertions(input logic clk, input logic a, input logic b);
  always @(posedge clk) assert (a) else $error("immediate");
  assert property (@(posedge clk) a |=> b) else $display("concurrent");
  cover property (@(posedge clk) a ##1 b);
endmodule
