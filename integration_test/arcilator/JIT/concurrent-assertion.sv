// REQUIRES: slang
// REQUIRES: arcilator-jit
// RUN: circt-verilog %s --timescale=1ns/1ns | arcilator --run --jit-entry=top_main 2>&1 | FileCheck %s

// Concurrent assertions with a simple property are checked on every clock
// edge, with the values sampled before the edge.

module top;
  logic clk = 0, rst_n = 0;
  logic [3:0] count = 0;
  always @(posedge clk) count <= count + 1;
  assert property (@(posedge clk) disable iff (~rst_n) count < 5);
  initial begin
    repeat (7) begin
      #1 clk = 1;
      #1 clk = 0;
      $display("count=%0d", count);
      if (count == 2) rst_n = 1;
    end
    $finish;
  end
endmodule

// CHECK-NOT: Assertion failed
// CHECK: count=5
// CHECK-NEXT: Error: Assertion failed
// CHECK-NEXT: count=6
// CHECK-NEXT: Error: Assertion failed
// CHECK-NEXT: count=7
