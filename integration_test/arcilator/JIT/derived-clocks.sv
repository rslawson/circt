// REQUIRES: slang
// REQUIRES: arcilator-jit
// RUN: circt-verilog %s --timescale=1ns/1ns | arcilator --run --jit-entry=top_main | FileCheck %s

// Clocks derived from registers observe the register's new value one delta
// cycle after the register is updated, such that registers clocked by them
// sample the values of other registers after the update.

// The rising edge of `i` propagates through `r1` and `r2`, and `o` samples the
// updated `r1` (llvm/circt#10797).
module Gadget(input logic i, output logic o);
  logic r1 = 0, r2 = 0;
  always @(posedge i) r1 <= 1;
  always @(posedge r1) r2 <= 1;
  always @(posedge r2) o <= r1;
endmodule

// A register clocked by a divided clock samples a counter clocked by the
// original clock. It observes the counter's value after the update of the
// clock edge that also produces the divided clock's edge.
module Divider(input logic clk, output logic [3:0] sampled);
  logic div = 0;
  logic [3:0] count = 0;
  always_ff @(posedge clk) div <= ~div;
  always_ff @(posedge clk) count <= count + 1;
  always_ff @(posedge div) sampled <= count;
endmodule

module top;
  logic i = 0, o;
  logic clk = 0;
  logic [3:0] sampled;
  Gadget gadget(.i, .o);
  Divider divider(.clk, .sampled);

  always #5 clk = ~clk;
  always @(sampled) $display("sampled=%0d %0t", sampled, $time);

  // CHECK:      sampled=1 5
  // CHECK-NEXT: o=1
  // CHECK-NEXT: sampled=3 25
  // CHECK-NEXT: sampled=5 45
  initial begin
    #12 i = 1;
    #1 $display("o=%0d", o);
    #40 $finish;
  end
endmodule
