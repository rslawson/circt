// RUN: circt-verilog %s --timescale=1ns/1ns | arcilator --run --jit-entry=top_main | FileCheck %s --implicit-check-not=limit
// REQUIRES: arcilator-jit

// A clock initialized to 1 by its declaration has no rising edge at time zero,
// since variable initializers run before any process starts. OpenPiton's
// testbench starts its clocks at 1, and passes them through modules that
// continuously assign them to other wires, which start out with the assigned
// value.
module ClockBuffer(input clk_in, output clk_out);
  wire buffered;
  assign buffered = clk_in;
  assign clk_out = buffered;
endmodule

module Sync(input clk, input d, output reg q);
  reg tmp = 0;
  initial q = 0;
  always @(posedge clk) begin
    tmp <= d;
    q <= tmp;
  end
endmodule

module top;
  reg clk = 1;
  reg [7:0] count = 0;
  reg [7:0] sync0 = 0, sync1 = 0;
  wire in = 1;

  always #5 clk = ~clk;

  // A variable that is only conditionally assigned by a procedure keeps its
  // initial value, rather than the procedure's result before it ran, as in
  // RTLMeter's `+max_cycles` handling.
  longint unsigned limit = '1;
  initial if ($value$plusargs("limit=%d", limit)) $display("limit set");
  always @(negedge clk) if (count >= limit) $display("limit reached");

  wire buffered_clk, sync2;
  ClockBuffer buffer(clk, buffered_clk);
  Sync sync(buffered_clk, in, sync2);

  always @(posedge clk) begin
    count <= count + 1;
    sync0 <= in;
    sync1 <= sync0;
  end

  initial begin
    #1;
    // CHECK: t=1 count=0 sync1=0 sync2=0
    $display("t=%0t count=%0d sync1=%0d sync2=%0d", $time, count, sync1, sync2);
    #10;
    // CHECK: t=11 count=1 sync1=0 sync2=0
    $display("t=%0t count=%0d sync1=%0d sync2=%0d", $time, count, sync1, sync2);
    #10;
    // CHECK: t=21 count=2 sync1=1 sync2=1
    $display("t=%0t count=%0d sync1=%0d sync2=%0d", $time, count, sync1, sync2);
    // Keep the buffered clock a signal through a hierarchical reference.
    // CHECK: buffered=1
    $display("buffered=%0d", buffer.buffered);
    $finish;
  end
endmodule
