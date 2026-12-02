// RUN: circt-verilog %s --timescale=1ns/1ns | arcilator --run --jit-entry=top_main | FileCheck %s
// REQUIRES: arcilator-jit

// A clock initialized to 1 by its declaration has no rising edge at time zero,
// since variable initializers run before any process starts. OpenPiton's
// testbench starts its clocks at 1.
module top;
  reg clk = 1;
  reg [7:0] count = 0;
  reg [7:0] sync0 = 0, sync1 = 0;
  wire in = 1;

  always #5 clk = ~clk;

  always @(posedge clk) begin
    count <= count + 1;
    sync0 <= in;
    sync1 <= sync0;
  end

  initial begin
    #1;
    // CHECK: t=1 count=0 sync1=0
    $display("t=%0t count=%0d sync1=%0d", $time, count, sync1);
    #10;
    // CHECK: t=11 count=1 sync1=0
    $display("t=%0t count=%0d sync1=%0d", $time, count, sync1);
    #10;
    // CHECK: t=21 count=2 sync1=1
    $display("t=%0t count=%0d sync1=%0d", $time, count, sync1);
    $finish;
  end
endmodule
