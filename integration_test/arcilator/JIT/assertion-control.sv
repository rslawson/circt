// REQUIRES: slang
// REQUIRES: arcilator-jit
// RUN: circt-verilog %s --timescale=1ns/1ns | arcilator --run --jit-entry=top_main 2>&1 | FileCheck %s

// Immediate assertions are only checked between `$asserton` and `$assertoff`.
// The process controlling the assertions waits between the two, as in
// HammerBlade's testbench.

module Sub(input logic clk, input logic ok);
  always @(posedge clk) assert (ok);
endmodule

module top;
  logic clk = 0;
  logic ok = 0;
  logic rst = 1;
  Sub sub(.clk(clk), .ok(ok));

  initial begin
    $assertoff;
    @(negedge rst);
    $asserton;
  end

  initial begin
    #1 clk = 1; #1 clk = 0;
    // CHECK-NOT: Assertion failed
    // CHECK: off
    $display("off");
    rst = 0;
    ok = 1;
    #1 clk = 1; #1 clk = 0;
    // CHECK-NOT: Assertion failed
    // CHECK: on
    $display("on");
    ok = 0;
    #1 clk = 1; #1 clk = 0;
    // CHECK: Assertion failed
    $finish;
  end
endmodule
