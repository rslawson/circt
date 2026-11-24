// REQUIRES: slang
// REQUIRES: arcilator-jit
// RUN: circt-verilog %s --timescale=1ns/1ns | arcilator --run --jit-entry=top_main 2>&1 | FileCheck %s

// Immediate assertions are only checked between `$asserton` and `$assertoff`.

module top;
  logic clk = 0;
  logic ok = 0;
  always @(posedge clk) assert (ok);
  initial begin
    $assertoff;
    #1 clk = 1; #1 clk = 0;
    // CHECK-NOT: Assertion failed
    // CHECK: off
    $display("off");
    $asserton;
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
