// REQUIRES: slang
// REQUIRES: arcilator-jit
// RUN: circt-verilog %s --timescale=1ns/1ns | arcilator --run --jit-entry=top_main 2>&1 | FileCheck %s

// `$assertoff`, `$asserton`, and `$assertkill` control the assertions in the
// given scopes, down to the given number of levels of instances, including
// concurrent assertions. See IEEE 1800-2017 § 20.12.

module Leaf(input logic clk, input logic ok);
  always @(posedge clk) assert (ok) else $error("leaf failed");
endmodule

module SubA(input logic clk, input logic ok);
  always @(posedge clk) assert (ok) else $error("a failed");
  Leaf leaf(.clk(clk), .ok(ok));
endmodule

module SubB(input logic clk, input logic ok);
  always @(posedge clk) assert (ok) else $error("b failed");
  assert property (@(posedge clk) ok);
endmodule

module top;
  logic clk = 0;
  logic ok = 0;
  SubA a(.clk(clk), .ok(ok));
  SubB b(.clk(clk), .ok(ok));
  always @(posedge clk) assert (ok) else $error("top failed");

  initial begin
    $assertoff(0, a);
    #1 clk = 1; #1 clk = 0;
    // CHECK-DAG: Error: b failed
    // CHECK-DAG: Error: top failed
    // CHECK-DAG: Error: Assertion failed
    // CHECK-NOT: Error
    // CHECK: -- a off
    $display("-- a off");
    $asserton;
    $assertoff(1, top, a);
    #1 clk = 1; #1 clk = 0;
    // CHECK-DAG: Error: leaf failed
    // CHECK-DAG: Error: b failed
    // CHECK-DAG: Error: Assertion failed
    // CHECK-NOT: Error
    // CHECK: -- top and a off, leaf and b on
    $display("-- top and a off, leaf and b on");
    $assertkill;
    $asserton(2, a);
    #1 clk = 1; #1 clk = 0;
    // CHECK-DAG: Error: leaf failed
    // CHECK-DAG: Error: a failed
    // CHECK-NOT: Error
    // CHECK: -- a and leaf on
    $display("-- a and leaf on");
    $asserton;
    #1 clk = 1; #1 clk = 0;
    // CHECK-DAG: Error: leaf failed
    // CHECK-DAG: Error: a failed
    // CHECK-DAG: Error: b failed
    // CHECK-DAG: Error: Assertion failed
    // CHECK-DAG: Error: top failed
    // CHECK-NOT: Error
    // CHECK: -- all on
    $display("-- all on");
    $finish;
  end
endmodule
