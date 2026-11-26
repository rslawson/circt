// REQUIRES: slang
// REQUIRES: arcilator-jit
// RUN: circt-verilog %s --timescale=1ns/1ns | arcilator --run --jit-entry=top_main 2>&1 | FileCheck %s

// Concurrent assertions execute their pass and fail actions on every clock
// edge, as the memory and DMA checks of VeeR's cores do. Verilator agrees,
// except that it stops at the first $error and applies `$assertoff` to all
// assertions regardless of its scope argument.

module top;
  logic clk = 0;
  logic rst_l = 0;
  logic valid = 0;
  logic [2:0] size = 0;
  int passes = 0;

  property size_check;
    @(posedge clk) disable iff (~rst_l) valid |-> (size[2] == 1'b0);
  endproperty
  assert_size_check: assert property (size_check) else
    $display("%0t: size %0d is illegal", $time, size);

  assert property (@(posedge clk) size != 3'd7) passes++;
  else $error("size is 7");

  initial begin
    valid = 1; size = 5;
    #1 clk = 1; #1 clk = 0;
    // CHECK: 2: in reset
    $display("%0t: in reset", $time);
    rst_l = 1;
    #1 clk = 1; #1 clk = 0;
    valid = 0;
    #1 clk = 1; #1 clk = 0;
    valid = 1; size = 7;
    #1 clk = 1; #1 clk = 0;
    $assertoff(0, top.assert_size_check);
    #1 clk = 1; #1 clk = 0;
    // CHECK-NEXT: 3: size 5 is illegal
    // CHECK-NEXT: 7: size 7 is illegal
    // CHECK-NEXT: Error: size is 7
    // CHECK-NEXT: Error: size is 7
    // CHECK-NEXT: 10: passes=3
    $display("%0t: passes=%0d", $time, passes);
    $finish;
  end
endmodule
