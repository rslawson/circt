// REQUIRES: slang
// REQUIRES: arcilator-jit
// RUN: circt-verilog %s --timescale=1ns/1ns | arcilator --run --jit-entry=top_main | FileCheck %s

// An asynchronous reset that only assigns some bits of a register keeps the
// other bits, as in HummingbirdV2-E203's `apb_uart`.

// CHECK:      12 q=0101
// CHECK-NEXT: 22 q=0202
// CHECK-NEXT: 24 q=ff02
// CHECK-NEXT: 32 q=ff02
// CHECK-NEXT: 42 q=0003

module Dut(input logic clk, input logic rst_n, output logic [15:0] o);
  logic [15:0] q;
  always @(posedge clk or negedge rst_n)
    if (!rst_n) q[15:8] <= 8'hff;
    else q <= q + 16'h0101;
  assign o = q;
endmodule

module top;
  logic clk = 0, rst_n = 1;
  logic [15:0] q;
  Dut dut(.clk(clk), .rst_n(rst_n), .o(q));
  always #5 clk = ~clk;

  initial begin
    #12 $display("%0t q=%h", $time, q);
    #10 $display("%0t q=%h", $time, q);
    #1 rst_n = 0;
    #1 $display("%0t q=%h", $time, q);
    #8 $display("%0t q=%h", $time, q);
    rst_n = 1;
    #10 $display("%0t q=%h", $time, q);
    $finish;
  end
endmodule
