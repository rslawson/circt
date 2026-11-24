// REQUIRES: slang
// REQUIRES: arcilator-jit
// RUN: circt-verilog %s --timescale=1ns/1ns | arcilator --run --jit-entry=top_main | FileCheck %s

// Different bits of a variable are registers in separate processes. Each
// process only updates its own bits, and the updates of both processes on the
// same clock edge are kept (XuanTie-E902's `pcgen_cur_pc`).
module top;
  logic clk = 0;
  logic rst_b = 1;
  logic [7:0] pc;
  wire [7:0] next = pc + 8'd17;

  always @(posedge clk or negedge rst_b)
    if (!rst_b) pc[3:0] <= 4'b0;
    else pc[3:0] <= next[3:0];

  always @(posedge clk or negedge rst_b)
    if (!rst_b) pc[7:4] <= 4'b0;
    else pc[7:4] <= next[7:4];

  // A process that reads all of `x` but drives only some of its bits.
  logic [7:0] x = 0;
  always @(posedge clk) begin
    x[3:0] <= x[3:0] + 4'd1;
    if (x[7:4] == 4'd2) x[3:0] <= 4'd9;
  end
  always @(posedge clk) x[7:4] <= x[7:4] + 4'd1;

  initial begin
    #1 rst_b = 0;
    #1 rst_b = 1;
    repeat (4) begin
      #1 clk = 1;
      #1 clk = 0;
      $display("pc=%h x=%h", pc, x);
    end
    $finish;
  end
endmodule

// CHECK: pc=11 x=11
// CHECK: pc=22 x=22
// CHECK: pc=33 x=39
// CHECK: pc=44 x=4a
