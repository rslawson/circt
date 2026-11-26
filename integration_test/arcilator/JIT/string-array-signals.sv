// RUN: circt-verilog %s --timescale=1ns/1ns | arcilator --run --jit-entry=top_main | FileCheck %s
// REQUIRES: arcilator-jit

// Arrays of strings, such as the register names of VeeR's testbench, can be
// held in signals. Elements are written across suspension points of the
// initial process and read by a clocked process.
module top;
  logic clk = 0;
  string names[4];
  logic [1:0] idx = 0;
  always @(posedge clk) begin
    $display("names[%0d]=%s", idx, names[idx]);
    idx <= idx + 1;
  end
  initial begin
    names[0] = "zero";
    names[1] = "ra";
    #1 names[2] = "sp";
    #1 names[3] = "gp";
    // CHECK: names[0]=zero
    // CHECK: names[1]=ra
    // CHECK: names[2]=sp
    repeat (3) begin #1 clk = 1; #1 clk = 0; end
    names[2] = "stack";
    // CHECK: names[3]=gp
    #1 clk = 1; #1 clk = 0;
    // CHECK: stack gp
    $display("%s %s", names[2], names[3]);
    $finish;
  end
endmodule
