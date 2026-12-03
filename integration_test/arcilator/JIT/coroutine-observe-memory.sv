// REQUIRES: slang
// REQUIRES: arcilator-jit
// RUN: circt-verilog %s --timescale=1ns/1ns | arcilator --run --jit-entry=top_main | FileCheck %s

// A process waiting on an element of a large memory, which is also written by
// a task, wakes up when the element changes, and not before.

// CHECK: cycle=7 t=65 woke mem[5]=42 mem[700]=11
// CHECK-NOT: unexpected wakeup
module top;
  logic clk = 0;
  logic [7:0] mem [0:1023];
  int cycle = 0;
  task automatic poke(input int idx, input logic [7:0] value);
    mem[idx] = value;
  endtask
  always #5 clk = ~clk;
  always @(posedge clk) begin
    cycle <= cycle + 1;
    if (cycle == 3) mem[700] <= 8'h0e + 8'(cycle);
    if (cycle == 6) mem[5] <= 8'h3c + 8'(cycle);
  end
  initial begin
    for (int i = 0; i < 1024; i++) poke(i, 0);
    wait (mem[5] == 8'h42);
    $display("cycle=%0d t=%0t woke mem[5]=%h mem[700]=%h", cycle, $time,
             mem[5], mem[700]);
    @(mem[700] or mem[5]);
    $display("t=%0t unexpected wakeup", $time);
  end
  initial #200 $finish;
endmodule
