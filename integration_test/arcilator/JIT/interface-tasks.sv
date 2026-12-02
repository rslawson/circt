// RUN: circt-verilog %s --timescale=1ns/1ns | arcilator --run --jit-entry=top_main | FileCheck %s
// REQUIRES: arcilator-jit

// Tasks that wait for clock edges, including tasks declared in an interface
// and called through an interface port, as done by Caliptra's AXI BFM.
interface bus_if(input logic clk);
  logic [7:0] data;
  logic valid;
  task reset();
    data = 0;
    valid = 0;
  endtask
  task send(input logic [7:0] value);
    @(posedge clk);
    data <= value;
    valid <= 1;
    @(posedge clk);
    valid <= 0;
  endtask
endinterface

module driver(bus_if bus);
  initial begin
    bus.reset();
    bus.send(8'h5a);
    bus.send(8'h33);
  end
endmodule

module top;
  logic clk = 0;
  always #5 clk = ~clk;

  task wait_clock();
    @(posedge clk);
    $display("edge at %0t", $time);
  endtask

  bus_if bus(clk);
  driver drv(bus);

  // CHECK: edge at 5
  // CHECK-NEXT: edge at 15
  // CHECK-NEXT: t=15 data=5a
  // CHECK-NEXT: t=35 data=33
  // CHECK-NOT: t=
  initial begin
    wait_clock();
    wait_clock();
  end
  always @(posedge clk)
    if (bus.valid)
      $display("t=%0t data=%h", $time, bus.data);
  initial #60 $finish;
endmodule
