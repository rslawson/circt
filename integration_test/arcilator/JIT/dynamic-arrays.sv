// RUN: circt-verilog %s --timescale=1ns/1ns | arcilator --run --jit-entry=top_main | FileCheck %s
// REQUIRES: arcilator-jit

// Dynamic arrays, as used by Caliptra's AXI testbench, which are represented
// as queues.
module top;
  logic [7:0] strb[];
  logic [31:0] data[];
  logic [31:0] fixed[3] = '{10, 20, 30};
  logic [31:0] q[$:1];

  function automatic int sum(input logic [31:0] values[]);
    int result = 0;
    foreach (values[i])
      result += values[i];
    return result;
  endfunction

  initial begin
    // CHECK: empty size=0
    $display("empty size=%0d", data.size());

    data = new[4];
    // CHECK: new size=4 d0=0 d3=0
    $display("new size=%0d d0=%0d d3=%0d", data.size(), data[0], data[3]);

    foreach (data[i])
      data[i] = i + 1;
    // CHECK: sum=10
    $display("sum=%0d", sum(data));

    // Resizing keeps the existing elements and pads with zeros.
    data = new[6](data);
    // CHECK: grow size=6 d3=4 d4=0 sum=10
    $display("grow size=%0d d3=%0d d4=%0d sum=%0d", data.size(), data[3],
             data[4], sum(data));
    data = new[2](data);
    // CHECK: shrink size=2 sum=3
    $display("shrink size=%0d sum=%0d", data.size(), sum(data));

    strb = new[3]('{default: 8'hff});
    // CHECK: default size=3 s0=ff s2=ff
    $display("default size=%0d s0=%h s2=%h", strb.size(), strb[0], strb[2]);

    strb = new[1]('{8'h5a});
    // CHECK: single size=1 s0=5a
    $display("single size=%0d s0=%h", strb.size(), strb[0]);

    data = '{7, 8, 9};
    // CHECK: pattern size=3 d0=7 d2=9
    $display("pattern size=%0d d0=%0d d2=%0d", data.size(), data[0], data[2]);

    data = fixed;
    // CHECK: from-array size=3 d0=10 d2=30
    $display("from-array size=%0d d0=%0d d2=%0d", data.size(), data[0],
             data[2]);

    // A queue bounded to 2 elements keeps the first two.
    q = fixed;
    // CHECK: bounded size=2 q0=10 q1=20
    $display("bounded size=%0d q0=%0d q1=%0d", q.size(), q[0], q[1]);

    data.delete();
    // CHECK: deleted size=0
    $display("deleted size=%0d", data.size());
  end
endmodule
