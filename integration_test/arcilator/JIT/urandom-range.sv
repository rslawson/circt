// RUN: circt-verilog %s --timescale=1ns/1ns | arcilator --run --jit-entry=top_main | FileCheck %s
// REQUIRES: arcilator-jit

// `$urandom_range` returns numbers within its bounds, which may be given in
// any order, as used by VeeR's testbenches.
module top;
  initial begin
    int unsigned v;
    bit ok = 1;
    for (int i = 0; i < 100; i++) begin
      v = $urandom_range(10, 3);
      if (v < 3 || v > 10) ok = 0;
      v = $urandom_range(3, 10);
      if (v < 3 || v > 10) ok = 0;
    end
    // CHECK: ok=1
    $display("ok=%0d", ok);
  end
endmodule
