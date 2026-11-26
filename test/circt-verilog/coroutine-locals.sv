// RUN: circt-verilog %s | FileCheck %s
// REQUIRES: slang

// Local variables of tasks that may suspend, which are not inlined into their
// callers, are promoted to values.

// CHECK-LABEL: llhd.coroutine private @Preload
// CHECK-NOT: llhd.sig
// CHECK: llhd.call_coroutine @Store
// CHECK: llhd.return
module Foo(input logic [31:0] mem [0:15]);
  logic [31:0] ram [0:15];
  task automatic Store(input logic [3:0] addr, input logic [31:0] data);
    #1 ram[addr] = data;
  endtask
  task automatic Preload;
    logic [31:0] data;
    for (int i = 0; i < 16; i++) begin
      data = mem[i];
      Store(i, data == 0 ? 0 : ~data);
    end
  endtask
  initial Preload;
endmodule
