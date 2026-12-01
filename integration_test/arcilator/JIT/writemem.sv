// RUN: rm -rf %t && mkdir %t && cd %t
// RUN: circt-verilog %s --timescale=1ns/1ns | arcilator --run --jit-entry=top_main
// RUN: FileCheck %s --check-prefix=HEX --input-file=out.hex
// RUN: FileCheck %s --check-prefix=RANGE --input-file=range.hex
// RUN: FileCheck %s --check-prefix=BIN --input-file=out.bin
// REQUIRES: arcilator-jit

// `$writememh` and `$writememb` write one word per line, as used by NVDLA's
// testbench to dump memories.
module top;
  logic [11:0] mem [2:5];
  logic [3:0] bmem [0:2];
  initial begin
    mem[2] = 12'habc; mem[3] = 12'h001; mem[4] = 12'h7f0; mem[5] = 12'hfff;
    bmem[0] = 4'b1010; bmem[1] = 4'b0001; bmem[2] = 4'b1111;
    // HEX: abc
    // HEX-NEXT: 001
    // HEX-NEXT: 7f0
    // HEX-NEXT: fff
    $writememh("out.hex", mem);
    // RANGE: 001
    // RANGE-NEXT: 7f0
    // RANGE-NOT: {{.}}
    $writememh("range.hex", mem, 3, 4);
    // BIN: 1010
    // BIN-NEXT: 0001
    // BIN-NEXT: 1111
    $writememb("out.bin", bmem);
  end
endmodule
