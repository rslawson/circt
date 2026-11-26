// RUN: rm -rf %t && mkdir %t && cd %t
// RUN: printf '// A program image with gaps\n@00000010\n11 22 33\n@00001000\naa bb\n' > readmem-assoc.hex
// RUN: printf '11 22 33\n' > readmem-assoc-words.hex
// RUN: circt-verilog %s --timescale=1ns/1ns | arcilator --run --jit-entry=top_main | FileCheck %s
// REQUIRES: arcilator-jit

// `$readmemh` into an associative array stores each word under its address,
// as used by VeeR's testbench to load programs. Entries not present in the file
// keep their values. Loading stops at the finish address, which Verilator
// ignores.
module top;
  bit [7:0] mem [bit [31:0]];
  bit [7:0] mem2 [bit [31:0]];
  initial begin
    mem[32'h11] = 8'h99;
    mem[32'h20] = 8'h5a;
    $readmemh("readmem-assoc.hex", mem);
    // CHECK: size=6
    $display("size=%0d", mem.size());
    // CHECK: mem[10]=11 mem[11]=22 mem[12]=33 mem[20]=5a mem[1001]=bb
    $display("mem[10]=%h mem[11]=%h mem[12]=%h mem[20]=%h mem[1001]=%h",
             mem[32'h10], mem[32'h11], mem[32'h12], mem[32'h20], mem[32'h1001]);
    // CHECK: exists 13=0 1000=1
    $display("exists 13=%0d 1000=%0d", mem.exists(32'h13), mem.exists(32'h1000));
    // Files without addresses are loaded from the start address on, up to the
    // finish address.
    $readmemh("readmem-assoc-words.hex", mem2, 32'h40);
    $readmemh("readmem-assoc-words.hex", mem2, 32'h80, 32'h81);
    // CHECK: size2=5 mem2[42]=33 mem2[81]=22 exists 82=0
    $display("size2=%0d mem2[42]=%h mem2[81]=%h exists 82=%0d", mem2.size(),
             mem2[32'h42], mem2[32'h81], mem2.exists(32'h82));
  end
endmodule
