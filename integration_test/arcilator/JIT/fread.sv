// RUN: rm -rf %t && mkdir %t && cd %t
// RUN: printf '\x12\x34\x56\x78\xde\xad\xbe\xef\x01' > fread.bin
// RUN: circt-verilog %s --timescale=1ns/1ns | arcilator --run --jit-entry=top_main | FileCheck %s
// REQUIRES: arcilator-jit

// `$fread` reads binary data from a file into integral variables, most
// significant byte first, as used by Vortex's testbench. Bytes beyond the end
// of the file read as zero, and the variable is left unchanged if no byte
// could be read.
module top;
  initial begin
    int fd, code;
    int unsigned a;
    logic [11:0] b;
    fd = $fopen("fread.bin", "rb");
    // CHECK: code=4 a=12345678
    code = $fread(a, fd);
    $display("code=%0d a=%08x", code, a);
    // CHECK: code=4 a=deadbeef
    code = $fread(a, fd);
    $display("code=%0d a=%08x", code, a);
    // CHECK: code=1 b=100
    b = 12'hfff;
    code = $fread(b, fd);
    $display("code=%0d b=%03x", code, b);
    // CHECK: code=0 a=deadbeef
    code = $fread(a, fd);
    $display("code=%0d a=%08x", code, a);
    $fclose(fd);
    // CHECK: missing=0
    fd = $fopen("missing.bin", "r");
    $display("missing=%0d", fd);
  end
endmodule
