// RUN: rm -rf %t && mkdir %t && cd %t
// RUN: printf 'deadbeef0123456789abcdef\n42 word\n' > vectors.txt
// RUN: circt-verilog %s --timescale=1ns/1ns | arcilator --run --jit-entry=top_main | FileCheck %s
// REQUIRES: arcilator-jit

// `$fgets`, `$feof`, `$sscanf`, and `$fscanf`, as used by Caliptra's testbench
// to read test vectors.
module top;
  initial begin
    int fd, code, d;
    string line, word;
    logic [95:0] wide;
    byte c;
    struct packed { logic [1:0][7:0] blk; logic [3:0] n; } vec;

    fd = $fopen("vectors.txt", "r");
    code = $fgets(line, fd);
    // CHECK: fgets code=25 eof=0
    $display("fgets code=%0d eof=%0d", code, $feof(fd));
    code = $sscanf(line, "%h", wide);
    // CHECK: sscanf code=1 wide=deadbeef0123456789abcdef
    $display("sscanf code=%0d wide=%h", code, wide);

    code = $fscanf(fd, "%d %s", d, word);
    // CHECK: fscanf code=2 d=42 word=word
    $display("fscanf code=%0d d=%0d word=%s", code, d, word);

    // Reading past the end of the file leaves the string unchanged.
    code = $fgets(line, fd);
    code = $fgets(line, fd);
    // CHECK: end code=0 eof=1
    $display("end code=%0d eof=%0d", code, $feof(fd));
    $fclose(fd);

    code = $sscanf("12, -3 x", "%d,%d %c", d, wide, c);
    // CHECK: commas code=3 d=12 wide=-3 c=x
    $display("commas code=%0d d=%0d wide=%0d c=%c", code, d, $signed(wide[31:0]), c);
    code = $sscanf("7 abc", "%d %d", d, wide);
    // CHECK: mismatch code=1 d=7
    $display("mismatch code=%0d d=%0d", code, d);
    code = $sscanf("", "%d", d);
    // CHECK: empty code=-1
    $display("empty code=%0d", code);
    code = $sscanf("1010 777 ff", "%b %o %x", d, wide, c);
    // CHECK: bases code=3 d=10 wide=511 c=255
    $display("bases code=%0d d=%0d wide=%0d c=%0d", code, d, wide, $unsigned(c));

    // Integers can be scanned into packed arrays and structs.
    code = $sscanf("abcd5", "%h", vec);
    // CHECK: packed code=1 blk=abcd n=5
    $display("packed code=%0d blk=%h n=%h", code, vec.blk, vec.n);
  end
endmodule
