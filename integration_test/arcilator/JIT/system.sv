// RUN: rm -rf %t && mkdir %t && cd %t
// RUN: printf 'x' > nonempty.txt && touch empty.txt
// RUN: circt-verilog %s --timescale=1ns/1ns | arcilator --run --jit-entry=top_main | FileCheck %s
// REQUIRES: arcilator-jit

// `$system` runs a shell command and returns its exit status, as used by
// Caliptra's testbench to check whether files are empty.
module top;
  initial begin
    // CHECK: nonempty=0
    $display("nonempty=%0d", $system("test -s nonempty.txt"));
    // CHECK: empty=1
    $display("empty=%0d", $system("test -s empty.txt"));
    // CHECK: from-shell
    void'($system("echo from-shell"));
  end
endmodule
