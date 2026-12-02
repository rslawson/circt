// RUN: split-file %s %t
// RUN: %host_cc %t/shared_lib.c --shared -fPIC -o %t/shared_lib.so
// RUN: circt-verilog %t/dpi.sv --timescale=1ns/1ns | arcilator --run --jit-entry=top_main --shared-libs=%t/shared_lib.so | FileCheck %s
// REQUIRES: arcilator-jit

// Packed arrays wider than 64 bits are passed to DPI functions through a
// pointer to their 32-bit words, least significant word first.

//--- shared_lib.c
#include <stdint.h>

void rotate_words(uint8_t tag, const uint32_t *in, uint32_t *out) {
  out[0] = in[1];
  out[1] = in[2];
  out[2] = in[0] + tag;
}

//--- dpi.sv
module top;
  import "DPI-C" function void rotate_words(input byte tag,
                                            input bit [95:0] in,
                                            output bit [95:0] out);
  bit [95:0] result;
  initial begin
    rotate_words(8'd5, 96'h33333333_22222222_11111111, result);
    // CHECK: result = 111111163333333322222222
    $display("result = %h", result);
  end
endmodule
