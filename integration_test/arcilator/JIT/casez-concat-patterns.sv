// RUN: circt-verilog %s --timescale=1ns/1ns | arcilator --run --jit-entry=top_main | FileCheck %s
// REQUIRES: arcilator-jit

// The `?` bits of `casez` items built from concatenations and replications are
// wildcards, as they are in literals.

module top;
  logic [31:0] op;
  logic [1:0] kind;
  always_comb begin
    kind = 0;
    casez (op)
      {{25{1'b?}}, 7'b0110111}: kind = 1;
      {{17{1'b?}}, 3'b000, {5{1'b?}}, 7'b0010011}: kind = 2;
      default: begin end
    endcase
  end
  initial begin
    // CHECK: 00a00293: 2
    op = 32'h00a00293;
    #1 $display("%h: %0d", op, kind);
    // CHECK: 000032b7: 1
    op = 32'h000032b7;
    #1 $display("%h: %0d", op, kind);
    // CHECK: 00a01293: 0
    op = 32'h00a01293;
    #1 $display("%h: %0d", op, kind);
  end
endmodule
