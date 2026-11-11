// REQUIRES: slang
// REQUIRES: arcilator-jit
// RUN: circt-verilog %s --timescale=1ns/1ns | arcilator --run --jit-entry=top_main | FileCheck %s

// Continuous assignments to slices of arrays update the selected elements, also
// if the slice does not start at the first element. Only parts of the arrays
// are assigned, such that the assignments remain drives of slices of the
// signals.

package dirs_pkg;
  typedef enum logic [2:0] {P = 3'd0, W, E, N, S} dirs_e;
endpackage

module top;
  import dirs_pkg::*;

  logic [0:0][0:0][S:N][7:0] lo;
  logic [0:0][0:0][S:W][7:0] mesh;
  for (genvar i = 0; i < 1; i++)
    for (genvar j = 0; j < 1; j++) begin : link
      assign mesh[i][j][S:N] = lo[i][j][S:N];
    end

  logic [7:0][3:0] wide;
  assign wide[7:6] = 8'hab;

  initial begin
    lo = {8'haa, 8'hbb};
    #1;
    // CHECK: S=aa N=bb
    $display("S=%h N=%h", mesh[0][0][S], mesh[0][0][N]);
    // CHECK: wide=ab
    $display("wide=%h", wide[7:6]);
    lo = {8'h12, 8'h34};
    #1;
    // CHECK: S=12 N=34
    $display("S=%h N=%h", mesh[0][0][S], mesh[0][0][N]);
  end
endmodule
