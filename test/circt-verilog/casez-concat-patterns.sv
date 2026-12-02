// RUN: circt-verilog %s | FileCheck %s
// REQUIRES: slang

// The `?` bits of `casez` items built from concatenations and replications are
// wildcards, as they are in literals.

// CHECK-LABEL: hw.module @CasezConcat(
module CasezConcat(input logic [7:0] a, output logic z);
  // CHECK-DAG: [[C0:%.+]] = hw.constant 0 : i4
  // CHECK-DAG: [[C5:%.+]] = hw.constant 5 : i8
  // CHECK-DAG: [[LO:%.+]] = comb.extract %a from 0 : (i8) -> i4
  // CHECK-DAG: [[MASKED:%.+]] = comb.concat [[C0]], [[LO]] : i4, i4
  // CHECK:     [[EQ:%.+]] = comb.icmp ceq [[MASKED]], [[C5]] : i8
  // CHECK:     hw.output [[EQ]] : i1
  always_comb begin
    casez (a)
      {{4{1'b?}}, 4'b0101}: z = 1;
      default: z = 0;
    endcase
  end
endmodule
