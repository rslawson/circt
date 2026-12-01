// RUN: circt-verilog --ir-moore -Wno-error=range-width-oob -Wno-error=bad-procedural-force %s | FileCheck %s
// REQUIRES: slang

// Constructs that slang reports as errors by default, but that Verilator only
// warns about, are converted if the errors are downgraded to warnings.

// Selections wider than the selected value only occur in code that is never
// executed. Writes to them are discarded, and reads yield zero.
// CHECK-LABEL: moore.module @OutOfBoundsSelect(
// CHECK-NOT: moore.extract
// CHECK-NOT: moore.dyn_extract
// CHECK: moore.output
module OutOfBoundsSelect(input logic [7:0] d, input int k,
                         output logic [0:0] u, output logic [7:0] r);
  localparam bit En = 0;
  always_comb begin
    u = '0;
    r = '0;
    if (En) begin
      u[k*8 +: 8] = d;
      r = u[k*8 +: 8];
    end
  end
endmodule

// Forcing a select of a variable is converted, although slang marks the
// statement as invalid.
typedef struct packed { logic we; logic [3:0] next; } ForceCtrl;
// CHECK-LABEL: moore.module @ForceVariableSelect(
// CHECK: %ctrl = moore.variable
// CHECK: moore.procedure always {
// CHECK:   [[WE:%.+]] = moore.struct_extract_ref %ctrl, "we"
// CHECK:   moore.blocking_assign [[WE]]
module ForceVariableSelect(input logic clk);
  ForceCtrl ctrl;
  always @(negedge clk) force ctrl.we = 1'b1;
endmodule

// Hierarchical references in such statements are resolved like any other.
typedef struct packed { logic en; logic [3:0] next; } ForceHierCtrl;
// CHECK-LABEL: moore.module @ForceHierTop(
// CHECK: %child.ctrl = moore.instance "child" @ForceHierChild
// CHECK: [[EN:%.+]] = moore.struct_extract_ref %child.ctrl, "en"
// CHECK: moore.blocking_assign [[EN]]
module ForceHierTop(input logic clk);
  ForceHierChild child();
  always @(negedge clk) force child.ctrl.en = 1'b1;
endmodule
module ForceHierChild;
  ForceHierCtrl ctrl;
endmodule
