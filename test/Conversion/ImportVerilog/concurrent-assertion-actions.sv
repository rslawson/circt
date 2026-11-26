// RUN: circt-translate --import-verilog %s | FileCheck %s
// REQUIRES: slang

// Internal issue in Slang v3 about jump depending on uninitialised value.
// UNSUPPORTED: valgrind

// Concurrent assertions with action blocks become procedures that check the
// property on every clock edge and execute the actions.

// CHECK-LABEL: moore.module @Actions
module Actions(input logic clk, input logic rst, input logic a, input logic b);
  // CHECK: moore.procedure always {
  // CHECK:   moore.wait_event {
  // CHECK:     moore.detect_event posedge
  // CHECK:   }
  // CHECK:   [[RST:%.+]] = moore.read %rst
  // CHECK:   [[RSTI:%.+]] = moore.logic_to_int [[RST]]
  // CHECK:   [[EN:%.+]] = moore.not [[RSTI]]
  // CHECK:   [[EN2:%.+]] = moore.to_builtin_int [[EN]]
  // CHECK:   cf.cond_br [[EN2]], ^[[CHECK:.+]], ^[[EXIT:[^ ]+]]
  // CHECK: ^[[CHECK]]:
  // CHECK:   [[B:%.+]] = moore.read %b
  // CHECK:   [[BI:%.+]] = moore.logic_to_int [[B]]
  // CHECK:   [[A:%.+]] = moore.read %a
  // CHECK:   [[AI:%.+]] = moore.logic_to_int [[A]]
  // CHECK:   [[NA:%.+]] = moore.not [[AI]]
  // CHECK:   [[HOLDS:%.+]] = moore.or [[NA]], [[BI]]
  // CHECK:   [[HOLDS2:%.+]] = moore.to_builtin_int [[HOLDS]]
  // CHECK:   cf.cond_br [[HOLDS2]], ^[[PASS:.+]], ^[[FAIL:[^ ]+]]
  // CHECK: ^[[PASS]]:
  // CHECK:   cf.br ^[[EXIT]]
  // CHECK: ^[[FAIL]]:
  // CHECK:   moore.builtin.display
  // CHECK:   cf.br ^[[EXIT]]
  // CHECK: ^[[EXIT]]:
  // CHECK:   moore.return
  property p;
    @(posedge clk) disable iff (rst) a |-> b;
  endproperty
  assert property (p) else $display("failed");

  // Without a fail action, failures are reported like immediate assertions.
  // CHECK: moore.procedure always {
  // CHECK:   moore.wait_event {
  // CHECK:     moore.detect_event negedge
  // CHECK:   cf.cond_br {{%.+}}, ^[[PASS:.+]], ^[[FAIL:[^ ]+]]
  // CHECK: ^[[PASS]]:
  // CHECK:   moore.builtin.display
  // CHECK: ^[[FAIL]]:
  // CHECK:   moore.assert immediate
  assert property (@(negedge clk) a) $display("passed");
endmodule
