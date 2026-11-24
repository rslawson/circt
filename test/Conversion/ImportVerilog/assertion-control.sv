// RUN: circt-translate --import-verilog %s | FileCheck %s
// REQUIRES: slang

// Internal issue in Slang v3 about jump depending on uninitialised value.
// UNSUPPORTED: valgrind

// `$assertoff`, `$asserton`, and `$assertkill` control a global variable that
// enables immediate assertions.

// CHECK: moore.global_variable @__assertions_enabled : !moore.i1 init {
// CHECK-NEXT:   [[TRUE:%.+]] = moore.constant 1 : i1
// CHECK-NEXT:   moore.yield [[TRUE]]

// CHECK-LABEL: moore.module @Foo
module Foo(input logic clk, input logic a);
  // CHECK: moore.procedure always
  always @(posedge clk) begin
    // CHECK: [[REF:%.+]] = moore.get_global_variable @__assertions_enabled
    // CHECK: [[EN:%.+]] = moore.read [[REF]]
    // CHECK: [[EN2:%.+]] = moore.to_builtin_int [[EN]]
    // CHECK: cf.cond_br [[EN2]], ^[[CHECK:.+]], ^[[EXIT:[^ ]+]]
    // CHECK: ^[[CHECK]]:
    // CHECK: moore.assert immediate
    // CHECK: cf.br ^[[EXIT]]
    // CHECK: ^[[EXIT]]:
    assert (a);
  end

  // CHECK: moore.procedure initial
  initial begin
    // CHECK: [[REF:%.+]] = moore.get_global_variable @__assertions_enabled
    // CHECK: [[FALSE:%.+]] = moore.constant 0 : i1
    // CHECK: moore.blocking_assign [[REF]], [[FALSE]]
    $assertoff;
    // CHECK: [[REF:%.+]] = moore.get_global_variable @__assertions_enabled
    // CHECK: [[TRUE:%.+]] = moore.constant 1 : i1
    // CHECK: moore.blocking_assign [[REF]], [[TRUE]]
    $asserton;
    // CHECK: [[REF:%.+]] = moore.get_global_variable @__assertions_enabled
    // CHECK: [[FALSE:%.+]] = moore.constant 0 : i1
    // CHECK: moore.blocking_assign [[REF]], [[FALSE]]
    $assertkill;
  end
endmodule
