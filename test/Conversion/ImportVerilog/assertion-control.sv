// RUN: circt-translate --import-verilog %s | FileCheck %s
// REQUIRES: slang

// Internal issue in Slang v3 about jump depending on uninitialised value.
// UNSUPPORTED: valgrind

// `$assertoff`, `$asserton`, and `$assertkill` control global variables that
// enable each assertion.

// CHECK: moore.global_variable @__assertion_enabled{{.*}} : !moore.i1 init {
// CHECK-NEXT: [[TRUE:%.+]] = moore.constant 1 : i1
// CHECK-NEXT: moore.yield [[TRUE]]

// CHECK-LABEL: moore.module private @Sub
module Sub(input logic clk, input logic a);
  // CHECK: moore.procedure always
  always @(posedge clk) begin
    // CHECK: [[REF:%.+]] = moore.get_global_variable @[[EN_SUB:[^ ]+]]
    // CHECK: [[EN:%.+]] = moore.read [[REF]]
    // CHECK: [[EN2:%.+]] = moore.to_builtin_int [[EN]]
    // CHECK: cf.cond_br [[EN2]], ^[[CHECK:.+]], ^[[EXIT:[^ ]+]]
    // CHECK: ^[[CHECK]]:
    // CHECK: moore.assert immediate
    // CHECK: cf.br ^[[EXIT]]
    // CHECK: ^[[EXIT]]:
    assert (a);
  end

  // Concurrent assertions are enabled through their enable operand.
  // CHECK: [[REF:%.+]] = moore.get_global_variable @[[EN_CONC:[^ ]+]]
  // CHECK: [[EN:%.+]] = moore.read [[REF]]
  // CHECK: [[AND:%.+]] = moore.and {{%.+}}, [[EN]]
  // CHECK: [[EN2:%.+]] = moore.to_builtin_int [[AND]]
  // CHECK: verif.assert {{%.+}} if [[EN2]]
  // CHECK: [[REF:%.+]] = moore.get_global_variable @[[EN_CONC2:[^ ]+]]
  // CHECK: [[EN:%.+]] = moore.read [[REF]]
  // CHECK: [[EN2:%.+]] = moore.to_builtin_int [[EN]]
  // CHECK: verif.assert {{%.+}} if [[EN2]]
  assert property (@(posedge clk) disable iff (!a) a);
  assert property (@(posedge clk) a);
endmodule

// CHECK-LABEL: moore.module @Top
module Top(input logic clk, input logic a);
  Sub sub(.clk(clk), .a(a));
  // CHECK: moore.procedure always
  // CHECK: moore.get_global_variable @[[EN_TOP:[^ ]+]]
  always @(posedge clk) assert (a);

  // CHECK: moore.procedure initial
  initial begin
    // Without arguments, all assertions are controlled.
    // CHECK: [[FALSE:%.+]] = moore.constant 0 : i1
    // CHECK-DAG: [[REF1:%.+]] = moore.get_global_variable @[[EN_SUB]] :
    // CHECK-DAG: moore.blocking_assign [[REF1]], [[FALSE]]
    // CHECK-DAG: [[REF2:%.+]] = moore.get_global_variable @[[EN_CONC]] :
    // CHECK-DAG: moore.blocking_assign [[REF2]], [[FALSE]]
    // CHECK-DAG: [[REF3:%.+]] = moore.get_global_variable @[[EN_TOP]] :
    // CHECK-DAG: moore.blocking_assign [[REF3]], [[FALSE]]
    $assertoff;
    // A level of 1 only controls the assertions of the given scope.
    // CHECK: [[TRUE:%.+]] = moore.constant 1 : i1
    // CHECK-NEXT: [[REF:%.+]] = moore.get_global_variable @[[EN_TOP]] :
    // CHECK-NEXT: moore.blocking_assign [[REF]], [[TRUE]]
    // CHECK-NEXT: moore.return
    $asserton(1, Top);
  end

  // CHECK: moore.procedure initial
  initial begin
    // A level of 0 controls all assertions below the given scope.
    // CHECK: [[FALSE:%.+]] = moore.constant 0 : i1
    // CHECK-DAG: [[REF1:%.+]] = moore.get_global_variable @[[EN_SUB]] :
    // CHECK-DAG: moore.blocking_assign [[REF1]], [[FALSE]]
    // CHECK-DAG: [[REF2:%.+]] = moore.get_global_variable @[[EN_CONC]] :
    // CHECK-DAG: moore.blocking_assign [[REF2]], [[FALSE]]
    // CHECK-NOT: moore.get_global_variable @[[EN_TOP]] :
    // CHECK: moore.return
    $assertkill(0, sub);
  end
endmodule
