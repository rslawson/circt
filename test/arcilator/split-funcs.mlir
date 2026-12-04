// RUN: arcilator %s --emit-mlir --split-funcs-threshold=4 | FileCheck %s

// Large functions, including the eval function of a model, are split into
// functions called from them.

// CHECK-LABEL: llvm.func @Counter_initial(%arg0: !llvm.ptr)
// CHECK: llvm.call @Counter_initial_split_func0(%arg0)
// CHECK-DAG: llvm.func @Counter_eval0(%arg0: !llvm.ptr)
// CHECK-DAG: llvm.func @Counter_eval1(%arg0: !llvm.ptr)
// CHECK-LABEL: llvm.func @Counter_eval(%arg0: !llvm.ptr)
// CHECK: llvm.call @Counter_eval0(%arg0)
// CHECK: llvm.call @Counter_eval1(%arg0)
hw.module @Counter(in %clk: !seq.clock, in %en: i1, out q: i8, out r: i8) {
  %c1_i8 = hw.constant 1 : i8
  %c2_i8 = hw.constant 2 : i8
  %0 = comb.add %q, %c1_i8 : i8
  %1 = comb.mux %en, %0, %q : i8
  %q = seq.compreg %1, %clk : i8
  %2 = comb.mul %r, %c2_i8 : i8
  %3 = comb.xor %2, %q : i8
  %r = seq.compreg %3, %clk : i8
  hw.output %q, %r : i8, i8
}
