// RUN: arcilator %s --until-after=preproc 2>&1 | FileCheck %s

// Functions exported through DPI that the design does not call are removed,
// since arcilator does not support DPI exports.
// CHECK: warning: ignoring function exported through DPI
// CHECK-LABEL: module attributes
// CHECK-NOT: func.func @exported
// CHECK: hw.module @Top
func.func @exported(%arg0: !llhd.ref<i8>) attributes {circt.dpi.export = "exported"} {
  %0 = llhd.prb %arg0 : i8
  return
}
hw.module @Top(in %a: i8, out b: i8) {
  hw.output %a : i8
}
