// RUN: arcilator %s --flatten-modules-first --until-after=arc-conv | FileCheck %s

// With `--flatten-modules-first`, all instances are inlined before the modules
// are converted to arcs, such that arcs are formed across module boundaries.
// The inlined logic is canonicalized first, which removes word-level loops
// through the ports that do not exist at the bit level.

// CHECK-LABEL: hw.module @Baz
// CHECK-NOT:     hw.instance
// CHECK-NOT:     arc.state
// CHECK:         [[C:%.+]] = hw.constant 0 : i64
// CHECK:         hw.output [[C]]
hw.module private @Foo(in %a : i40, out b : i40) {
  %c0_i16 = hw.constant 0 : i16
  %0 = comb.extract %a from 16 : (i40) -> i24
  %1 = comb.concat %0, %c0_i16 : i24, i16
  hw.output %1 : i40
}

hw.module private @Bar(in %a : i40, out b : i40, out c : i64) {
  %c0_i24 = hw.constant 0 : i24
  %0 = comb.concat %c0_i24, %a : i24, i40
  %1 = comb.extract %a from 0 : (i40) -> i16
  %2 = comb.concat %c0_i24, %1 : i24, i16
  hw.output %2, %0 : i40, i64
}

hw.module @Baz(out c : i64) {
  %Bar.b, %Bar.c = hw.instance "Bar" @Bar(a: %Foo.b: i40) -> (b: i40, c: i64)
  %Foo.b = hw.instance "Foo" @Foo(a: %Bar.b: i40) -> (b: i40)
  hw.output %Bar.c : i64
}
