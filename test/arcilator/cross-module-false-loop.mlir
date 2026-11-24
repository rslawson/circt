// RUN: arcilator %s --until-after=arc-opt | FileCheck %s

// The ports of @Foo and @Bar form a loop at the word level, but not at the bit
// level: `Foo.b` only depends on `Foo.a[39:16]`, which is zero, and `Bar.b`
// only depends on `Bar.a[15:0]`, which is zero. The loop only disappears once
// the instances are inlined and the extracts of the concatenations are folded.
// The logic is grouped into arcs before the instances are inlined, so the arcs
// form a loop at the word level, which SplitLoops has to break up by splitting
// the concatenations into separate arc results (XuanTie-C906
// `pcgen_btb_ifpc`).

// CHECK-LABEL: hw.module @Baz
// CHECK:         hw.output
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
