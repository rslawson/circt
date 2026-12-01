// RUN: circt-opt %s --convert-to-arcs=break-loops --verify-diagnostics | FileCheck %s

// Loops that cannot be narrowed are broken through a signal driven with a delta
// delay, at the narrowest integer value on the loop. Here, each bit depends on
// itself after narrowing.

// CHECK-LABEL: hw.module @BitLoop(
hw.module @BitLoop(in %a: i2, out z: i2) {
  // CHECK:      [[A0:%.+]] = comb.extract %a from 0 : (i2) -> i1
  // CHECK-NEXT: [[OR0:%.+]] = comb.or [[A0]], [[PRB0:%.+]] : i1
  // CHECK-NEXT: [[FALSE0:%.+]] = hw.constant false
  // CHECK-NEXT: [[SIG0:%.+]] = llhd.sig [[FALSE0]] : <i1>
  // CHECK-NEXT: [[PRB0]] = llhd.prb [[SIG0]] : i1
  // CHECK-NEXT: [[DELTA0:%.+]] = llhd.constant_time <0ns, 1d>
  // CHECK-NEXT: llhd.drv [[SIG0]], [[OR0]] after [[DELTA0]] : i1
  // CHECK:      [[A1:%.+]] = comb.extract %a from 1 : (i2) -> i1
  // CHECK-NEXT: [[OR1:%.+]] = comb.or [[A1]], [[PRB1:%.+]] : i1
  // CHECK:      [[SIG1:%.+]] = llhd.sig
  // CHECK-NEXT: [[PRB1]] = llhd.prb [[SIG1]] : i1
  // CHECK:      llhd.drv [[SIG1]], [[OR1]] after
  // CHECK:      arc.call {{@.+}}([[PRB1]], [[PRB0]], %a)
  %0 = comb.or %a, %3 : i2
  // expected-warning @below {{combinational loop broken through a signal updated in delta cycles}}
  %1 = comb.extract %0 from 0 : (i2) -> i1
  // expected-warning @below {{combinational loop broken through a signal updated in delta cycles}}
  %2 = comb.extract %0 from 1 : (i2) -> i1
  %3 = comb.concat %2, %1 : i1, i1
  hw.output %0 : i2
}
