// RUN: circt-opt %s --arc-split-loops=break-loops --verify-diagnostics | FileCheck %s

// Loops that remain after splitting are broken through a signal driven with a
// delta delay, at the narrowest value on the loop.

// CHECK-LABEL: hw.module @UnbreakableLoop(
hw.module @UnbreakableLoop(in %a : i4, out x : i4) {
  // CHECK-NEXT: [[CALL:%.+]]:2 = arc.call @UnbreakableLoopArc(%a, [[PRB:%[^ ,)]+]])
  // CHECK-NEXT: [[ZERO:%.+]] = hw.constant 0 : i4
  // CHECK-NEXT: [[SIG:%.+]] = llhd.sig [[ZERO]] : <i4>
  // CHECK-NEXT: [[PRB]] = llhd.prb [[SIG]] : i4
  // CHECK-NEXT: [[DELTA:%.+]] = llhd.constant_time <0ns, 1d>
  // CHECK-NEXT: llhd.drv [[SIG]], [[CALL]]#0 after [[DELTA]] : i4
  // CHECK-NEXT: hw.output [[CALL]]#1 : i4
  // expected-warning @below {{combinational loop broken through a signal updated in delta cycles}}
  %0, %1 = arc.call @UnbreakableLoopArc(%a, %0) : (i4, i4) -> (i4, i4)
  hw.output %1 : i4
}

arc.define @UnbreakableLoopArc(%arg0: i4, %arg1: i4) -> (i4, i4) {
  %true = hw.constant true
  %0:2 = scf.if %true -> (i4, i4) {
    scf.yield %arg0, %arg1 : i4, i4
  } else {
    scf.yield %arg1, %arg0 : i4, i4
  }
  arc.output %0#0, %0#1 : i4, i4
}

// A loop through an `arc.execute`, which ConvertToArcs does not look through.
// CHECK-LABEL: hw.module @LoopThroughExecute(
hw.module @LoopThroughExecute(in %a : i8, out x : i1) {
  // CHECK:      arc.call @Add(%a, [[PRB:%[^ ,)]+]])
  // CHECK:      [[EXEC:%.+]] = arc.execute
  // CHECK:      [[SIG:%.+]] = llhd.sig
  // CHECK-NEXT: [[PRB]] = llhd.prb [[SIG]] : i1
  // CHECK:      llhd.drv [[SIG]], [[EXEC]] after
  // CHECK:      arc.call @Not([[PRB]])
  %0 = arc.call @Add(%a, %1) : (i8, i1) -> i8
  // expected-warning @below {{combinational loop broken through a signal updated in delta cycles}}
  %1 = arc.execute (%0 : i8) -> (i1) {
  ^bb0(%arg0: i8):
    %2 = comb.extract %arg0 from 0 : (i8) -> i1
    arc.output %2 : i1
  }
  %3 = arc.call @Not(%1) : (i1) -> i1
  hw.output %3 : i1
}

arc.define @Add(%arg0: i8, %arg1: i1) -> i8 {
  %0 = comb.concat %arg1, %arg1, %arg1, %arg1, %arg1, %arg1, %arg1, %arg1 : i1, i1, i1, i1, i1, i1, i1, i1
  %1 = comb.add %arg0, %0 : i8
  arc.output %1 : i8
}

arc.define @Not(%arg0: i1) -> i1 {
  %true = hw.constant true
  %0 = comb.xor %arg0, %true : i1
  arc.output %0 : i1
}
