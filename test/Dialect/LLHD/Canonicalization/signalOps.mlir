// RUN: circt-opt %s -canonicalize='top-down=true region-simplify=aggressive' | FileCheck %s

// CHECK-LABEL: @drv_folding
// CHECK-SAME: %[[SIG:.*]]: !llhd.ref<i32>
// CHECK-SAME: %[[VAL:.*]]: i32
// CHECK-SAME: %[[TIME:.*]]: !llhd.time
// CHECK-SAME: %[[COND:.*]]: i1
func.func @drv_folding(%sig: !llhd.ref<i32>, %val: i32, %time: !llhd.time, %cond: i1) {
  %true = hw.constant 1 : i1
  %false = hw.constant 0 : i1

  // CHECK-NEXT: llhd.drv %[[SIG]], %[[VAL]] after %[[TIME]] :
  llhd.drv %sig, %val after %time : i32
  // CHECK-NEXT: llhd.drv %[[SIG]], %[[VAL]] after %[[TIME]] if %[[COND]] :
  llhd.drv %sig, %val after %time if %cond : i32
  llhd.drv %sig, %val after %time if %false : i32
  // CHECK-NEXT: llhd.drv %[[SIG]], %[[VAL]] after %[[TIME]] :
  llhd.drv %sig, %val after %time if %true : i32
  // CHECK-NEXT: llhd.assign %[[SIG]], %[[VAL]] :
  llhd.assign %sig, %val : i32
  // CHECK-NEXT: llhd.assign %[[SIG]], %[[VAL]] if %[[COND]] :
  llhd.assign %sig, %val if %cond : i32
  llhd.assign %sig, %val if %false : i32
  // CHECK-NEXT: llhd.assign %[[SIG]], %[[VAL]] :
  llhd.assign %sig, %val if %true : i32

  // CHECK-NEXT: return
  return
}

// Signals local to a procedural region that are never probed are removed.
// CHECK-LABEL: @UnreadLocalSignal
hw.module @UnreadLocalSignal(in %a: i4, in %b: i1, out o: i4) {
  // CHECK-NOT: llhd.sig
  // CHECK-NOT: llhd.assign
  // CHECK: hw.output %a
  %0 = llhd.combinational -> i4 {
    %c0_i2 = hw.constant 0 : i2
    %sig = llhd.sig : <i4>
    %bit = llhd.sig.extract %sig from %c0_i2 : <i4> -> <i1>
    llhd.assign %bit, %b : i1
    llhd.assign %sig, %a : i4
    llhd.yield %a : i4
  }
  hw.output %0 : i4
}

// Signals that are probed, or that are not local to a procedural region, are
// kept.
// CHECK-LABEL: @ReadOrModuleSignal
hw.module @ReadOrModuleSignal(in %a: i4, out o: i4) {
  // CHECK: llhd.sig
  %sig = llhd.sig %a : <i4>
  %t = llhd.constant_time <0ns, 1d>
  llhd.drv %sig, %a after %t : i4
  // CHECK: llhd.combinational
  %0 = llhd.combinational -> i4 {
    // CHECK: llhd.sig
    // CHECK: llhd.prb
    %local = llhd.sig : <i4>
    llhd.assign %local, %a : i4
    %p = llhd.prb %local : i4
    llhd.yield %p : i4
  }
  hw.output %0 : i4
}
