// RUN: circt-opt --sccp %s | FileCheck %s

// Values on use-def cycles in a module body must be treated as unknown by
// SCCP. Otherwise branches on them inside processes are considered dead, and
// the values yielded by the processes are replaced with constants.

// CHECK-LABEL: hw.module @RegisterCycle
hw.module @RegisterCycle(in %clk : !seq.clock, in %d : i8, out q : i8) {
  %c0_i8 = hw.constant 0 : i8
  %false = hw.constant false
  %true = hw.constant true
  %r = seq.firreg %n clock %clk : i1
  %n = comb.xor %r, %true : i1
  %0:2 = llhd.process -> i8, i1 {
    cf.br ^bb1(%c0_i8, %false : i8, i1)
  // CHECK: ^bb1([[V:%.+]]: i8, [[EN:%.+]]: i1):
  ^bb1(%v: i8, %en: i1):
    // CHECK: llhd.wait yield ([[V]], [[EN]] : i8, i1)
    llhd.wait yield (%v, %en : i8, i1), (%r : i1), ^bb2(%r : i1)
  ^bb2(%old: i1):
    %x = comb.xor bin %old, %true : i1
    %p = comb.and bin %x, %r : i1
    cf.cond_br %p, ^bb3, ^bb1(%c0_i8, %false : i8, i1)
  ^bb3:
    cf.br ^bb1(%d, %true : i8, i1)
  }
  hw.output %0#0 : i8
}

hw.module.extern @Ext(in %a : i1, out b : i1)

// CHECK-LABEL: hw.module @InstanceCycle
hw.module @InstanceCycle(in %clk : i1, out q : i1) {
  %false = hw.constant false
  %true = hw.constant true
  %x.b = hw.instance "x" @Ext(a: %y.b : i1) -> (b: i1)
  %y.b = hw.instance "y" @Ext(a: %x.b : i1) -> (b: i1)
  %0:2 = llhd.process -> i1, i1 {
    cf.br ^bb1(%false, %false : i1, i1)
  // CHECK: ^bb1([[V:%.+]]: i1, [[EN:%.+]]: i1):
  ^bb1(%v: i1, %en: i1):
    // CHECK: llhd.wait yield ([[V]], [[EN]] : i1, i1)
    llhd.wait yield (%v, %en : i1, i1), (%clk : i1), ^bb2
  ^bb2:
    cf.cond_br %x.b, ^bb3, ^bb1(%false, %false : i1, i1)
  ^bb3:
    cf.br ^bb1(%true, %true : i1, i1)
  }
  hw.output %0#1 : i1
}
