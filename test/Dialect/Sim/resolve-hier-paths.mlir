// RUN: circt-opt --sim-resolve-hier-paths %s | FileCheck %s

// CHECK-LABEL: hw.module @Top
// CHECK-NEXT:    sim.fmt.literal "Top"
// CHECK-NEXT:    hw.instance "a" @[[CHILD_A:Child_[0-9]+]](
// CHECK-NEXT:    hw.instance "b" @[[CHILD_B:Child_[0-9]+]](
// CHECK-NEXT:    hw.instance "c" @Single(
// CHECK-NEXT:    hw.instance "d" @Plain(
hw.module @Top(in %x: i1) {
  %0 = sim.fmt.hier_path
  hw.instance "a" @Child(x: %x: i1) -> ()
  hw.instance "b" @Child(x: %x: i1) -> ()
  hw.instance "c" @Single() -> ()
  hw.instance "d" @Plain() -> ()
}

// Modules instantiating modules with hierarchical paths are duplicated, even
// if they contain no hierarchical paths themselves.
// CHECK-DAG: hw.module @[[CHILD_A]](
// CHECK-DAG: hw.module @[[CHILD_B]](
// CHECK-NOT: hw.module @Child(
hw.module @Child(in %x: i1) {
  hw.instance "leaf" @Leaf(x: %x: i1) -> ()
}

// The hierarchical path is resolved within processes.
// CHECK-DAG: sim.fmt.literal "Top.a.leaf"
// CHECK-DAG: sim.fmt.literal "Top.b.leaf"
// CHECK-NOT: hw.module @Leaf(
hw.module @Leaf(in %x: i1) {
  llhd.process {
    llhd.wait (%x : i1), ^bb1
  ^bb1:
    %0 = sim.fmt.hier_path escaped
    sim.proc.print %0
    llhd.halt
  }
}

// Modules with a single instance keep their name.
// CHECK-LABEL: hw.module @Single(
// CHECK-NEXT:    sim.fmt.literal "Top.c"
hw.module @Single() {
  %0 = sim.fmt.hier_path
}

// Modules without hierarchical paths are left unchanged.
// CHECK-LABEL: hw.module @Plain(
hw.module @Plain() {
}
