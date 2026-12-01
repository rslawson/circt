// RUN: arcilator %s --until-after=preproc | FileCheck %s

// Hierarchical paths are resolved before modules are flattened.
// CHECK-DAG: sim.fmt.literal "Top.a.leaf"
// CHECK-DAG: sim.fmt.literal "Top.b.leaf"

hw.module @Top(in %x: i1) {
  hw.instance "a" @Child(x: %x: i1) -> ()
  hw.instance "b" @Child(x: %x: i1) -> ()
}

hw.module @Child(in %x: i1) {
  hw.instance "leaf" @Leaf(x: %x: i1) -> ()
}

hw.module @Leaf(in %x: i1) {
  llhd.process {
    llhd.wait (%x : i1), ^bb1
  ^bb1:
    %0 = sim.fmt.hier_path
    sim.proc.print %0
    llhd.halt
  }
}
