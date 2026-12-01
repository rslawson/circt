// RUN: circt-verilog %s --timescale=1ns/1ns | arcilator --run --jit-entry=top_main | FileCheck %s
// REQUIRES: arcilator-jit

// Queues held in variables and passed between processes, as used by NVDLA's
// testbench to track outstanding transactions.
module top;
  typedef struct packed { logic [7:0] id; logic [63:0] addr; } txn_t;
  txn_t q [$];
  logic clk = 0;

  always @(posedge clk) begin
    txn_t t;
    if (q.size() != 0) begin
      t = q.pop_front();
      $display("pop id=%0d addr=%h size=%0d", t.id, t.addr, q.size());
    end
  end

  initial begin
    txn_t t;
    int ints [$];
    // CHECK: empty=1
    $display("empty=%0d", q.size() == 0);
    t.id = 1; t.addr = 64'h10; q.push_back(t);
    t.id = 2; t.addr = 64'h20; q.push_back(t);
    t.id = 0; t.addr = 64'h0; q.push_front(t);
    // CHECK: size=3 first=0 last=2 mid=1
    $display("size=%0d first=%0d last=%0d mid=%0d", q.size(), q[0].id, q[$].id, q[1].id);
    ints.push_back(5); ints.push_back(6); ints.insert(1, 7); ints[0] = 4; ints.delete(2);
    // CHECK: ints=4 7 size=2
    $display("ints=%0d %0d size=%0d", ints[0], ints[1], ints.size());
    // CHECK: pop id=0 addr=0000000000000000 size=2
    // CHECK: pop id=1 addr=0000000000000010 size=1
    // CHECK: pop id=2 addr=0000000000000020 size=0
    repeat (4) begin #1 clk = 1; #1 clk = 0; end
  end
endmodule
