// RUN: circt-verilog %s --timescale=1ns/1ns | arcilator --run --jit-entry=top_main | FileCheck %s
// REQUIRES: arcilator-jit

// Associative arrays held in variables, written by blocking assignments in
// clocked processes as in the memory models of VeeR's testbench, and read by
// other processes.
module top;
  logic clk = 0;
  bit [7:0] mem [bit [31:0]];
  bit [31:0] addr = 32'h10;
  bit [7:0] rdata;
  int count;

  always @(negedge clk) begin
    mem[addr] = mem[addr] + 8'h01;
    mem[addr + 1] = mem[addr] + 8'h10;
  end
  always @(posedge clk)
    rdata <= mem[addr + 1];

  initial begin
    mem[32'h10] = 8'h11;
    mem[32'h1000] = 8'haa;
    // CHECK: size=2 mem[10]=11 exists 11=0 1000=1
    $display("size=%0d mem[10]=%h exists 11=%0d 1000=%0d", mem.size(),
             mem[32'h10], mem.exists(32'h11), mem.exists(32'h1000));
    #1 clk = 1; #1 clk = 0; #1;
    // CHECK: rdata=00 mem[10]=12 mem[11]=22 size=3
    $display("rdata=%h mem[10]=%h mem[11]=%h size=%0d", rdata, mem[32'h10],
             mem[32'h11], mem.size());
    #1 clk = 1; #1;
    // CHECK: rdata=22
    $display("rdata=%h", rdata);
    #1 clk = 0;
    addr = 32'h20;
    #1 clk = 1; #1 clk = 0;
    // CHECK: key=00000010 value=12
    // CHECK: key=00000011 value=22
    // CHECK: key=00000020 value=01
    // CHECK: key=00000021 value=11
    // CHECK: key=00001000 value=aa
    begin
      bit [31:0] k;
      if (mem.first(k)) do begin
        count++;
        $display("key=%h value=%h", k, mem[k]);
      end while (mem.next(k));
    end
    mem.delete(32'h1000);
    // CHECK: count=5 size=4 exists 1000=0
    $display("count=%0d size=%0d exists 1000=%0d", count, mem.size(),
             mem.exists(32'h1000));
    $finish;
  end
endmodule
