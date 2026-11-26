#!/bin/bash
# Build and test every branch of the stack in order.
cd "$(dirname "$0")"
for b in ${BRANCHES:-rs/large-memory-performance rs/arcilator-register-taps rs/hw-imdce-fixes}; do
  git checkout -q --detach "$b" || { echo "$b: checkout failed"; continue; }
  log="logs/${b//\//_}.log"; mkdir -p logs
  ninja -C build -j8 check-circt > "$log" 2>&1
  status=$?
  summary=$(grep -E "^  (Passed|Failed)" "$log" | tr -s ' ' | tr '\n' ' ')
  fails=$(grep -E "^  CIRCT :: " "$log" | head -5 | tr '\n' ' ')
  echo "$b: exit $status $summary $fails"
done
