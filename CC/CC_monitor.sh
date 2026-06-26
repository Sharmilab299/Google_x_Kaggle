#!/bin/bash

echo "=== Claude Code Training Monitor ==="
echo "Time: $(date)"
echo ""

# Check if process is running
PID=$(ps aux | grep "CC_Script.py" | grep -v grep | awk '{print $2}' | head -1)
if [ -z "$PID" ]; then
    echo "Status: Not running or completed"
else
    echo "Status: Running (PID: $PID)"
    CPU=$(ps aux | grep "$PID" | grep -v grep | awk '{print $3}')
    MEM=$(ps aux | grep "$PID" | grep -v grep | awk '{print $4}')
    TIME=$(ps aux | grep "$PID" | grep -v grep | awk '{print $10}')
    echo "CPU: ${CPU}%"
    echo "Memory: ${MEM}%"
    echo "Runtime: $TIME"
fi

echo ""
echo "=== Output Files ==="
ls -lh ./CC/ | grep -E "(submission|log|pkl)"

echo ""
echo "=== Latest Log (last 30 lines) ==="
tail -30 ./CC/CC_training_log.txt 2>/dev/null || echo "No output yet (buffered)"
