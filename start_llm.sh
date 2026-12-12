#!/bin/sh
# Starts one identical llama-server per agent: 4 on this Mac (ports 8081-8084) and 1 on the UNO Q (port 8081 on the board).
# Every server: same model file, 2 threads, 1024 context, 1 slot, batch 512, no mmap. Stop them all with: ./start_llm.sh stop
cd "$(dirname "$0")"
ADB=$(command -v adb || ls ~/Library/Arduino15/packages/arduino/tools/adb/*/adb | tail -1)
MODEL=SmolLM2-360M-Instruct-Q4_K_M.gguf
ARGS="-t 2 -tb 2 -c 1024 --parallel 1 -b 512 -ub 512 --load-mode none --device none -ngl 0 --host 127.0.0.1"   # CPU only, 2 threads, model fully in RAM
BOARD=/home/arduino/llm

if [ "$1" = "stop" ]; then
  pkill -f "llama-server -m models/$MODEL"
  "$ADB" shell "pkill -x llama-server"
  echo stopped; exit 0
fi

# board: copy the matching Linux build (same version as the Mac's brew llama.cpp) and the same model file, once
if ! "$ADB" shell "test -f $BOARD/$MODEL && test -x $BOARD/llama-b12977/llama-server"; then
  "$ADB" shell "mkdir -p $BOARD"
  "$ADB" push dl/b12977/llama-b12977 $BOARD/
  "$ADB" push models/$MODEL $BOARD/
fi
"$ADB" shell "pkill -x llama-server; cd $BOARD/llama-b12977 && LD_LIBRARY_PATH=. setsid nohup ./llama-server -m $BOARD/$MODEL $ARGS --port 8081 > $BOARD/server.log 2>&1 < /dev/null &"

# Mac: one server per Mac agent
pkill -f "llama-server -m models/$MODEL"
for p in 8081 8082 8083 8084; do
  nohup llama-server -m models/$MODEL $ARGS --port $p > /tmp/llama_$p.log 2>&1 &
done
sleep 10
for p in 8081 8082 8083 8084; do printf "Mac %s: " $p; curl -s http://127.0.0.1:$p/health; echo; done
printf "Board 8081: "; "$ADB" shell "curl -s http://127.0.0.1:8081/health"; echo
echo "Memory (RSS, KB):"; ps -o rss=,command= -p "$(pgrep -d, -x llama-server)" | cut -c1-60
"$ADB" shell "ps -o rss=,args= -C llama-server" | cut -c1-60
memory_pressure | tail -1
