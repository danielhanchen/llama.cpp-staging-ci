#!/usr/bin/env bash
# Vulkan leg: the prebuilt's Vulkan asset on a GPU-less hosted runner. Does Vulkan find a device, does a
# software rasterizer (Mesa lavapipe, installed on purpose on Linux) get picked by the installer or by
# Studio Auto as a "GPU", and what does Auto launch with the Vulkan build. Every step logs; none can
# silently pass: results are read from the rows / logs, not the step tick.
set -u
OUT=out/vk; mkdir -p "$OUT"
MODEL="unsloth/Qwen3.5-0.8B-GGUF:UD-Q4_K_XL:l"
VK="$HOME/vk"
find_srv() { for c in build/bin/Release/llama-server.exe build/bin/llama-server.exe llama-server.exe build/bin/llama-server llama-server; do
  [ -e "$1/$c" ] && { echo "$1/$c"; return; }; done; }

echo "== install vulkan asset (installer --llama-backend vulkan)"
python u/studio/install_llama_prebuilt.py --install-dir "$VK" --published-repo unslothai/llama.cpp \
  --published-release-tag "$LLAMA_TAG" --llama-tag latest --llama-backend vulkan > "$OUT/install_vk.log" 2>&1
echo "install_vk rc=$?" | tee "$OUT/install_vk.rc"
grep -vE 'Downloading .*%' "$OUT/install_vk.log" | tail -15
SRV=$(find_srv "$VK"); echo "vk server: ${SRV:-none}"

lsdev() { [ -n "${SRV:-}" ] && { timeout 120 "$SRV" --list-devices > "$OUT/list_devices_$1.txt" 2>&1; echo "list-devices[$1] rc=$?"; cat "$OUT/list_devices_$1.txt" | tail -12; }; }
resolve() {
  for f in --resolve-prebuilt --resolve-backends; do
    python u/studio/install_llama_prebuilt.py $f latest --published-repo unslothai/llama.cpp --published-release-tag "$LLAMA_TAG" --install-dir "$HOME/.unsloth/llama.cpp" \
      --output-format json > "$OUT/resolve${f#--resolve}_$1.json" 2>"$OUT/resolve${f#--resolve}_$1.err"
    echo "resolve$f[$1] rc=$?"; head -c 1500 "$OUT/resolve${f#--resolve}_$1.json"; echo
  done
}
probe() {  # Studio detection + Auto load through the Vulkan build
  rm -rf "$OUT/drv_$1"
  LLAMA_SERVER_PATH="$SRV" python -u h/ghr/ghr_drive.py --studio u/studio/backend --out "$OUT/drv_$1" --rounds 3 --only auto,sweep \
    --model "$MODEL" > "$OUT/drv_$1.log" 2>&1
  echo "driver[$1] rc=$?"
  grep -E '^\[(detection|server_info|studio_auto|arm)\]' "$OUT/drv_$1.log" | cut -c1-1500
}

echo "== before any Vulkan driver"
lsdev nodrv; resolve nodrv
[ -n "${SRV:-}" ] && probe nodrv

if [ "$RUNNER_OS" = "Linux" ]; then
  echo "== installing Mesa lavapipe (software Vulkan) on purpose"
  sudo apt-get update -qq > /dev/null 2>&1; sudo apt-get install -y -qq mesa-vulkan-drivers vulkan-tools > "$OUT/apt.log" 2>&1
  echo "apt rc=$?"
  vulkaninfo --summary > "$OUT/vulkaninfo.txt" 2>&1; echo "vulkaninfo rc=$?"; grep -E 'deviceName|deviceType|driverID' "$OUT/vulkaninfo.txt"
  lsdev lvp; resolve lvp
  [ -n "${SRV:-}" ] && probe lvp
  echo "== CPU build Auto with lavapipe present (detection must stay CPU)"
  rm -rf "$OUT/drv_cpu_lvp"
  python -u h/ghr/ghr_drive.py --studio u/studio/backend --out "$OUT/drv_cpu_lvp" --rounds 1 --only auto --model "$MODEL" > "$OUT/drv_cpu_lvp.log" 2>&1
  echo "driver[cpu_lvp] rc=$?"; grep -E '^\[(detection|studio_auto)\]' "$OUT/drv_cpu_lvp.log" | cut -c1-1500
fi
echo "=== VK DONE ==="
