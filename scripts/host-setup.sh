#!/bin/sh
# Host settings for timed runs; they reset at every boot.
#   sudo scripts/host-setup.sh [cpu]     NPU and CPUs to performance mode, NPU interrupts to cpu (default 5)
#   scripts/host-setup.sh --check [cpu]  only check; exits 0 if all settings hold
check=0
[ "$1" = "--check" ] && { check=1; shift; }
cpu=${1:-5}
case $cpu in '' | *[!0-9]*) echo "host-setup.sh: CPU must be a number, not '$cpu'" >&2; exit 2 ;; esac
log=$(mktemp) || exit 2
trap 'rm -f "$log"' EXIT
rc=0

# the NPU's MSI vectors
vectors() {
  for dev in /sys/bus/pci/drivers/amdxdna/????:??:??.?; do
    [ -d "$dev/msi_irqs" ] || continue
    for v in "$dev"/msi_irqs/*; do
      v=${v##*/}
      [ -e "/proc/irq/$v/smp_affinity_list" ] && echo "$v"
    done
  done
}

if [ $check = 0 ]; then
  # write to a file, not a pipe: a killed xrt-smi can hang the driver
  if ! xrt-smi configure --pmode performance > "$log" 2>&1; then
    echo "power mode: xrt-smi configure failed:"; cat "$log"; rc=1
  fi
  for v in $(vectors); do
    echo "$cpu" > "/proc/irq/$v/smp_affinity_list" || { echo "irq: cannot route $v"; rc=1; }
  done
  for f in /sys/devices/system/cpu/cpu[0-9]*/cpufreq/scaling_governor; do
    [ -e "$f" ] || continue  # no cpufreq: reported below
    echo performance > "$f" || { echo "governor: cannot write $f"; rc=1; }
  done
fi

xrt-smi examine -r all > "$log" 2>&1
mode=$(grep -m 1 'Power Mode' "$log" | sed 's/.*: *//; s/ *$//' | tr 'A-Z' 'a-z')
if [ "$mode" = performance ]; then echo "power mode: performance"
else echo "power mode: '$mode', want performance"; rc=1; fi

bad= n=0
for v in $(vectors); do
  n=$((n + 1))
  got=$(cat "/proc/irq/$v/smp_affinity_list")
  [ "$got" = "$cpu" ] || bad="$bad $v->$got"
done
if [ $n = 0 ]; then echo "irq: no NPU interrupt found"; rc=1
elif [ -n "$bad" ]; then echo "irq: not on CPU $cpu:$bad"; rc=1
else echo "irq: $n NPU interrupts on CPU $cpu"; fi

if [ ! -e /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor ]; then echo "governor: no cpufreq"; rc=1
else
  other=$(cat /sys/devices/system/cpu/cpu[0-9]*/cpufreq/scaling_governor | grep -v -x performance | sort | uniq -c |
    tr -s ' ')
  if [ -z "$other" ]; then echo "governor: performance on every CPU"
  else echo "governor: not performance on every CPU:$other"; rc=1; fi
fi

exit $rc
