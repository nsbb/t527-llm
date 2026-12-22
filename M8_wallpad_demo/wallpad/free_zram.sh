#!/system/bin/sh
# zram writeback 백킹 파일(1GB) 해제 — 재부팅하면 원래대로 다시 생김. root로 실행.
[ -f /data/per_boot/zram_swap ] || { echo "already freed"; exit 0; }
swapoff /dev/block/zram0 || exit 1
echo 1 > /sys/block/zram0/reset
losetup -d /dev/block/loop0
rm -f /data/per_boot/zram_swap
echo lz4 > /sys/block/zram0/comp_algorithm
echo 3042717696 > /sys/block/zram0/disksize
mkswap /dev/block/zram0 >/dev/null && swapon /dev/block/zram0
cat /proc/swaps; df -h /data | tail -1
