#!/bin/bash
# T=4 세트 보드 검증: (1) 자유 생성 20문장 추측 검증 on/off 속도, (2) TF 220 정확도
ADB=/mnt/c/Users/nsbb/AppData/Local/Android/Sdk/platform-tools/adb.exe
D=/data/local/tmp/kanana_pf4_sys2; R="cd /data/local/tmp/kanana_board && ./kanana_runner5 $D"
$ADB shell "ln -sf /data/local/tmp/kanana_m16_sys2/prompts_leel.bin $D/prompts_leel.bin"
echo "== nospec 20"; $ADB shell "cd /data/local/tmp/kanana_board && KNOSPEC=1 KNOCORP=1 timeout 900 ./kanana_runner5 $D $D/prompts_leel.bin $D/gen_nospec.txt 0 96 | head -22 | tail -21"
echo "== spec 20"; $ADB shell "cd /data/local/tmp/kanana_board && timeout 900 ./kanana_runner5 $D $D/prompts_leel.bin $D/gen_spec.txt 0 96 | head -23 | tail -22"
mkdir -p ../../work/board/pf4; cd ../../work/board/pf4 && $ADB pull $D/gen_nospec.txt . >/dev/null && $ADB pull $D/gen_spec.txt . >/dev/null
python3 -c "
a=[l.split() for l in open('gen_nospec.txt')]; b=[l.split() for l in open('gen_spec.txt')]
n=min(len(a),len(b)); same=sum(x==y for x,y in zip(a[:n],b[:n])); print(f'spec vs nospec identical {same}/{n}')
m16=[l.split() for l in open('../m16_sys2_out_leel.txt')]; print('nospec vs m16(1-token NB) identical', sum(x==y for x,y in zip(a[:n],m16[:n])), '/', n)"
cd - >/dev/null
echo "== TF"; $ADB shell "cd /data/local/tmp/kanana_board && KTF=1 ./kanana_runner5 $D /data/local/tmp/tf_sys2.bin $D/tf_out.txt > $D/tf.log 2>&1; tail -1 $D/tf.log"
