# Kanana MLP NB 3개를 빈 보조 파티션으로 옮기고 심볼릭 링크 (/data 여유 확보, root)
K=/data/local/tmp/kanana_pf4_nosys/nb
mv_link() { f=$1; d=$2; mkdir -p $d && cp $K/$f $d/$f && cmp $K/$f $d/$f && chmod 644 $d/$f && rm $K/$f && ln -s $d/$f $K/$f && echo "moved $f -> $d"; }
mv_link L03m_int16.nb /treadahead/llm
mv_link L02m_int16.nb /treadahead/llm
mv_link L01m_int16.nb /Reserve0/llm
chmod 755 /treadahead/llm /Reserve0/llm 2>/dev/null
ls -la $K | grep -- "->"
df -h /data /treadahead /Reserve0 | tail -3
