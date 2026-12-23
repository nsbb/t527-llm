package com.hdclabs.llmchat;

import android.content.Context;
import android.graphics.Canvas;
import android.graphics.Color;
import android.graphics.Paint;
import android.graphics.Path;
import android.os.Handler;
import android.os.HandlerThread;
import android.os.Looper;
import android.view.View;

import java.io.BufferedReader;
import java.io.FileReader;
import java.util.Locale;

/**
 * CPU · NPU 사용률 · NPU 메모리 · RAM 을 1초마다 읽어 막대 + 최근 60초 그래프로 보여 준다.
 * - CPU: /proc/stat (전체 코어 합)
 * - NPU 사용률: /sys/kernel/debug/viplite/time_profile 의 inference_time(us) 증가분 ÷ 경과 시간
 * - NPU 메모리: /sys/kernel/debug/viplite/mem_profile 의 current/peak (모든 프로세스 합, 드라이버 기준)
 * - RAM: /proc/meminfo MemTotal − MemAvailable
 * debugfs 를 못 읽는 기기(SELinux enforcing 등)에서는 NPU 줄에 "읽을 수 없음"을 표시한다.
 */
public class SysMonitorView extends View {
    private static final int N = 60;                 // 그래프 길이 (초)
    private static final double NPU_MEM_LIMIT_GB = 1.75;   // 한 프로세스 NB 총량 실측 상한 (참고선)

    private final float[] cpuHist = new float[N], npuHist = new float[N];
    private int head = 0, filled = 0;

    // 표시 값 (UI 스레드에서 읽음)
    private volatile float cpuPct = -1, npuPct = -1;
    private volatile int cores = 0;
    private volatile long ramTotalKb, ramAvailKb, npuMemCur = -1, npuMemPeak = -1;

    // 이전 샘플
    private long prevIdle = -1, prevTotal = -1, prevInfUs = -1, prevWallNs = -1;

    private final Paint text = new Paint(Paint.ANTI_ALIAS_FLAG), bg = new Paint(), fg = new Paint(), line = new Paint(Paint.ANTI_ALIAS_FLAG), mark = new Paint();
    private HandlerThread th;
    private Handler bgH;
    private final Handler ui = new Handler(Looper.getMainLooper());
    private float dp;
    private boolean dark;

    /** 어두운 배경용 (월패드 데모 화면): 글자 밝게, 크기 배율 */
    public void setDark(float scale) {
        dark = true;
        dp = dp * scale;
        text.setTextSize(12 * dp);
        text.setColor(0xDDFFFFFF);
        bg.setColor(0x26FFFFFF);
        line.setStrokeWidth(1.5f * dp);
        requestLayout();
    }

    public SysMonitorView(Context c) {
        super(c);
        dp = c.getResources().getDisplayMetrics().density;
        text.setTextSize(12 * dp);
        text.setColor(Color.rgb(40, 40, 40));
        bg.setColor(Color.rgb(230, 230, 230));
        line.setStyle(Paint.Style.STROKE);
        line.setStrokeWidth(1.5f * dp);
        mark.setColor(Color.rgb(200, 40, 40));
        mark.setStrokeWidth(1.5f * dp);
    }

    @Override protected void onAttachedToWindow() {
        super.onAttachedToWindow();
        th = new HandlerThread("sysmon");
        th.start();
        bgH = new Handler(th.getLooper());
        bgH.post(tick);
    }

    @Override protected void onDetachedFromWindow() {
        if (th != null) th.quitSafely();
        super.onDetachedFromWindow();
    }

    private final Runnable tick = new Runnable() {
        @Override public void run() {
            sample();
            ui.post(SysMonitorView.this::invalidate);
            if (bgH != null) bgH.postDelayed(this, 1000);
        }
    };

    private void sample() {
        // CPU
        try (BufferedReader r = new BufferedReader(new FileReader("/proc/stat"))) {
            String[] f = r.readLine().trim().split("\\s+");      // cpu user nice system idle iowait irq softirq steal
            long total = 0;
            for (int i = 1; i < f.length && i <= 8; i++) total += Long.parseLong(f[i]);
            long idle = Long.parseLong(f[4]) + Long.parseLong(f[5]);
            if (prevTotal >= 0 && total > prevTotal) cpuPct = 100f * (1f - (float) (idle - prevIdle) / (total - prevTotal));
            prevIdle = idle; prevTotal = total;
            int n = 0; String l;
            while ((l = r.readLine()) != null && l.startsWith("cpu")) n++;
            cores = n;
        } catch (Exception e) { cpuPct = -1; }
        // RAM
        try (BufferedReader r = new BufferedReader(new FileReader("/proc/meminfo"))) {
            String l;
            while ((l = r.readLine()) != null) {
                if (l.startsWith("MemTotal:")) ramTotalKb = kb(l);
                else if (l.startsWith("MemAvailable:")) { ramAvailKb = kb(l); break; }
            }
        } catch (Exception ignored) { }
        // NPU 사용률
        try (BufferedReader r = new BufferedReader(new FileReader("/sys/kernel/debug/viplite/time_profile"))) {
            String l = r.readLine();
            int i = l.indexOf("inference_time=");
            long inf = Long.parseLong(l.substring(i + 15, l.indexOf(' ', i + 15)).replaceAll("\\D", ""));
            long now = System.nanoTime();
            if (prevInfUs >= 0 && inf >= prevInfUs) {
                double wallUs = (now - prevWallNs) / 1000.0;
                npuPct = (float) Math.min(100, Math.max(0, 100.0 * (inf - prevInfUs) / wallUs));
            }
            prevInfUs = inf; prevWallNs = now;
        } catch (Exception e) {
            // 월패드 드라이버: time_profile 없음 → core_loading ("NPU Loading -----> Core0: 81%", 직전 읽기 이후 평균)
            try (BufferedReader r2 = new BufferedReader(new FileReader("/sys/kernel/debug/viplite/core_loading"))) {
                String l = r2.readLine();
                java.util.regex.Matcher m = java.util.regex.Pattern.compile("(\\d+)%").matcher(l);
                npuPct = m.find() ? Math.min(100, Integer.parseInt(m.group(1))) : -1;
            } catch (Exception e2) { npuPct = -1; }
        }
        // NPU 메모리
        try (BufferedReader r = new BufferedReader(new FileReader("/sys/kernel/debug/viplite/mem_profile"))) {
            String l;
            while ((l = r.readLine()) != null) {
                String t = l.trim();
                if (t.startsWith("|") && t.contains("0x")) {
                    String[] f = t.split("\\|");
                    npuMemCur = Long.parseLong(f[1].trim().substring(2), 16);
                    npuMemPeak = Long.parseLong(f[2].trim().substring(2), 16);
                    break;
                }
            }
        } catch (Exception e) { npuMemCur = -1; }
        cpuHist[head] = Math.max(0, cpuPct);
        npuHist[head] = Math.max(0, npuPct);
        head = (head + 1) % N;
        if (filled < N) filled++;
    }

    private static long kb(String l) { return Long.parseLong(l.replaceAll("\\D", "")); }

    @Override protected void onMeasure(int w, int h) {
        setMeasuredDimension(MeasureSpec.getSize(w), (int) (4 * 20 * dp + 6 * dp));
    }

    @Override protected void onDraw(Canvas c) {
        float W = getWidth(), rowH = 20 * dp, labW = 74 * dp, barW = (W - labW) * 0.30f, txtX = labW + barW + 8 * dp;
        float graphW = (W - labW) * 0.22f, graphX = W - graphW;
        float y = 2 * dp;

        // CPU
        row(c, y, rowH, labW, barW, "CPU" + (cores > 0 ? " " + cores + "코어" : ""), cpuPct < 0 ? -1 : cpuPct / 100f, Color.rgb(21, 101, 192),
                cpuPct < 0 ? "읽을 수 없음" : String.format(Locale.US, "사용 %.0f%% · 남음 %.0f%%", cpuPct, 100 - cpuPct), txtX);
        graph(c, graphX, y + 2 * dp, graphW, rowH - 4 * dp, cpuHist, Color.rgb(21, 101, 192));
        y += rowH;
        // NPU 사용률
        row(c, y, rowH, labW, barW, "NPU 사용", npuPct < 0 ? -1 : npuPct / 100f, Color.rgb(46, 125, 50),
                npuPct < 0 ? "읽을 수 없음 (드라이버 정보 접근 불가)" : String.format(Locale.US, "추론 중 %.0f%% · 쉼 %.0f%%", npuPct, 100 - npuPct), txtX);
        graph(c, graphX, y + 2 * dp, graphW, rowH - 4 * dp, npuHist, Color.rgb(46, 125, 50));
        y += rowH;
        // RAM (NPU는 전용 메모리가 없고 이 RAM을 같이 씀 → 사용량 안에 NPU 몫을 주황으로)
        double cur = npuMemCur / 1073741824.0, peak = npuMemPeak / 1073741824.0;
        double tot = ramTotalKb / 1048576.0, avail = ramAvailKb / 1048576.0, used = tot - avail;
        row(c, y, rowH, labW, barW, "RAM", ramTotalKb == 0 ? -1 : (float) (used / tot), Color.rgb(106, 27, 154),
                ramTotalKb == 0 ? "읽을 수 없음" : dark
                        ? String.format(Locale.US, "사용 %.2f / %.2fGB · 남음 %.2fGB", used, tot, avail)
                        : String.format(Locale.US, "사용 %.2fGB (그중 NPU %s) / 전체 %.2fGB · 남음 %.2fGB",
                        used, npuMemCur < 0 ? "?" : String.format(Locale.US, "%.2fGB", cur), tot, avail), txtX);
        if (ramTotalKb > 0 && npuMemCur >= 0) {
            float top = y + rowH * 0.22f, bot = y + rowH * 0.82f;
            fg.setColor(Color.rgb(245, 124, 0));
            c.drawRect(labW, top, labW + barW * (float) Math.min(1, cur / tot), bot, fg);
        }
        y += rowH;
        // RAM 중 NPU 몫: 한 앱이 올릴 수 있는 NB 총량 경험 한계(약 1.8GB) 대비
        row(c, y, rowH, labW, barW, "└ NPU 몫", npuMemCur < 0 ? -1 : (float) (cur / NPU_MEM_LIMIT_GB), Color.rgb(245, 124, 0),
                npuMemCur < 0 ? "읽을 수 없음" : dark
                        ? String.format(Locale.US, "%.2fGB (최고 %.2fGB) · 한계 약 %.2fGB", cur, peak, NPU_MEM_LIMIT_GB)
                        : String.format(Locale.US, "RAM 중 NPU가 잡은 양 %.2fGB (모든 앱 합, 최고 %.2fGB) · 한 앱 NB 한계 약 %.2fGB(실험값)",
                        cur, peak, NPU_MEM_LIMIT_GB), txtX);
    }

    private void row(Canvas c, float y, float h, float labW, float barW, String label, float frac, int color, String s, float txtX) {
        float base = y + h * 0.72f;
        c.drawText(label, 0, base, text);
        float top = y + h * 0.22f, bot = y + h * 0.82f;
        c.drawRect(labW, top, labW + barW, bot, bg);
        if (frac >= 0) {
            fg.setColor(color);
            c.drawRect(labW, top, labW + barW * Math.min(1f, frac), bot, fg);
            if (frac > 1f) c.drawLine(labW + barW - 1, top, labW + barW - 1, bot, mark);
        }
        float room = getWidth() - (getWidth() - 74 * dp) * 0.22f - 8 * dp - txtX;   // 오른쪽 그래프와 안 겹치게
        if (text.measureText(s) > room) {
            int n = text.breakText(s, true, room - text.measureText("…"), null);
            s = s.substring(0, Math.max(0, n)) + "…";
        }
        c.drawText(s, txtX, base, text);
    }

    private void graph(Canvas c, float x, float y, float w, float h, float[] hist, int color) {
        c.drawRect(x, y, x + w, y + h, bg);
        if (filled < 2) return;
        Path p = new Path();
        for (int i = 0; i < filled; i++) {
            int idx = (head - filled + i + N) % N;
            float px = x + w * (N - filled + i) / (N - 1), py = y + h * (1 - hist[idx] / 100f);
            if (i == 0) p.moveTo(px, py); else p.lineTo(px, py);
        }
        line.setColor(color);
        c.drawPath(p, line);
    }
}
