package com.hdclabs.llmchat;

import android.app.Activity;
import android.graphics.Color;
import android.graphics.Typeface;
import android.os.Bundle;
import android.os.Handler;
import android.os.Looper;
import android.text.SpannableStringBuilder;
import android.text.Spanned;
import android.text.style.ForegroundColorSpan;
import android.text.style.StyleSpan;
import android.view.View;
import android.view.ViewGroup;
import android.view.inputmethod.EditorInfo;
import android.widget.AdapterView;
import android.widget.ArrayAdapter;
import android.widget.Button;
import android.widget.EditText;
import android.widget.LinearLayout;
import android.widget.ScrollView;
import android.widget.Spinner;
import android.widget.TextView;

import org.json.JSONObject;

import java.io.BufferedReader;
import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.InputStreamReader;
import java.io.OutputStream;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;

/**
 * T527 NPU 온디바이스 LLM 자유 대화 (토이).
 * 모델 = 보드 폴더(/data/local/tmp/<dir>: NB·host.bin + chat.json + tok.txt).
 * 실행기(libkrunner.so = kanana_runner KCHAT 모드)를 자식 프로세스로 띄우고, stdin에 프롬프트 토큰 id를 보내 "T id" 스트림을 받는다.
 */
public class MainActivity extends Activity {
    static final String[][] MODELS = {   // 표시 이름, 보드 폴더, 추가 환경변수
            {"HCX SEED 0.5B 원본", "/data/local/tmp/hcxorig_pf4", ""},
            {"HCX SEED 0.5B + 파인튜닝 v4", "/data/local/tmp/hcx_pf4", ""},
            {"HCX SEED 0.5B + 파인튜닝 v6b (상식 보존)", "/data/local/tmp/hcx6b_pf4", ""},
            {"Qwen2.5-0.5B 원본", "/data/local/tmp/qwen25_pf4", "KMASKCLIP=1"},
            {"Qwen2.5-0.5B + 파인튜닝 v4", "/data/local/tmp/qwen25sft_pf4", "KMASKCLIP=1"},
            {"Kanana-2-o 1.3B 원본", "/data/local/tmp/kanana_pf4_nosys", ""},
            {"Kanana-2-o 1.3B + 시스템 프롬프트 v2", "/data/local/tmp/kanana_pf4_sys2", ""},
    };
    static final int MAX_NEW = 64;

    private final Handler ui = new Handler(Looper.getMainLooper());
    private TextView chat, status;
    private Spinner spinner;
    private Button unloadBtn;
    private android.widget.CheckBox memBox, numBox;
    private ScrollView scroll;
    private EditText input;
    private Button send;
    private final SpannableStringBuilder log = new SpannableStringBuilder();

    private volatile Process proc;
    private volatile OutputStream procIn;
    private BpeTokenizer tok;
    private JSONObject tpl;
    private int ctx = 128, tRows = 4;
    private volatile boolean ready = false, busy = false;
    private final List<String[]> history = new ArrayList<>();   // {user, assistant}
    private int curModel = -1;

    // 스트리밍 디코드 상태
    private final ByteArrayOutputStream ansBytes = new ByteArrayOutputStream();
    private int ansStart;
    private String pendingUser;

    @Override
    protected void onCreate(Bundle b) {
        super.onCreate(b);
        LinearLayout root = new LinearLayout(this);
        root.setOrientation(LinearLayout.VERTICAL);
        root.setPadding(24, 24, 24, 24);

        LinearLayout top = new LinearLayout(this);
        Spinner sp = new Spinner(this); spinner = sp;
        String[] names = new String[MODELS.length];
        for (int i = 0; i < MODELS.length; i++) names[i] = MODELS[i][0] + (new File(MODELS[i][1], "chat.json").exists() ? "" : " (없음)");
        sp.setAdapter(new ArrayAdapter<>(this, android.R.layout.simple_spinner_dropdown_item, names));
        top.addView(sp, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1));
        Button reset = new Button(this);
        reset.setText("새 대화");
        reset.setOnClickListener(v -> { history.clear(); appendLine("— 새 대화 —", Color.GRAY, false); });
        top.addView(reset);
        unloadBtn = new Button(this);
        unloadBtn.setText("모델 내리기");
        unloadBtn.setOnClickListener(v -> {
            if (curModel < 0) {                       // 내려 둔 상태 → 스피너에 보이는 모델을 다시 올림
                loadModel(spinner.getSelectedItemPosition());
                return;
            }
            String name = MODELS[curModel][0];
            ready = false; busy = false;
            curModel = -1;
            loadSeq++;                                // 진행 중인 로드는 취소
            send.setEnabled(false);
            unloadBtn.setText("모델 올리기");
            setStatus(name + " 내리는 중…");
            loader.execute(() -> {
                stopProcBlocking();
                setStatus("모델 내림 · NPU 비어 있음 (다시 쓰려면 '모델 올리기' 또는 모델 선택)");
                appendLine("[" + name + "] 내림", Color.GRAY, false);
            });
        });
        top.addView(unloadBtn);
        root.addView(top);
        LinearLayout opts = new LinearLayout(this);
        memBox = new android.widget.CheckBox(this); memBox.setText("이전 대화 기억 (문맥 128토큰, 파인튜닝은 한 턴만 학습)"); memBox.setChecked(false);
        numBox = new android.widget.CheckBox(this); numBox.setText("숫자 복원 (발화 숫자로 되돌림)"); numBox.setChecked(true);
        opts.addView(memBox); opts.addView(numBox);
        root.addView(opts);

        status = new TextView(this);
        status.setTextSize(13);
        status.setTextColor(Color.DKGRAY);
        root.addView(status);
        root.addView(new SysMonitorView(this));   // CPU · NPU · RAM 실시간

        scroll = new ScrollView(this);
        chat = new TextView(this);
        chat.setTextSize(17);
        chat.setTextIsSelectable(false);   // 선택 가능하면 setText 때 커서(맨 앞) 위치로 스크롤이 튀어 올라감
        scroll.addView(chat);
        // 맨 아래에 붙어 있을 때만 자동으로 따라 내려감 (사용자가 위로 올려 보면 그대로 둠)
        scroll.setOnScrollChangeListener((v1, x1, y, ox, oy) -> stick = y + scroll.getHeight() >= chat.getHeight() - 60);
        chat.addOnLayoutChangeListener((v1, l1, t1, r1, b1, ol, ot, or1, ob) -> toBottom());
        scroll.addOnLayoutChangeListener((v1, l1, t1, r1, b1, ol, ot, or1, ob) -> toBottom());
        root.addView(scroll, new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, 0, 1));

        LinearLayout bottom = new LinearLayout(this);
        input = new EditText(this);
        input.setHint("메시지 입력");
        input.setSingleLine(true);
        input.setImeOptions(EditorInfo.IME_ACTION_SEND);
        input.setOnEditorActionListener((v, id, e) -> { onSend(); return true; });
        bottom.addView(input, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1));
        send = new Button(this);
        send.setText("보내기");
        send.setOnClickListener(v -> onSend());
        bottom.addView(send);
        root.addView(bottom);
        setContentView(root);

        sp.setOnItemSelectedListener(new AdapterView.OnItemSelectedListener() {
            @Override public void onItemSelected(AdapterView<?> p, View v, int pos, long id) { if (pos != curModel) loadModel(pos); }
            @Override public void onNothingSelected(AdapterView<?> p) { }
        });
        takeIntent(getIntent());
    }

    // 시험용: am start -n com.hdclabs.llmchat/.MainActivity --ei model 0 --es q "질문|질문2"  (준비되면 차례로 자동 전송)
    private final java.util.ArrayDeque<String> autoQ = new java.util.ArrayDeque<>();

    @Override
    protected void onNewIntent(android.content.Intent it) {
        super.onNewIntent(it);
        takeIntent(it);
    }

    private void takeIntent(android.content.Intent it) {
        String q = it.getStringExtra("q");
        if (q != null) for (String x : q.split("\\|")) if (!x.trim().isEmpty()) autoQ.add(x.trim());
        int m = it.getIntExtra("model", -1);
        if (m >= 0 && m < MODELS.length && m != curModel) ui.post(() -> spinner.setSelection(m));
        ui.postDelayed(this::pumpAuto, 300);
    }

    private void pumpAuto() {
        if (!autoQ.isEmpty() && ready && !busy) { input.setText(autoQ.poll()); onSend(); }
        if (!autoQ.isEmpty()) ui.postDelayed(this::pumpAuto, 500);
    }

    private void setStatus(String s) { ui.post(() -> status.setText(s)); }

    private volatile boolean stick = true;

    private void toBottom() {
        if (!stick) return;
        scroll.post(() -> scroll.scrollTo(0, Math.max(0, chat.getHeight() - scroll.getHeight())));
    }

    private void appendLine(String s, int color, boolean bold) {
        ui.post(() -> {
            int a = log.length();
            log.append(s).append("\n");
            log.setSpan(new ForegroundColorSpan(color), a, log.length(), Spanned.SPAN_EXCLUSIVE_EXCLUSIVE);
            if (bold) log.setSpan(new StyleSpan(Typeface.BOLD), a, log.length(), Spanned.SPAN_EXCLUSIVE_EXCLUSIVE);
            chat.setText(log);
            toBottom();
        });
    }

    /** 모델 로드·정지는 이 스레드 하나에서 차례로 (겹쳐 뜨는 실행기 방지) */
    private final java.util.concurrent.ExecutorService loader = java.util.concurrent.Executors.newSingleThreadExecutor();
    private volatile int loadSeq = 0;   // 가장 최근 선택 번호: 이전 선택의 로드는 시작 전에 버림

    /** 실행기를 끝내고 프로세스가 실제로 사라질 때까지 기다린다 (NPU 메모리 해제 대기). loader 스레드에서만 부름 */
    private void stopProcBlocking() {
        ready = false;
        Process p = proc;
        proc = null;
        procIn = null;
        if (p == null) return;
        try {
            p.destroy();                                                   // SIGTERM
            if (!p.waitFor(3, java.util.concurrent.TimeUnit.SECONDS)) {
                p.destroyForcibly();                                       // SIGKILL
                p.waitFor(3, java.util.concurrent.TimeUnit.SECONDS);
            }
            Thread.sleep(300);                                             // 드라이버가 NPU 메모리를 돌려줄 여유
        } catch (InterruptedException ignored) { }
    }

    private void loadModel(int idx) {
        ready = false;
        busy = false;          // 생성 중에 바꿔도 다음 모델에서 보내기가 막히지 않게
        curModel = idx;
        if (unloadBtn != null) unloadBtn.setText("모델 내리기");
        history.clear();
        final int seq = ++loadSeq;
        String[] m = MODELS[idx];
        for (String need : new String[]{"chat.json", "tok.txt", "host.bin", "blocks.txt"}) {
            if (!new File(m[1], need).exists()) {
                setStatus(m[0] + " — 아직 보드에 없음 (" + m[1] + "/" + need + ")");
                appendLine("[" + m[0] + "] 이 모델은 아직 보드에 올라가 있지 않습니다. 다른 모델을 골라 주세요.", Color.rgb(180, 90, 0), false);
                send.setEnabled(false);
                loader.execute(this::stopProcBlocking);
                return;
            }
        }
        setStatus(m[0] + " 로딩 중…");
        send.setEnabled(false);
        loader.execute(() -> {
            stopProcBlocking();
            if (seq != loadSeq) return;   // 그 사이 다른 모델을 골랐음
            try {
                long t0 = System.currentTimeMillis();
                File dir = new File(m[1]);
                tpl = new JSONObject(new String(java.nio.file.Files.readAllBytes(new File(dir, "chat.json").toPath()), StandardCharsets.UTF_8));
                tok = new BpeTokenizer(new File(dir, "tok.txt").getPath());
                long t1 = System.currentTimeMillis();
                String lib = getApplicationInfo().nativeLibraryDir;
                ProcessBuilder pb = new ProcessBuilder(lib + "/libkrunner.so", dir.getPath(), dir.getPath() + "/prompts_leel.bin",
                        new File(getCacheDir(), "out.txt").getPath(), "0", String.valueOf(MAX_NEW));
                Map<String, String> env = pb.environment();
                env.put("LD_LIBRARY_PATH", lib + ":/vendor/lib64:/system/lib64");
                env.put("KCHAT", "1");
                for (String kv : m[2].split(" ")) if (kv.contains("=")) env.put(kv.split("=")[0], kv.split("=")[1]);
                pb.redirectErrorStream(true);
                if (seq != loadSeq) return;
                Process my = pb.start();
                procIn = my.getOutputStream();
                proc = my;
                new Thread(() -> readLoop(my, m[0], t0, t1)).start();
            } catch (Exception e) {
                setStatus("로드 실패: " + e);
                appendLine("[오류] " + e, Color.RED, false);
            }
        });
    }

    private void readLoop(Process p, String name, long t0, long t1) {
        try (BufferedReader r = new BufferedReader(new InputStreamReader(p.getInputStream(), StandardCharsets.UTF_8))) {
            String line;
            while ((line = r.readLine()) != null) {
                if (p != proc) return;
                if (line.startsWith("READY")) {
                    for (String kv : line.split(" ")) {
                        if (kv.startsWith("CTX=")) ctx = Integer.parseInt(kv.substring(4));
                        if (kv.startsWith("T=")) tRows = Integer.parseInt(kv.substring(2));
                    }
                    ready = true;
                    long t2 = System.currentTimeMillis();
                    setStatus(name + " 준비됨 · 토크나이저 " + (t1 - t0) + "ms, NB 로드 " + (t2 - t1) + "ms · 문맥 " + ctx + "토큰");
                    ui.post(() -> send.setEnabled(true));
                    appendLine("[" + name + "] 준비됨", Color.GRAY, false);
                } else if (line.startsWith("T ")) {
                    int id = Integer.parseInt(line.substring(2).trim());
                    if (tFirst == 0) tFirst = System.currentTimeMillis();
                    if (!tok.isSpecial(id)) {
                        byte[] bb = tok.bytesOf(id);
                        ansBytes.write(bb, 0, bb.length);
                        String s = utf8Prefix(ansBytes.toByteArray());
                        ui.post(() -> {
                            log.replace(ansStart, log.length(), "AI: " + s + "\n");
                            chat.setText(log);
                            toBottom();
                        });
                    }
                } else if (line.startsWith("E ")) {
                    String[] f = line.split(" ");   // E ngen sec passes accepted nprompt prompt_sec
                    int ngen = Integer.parseInt(f[1]);
                    double sec = Double.parseDouble(f[2]), psec = Double.parseDouble(f[6]);
                    String ans = new String(ansBytes.toByteArray(), StandardCharsets.UTF_8).trim();
                    String fixed = numBox.isChecked() ? numFix(pendingUser, ans) : ans;
                    if (!fixed.equals(ans)) {
                        final String fx = fixed;
                        ui.post(() -> { log.replace(ansStart, log.length(), "AI: " + fx + "\n"); chat.setText(log); });
                        appendLine("  (숫자 복원: 모델 원문 \"" + ans + "\")", Color.rgb(150, 100, 0), false);
                    }
                    history.add(new String[]{pendingUser, fixed});
                    long tEnd = System.currentTimeMillis();
                    double ttft = (tFirst - tWrite + tokMs) / 1000.0, tot = (tEnd - tWrite + tokMs) / 1000.0;
                    double tps = ngen > 1 ? (ngen - 1) / Math.max(1e-3, tot - ttft) : 0;
                    appendLine(String.format("  TTFT %.2f초 · %.2f TPS · 총 %.2f초", ttft, tps, tot), Color.rgb(0, 110, 60), true);
                    appendLine(String.format("    입력 %s토큰 · 답 %d토큰 · 전체 기준 %.2f TPS · NPU %s회", f[5], ngen, ngen / tot, f[3]), Color.GRAY, false);
                    busy = false;
                    ui.post(() -> send.setEnabled(true));
                } else if (line.startsWith("X ")) {
                    appendLine("[실행기] " + line + " — 대화가 문맥 길이를 넘었습니다. '새 대화'를 눌러 주세요.", Color.RED, false);
                    busy = false;
                    ui.post(() -> send.setEnabled(true));
                } else {
                    appendLine("[실행기] " + line, Color.GRAY, false);
                }
            }
            if (p == proc) {
                int code = p.waitFor();
                appendLine("[실행기 종료] 코드 " + code, Color.RED, true);
                if (code == 139 || code == 134)
                    appendLine("  → 실행기가 메모리 오류로 죽었습니다. 보통 다른 프로그램(adb 측정 등)이 NPU 메모리를 쓰고 있을 때 생깁니다. 잠시 후 모델을 다시 골라 주세요.", Color.rgb(180, 90, 0), false);
                setStatus("실행기 종료 (코드 " + code + ")");
            }
        } catch (Exception e) {
            if (p == proc) appendLine("[오류] " + e, Color.RED, false);
        }
    }

    /** M6 num_fix.py와 같은 규칙: 답 숫자 개수 == 발화 숫자 개수면 발화 숫자로 순서대로 바꾼다 (000 이상 익명 번호 제외) */
    static String numFix(String utt, String ans) {
        java.util.regex.Pattern N = java.util.regex.Pattern.compile("\\d+");
        List<String> u = new ArrayList<>(), a = new ArrayList<>();
        java.util.regex.Matcher m = N.matcher(utt); while (m.find()) u.add(m.group());
        m = N.matcher(ans); while (m.find()) a.add(m.group());
        if (u.isEmpty() || u.size() != a.size() || u.equals(a) || utt.matches("(?s).*0{3,}.*")) return ans;
        StringBuffer sb = new StringBuffer(); m = N.matcher(ans); int i = 0;
        while (m.find()) m.appendReplacement(sb, u.get(i++));
        m.appendTail(sb);
        return sb.toString();
    }

    /** 끝에 잘린 UTF-8 바이트는 빼고 문자열로 */
    private static String utf8Prefix(byte[] b) {
        int n = b.length, i = n - 1, k = 0;
        while (i >= 0 && k < 4 && (b[i] & 0xC0) == 0x80) { i--; k++; }
        if (i >= 0) {
            int lead = b[i] & 0xff, need = lead >= 0xF0 ? 4 : lead >= 0xE0 ? 3 : lead >= 0xC0 ? 2 : 1;
            if (n - i < need) n = i;
        }
        return new String(b, 0, n, StandardCharsets.UTF_8);
    }

    private String buildPrompt(String user, List<String[]> hist) throws Exception {
        String up = tpl.getString("user_pre"), post = tpl.getString("user_post");
        String hpost = tpl.optString("hist_user_post", post), end = tpl.getString("asst_end");
        StringBuilder s = new StringBuilder(tpl.getString("head"));
        for (String[] h : hist) s.append(up).append(h[0]).append(hpost).append(h[1]).append(end);
        s.append(up).append(user).append(post);
        return s.toString();
    }

    private volatile long tWrite, tFirst, tokMs;   // 응답 지표: 보낸 시각, 첫 토큰 시각, 토크나이저 시간

    private void onSend() {
        String u = input.getText().toString().trim();
        if (u.isEmpty() || !ready || busy) return;
        input.setText("");
        busy = true;
        send.setEnabled(false);
        new Thread(() -> {
            try {
                long tk0 = System.currentTimeMillis();
                // 문맥(ctx)에 맞을 때까지 오래된 대화부터 버린다: 프롬프트 + 4토큰 여유 2번 + 최소 24토큰 답
                List<String[]> h = memBox.isChecked() ? new ArrayList<>(history) : new ArrayList<>();
                List<Integer> ids;
                while (true) {
                    ids = tok.encode(buildPrompt(u, h));
                    if (ids.size() + 2 * tRows + 24 < ctx || h.isEmpty()) break;
                    h.remove(0);
                }
                int dropped = memBox.isChecked() ? history.size() - h.size() : 0;
                if (dropped > 0) { history.subList(0, dropped).clear(); appendLine("(문맥 " + ctx + "토큰 제한으로 이전 대화 " + dropped + "턴 생략)", Color.GRAY, false); }
                tokMs = System.currentTimeMillis() - tk0;
                pendingUser = u;
                appendLine("나: " + u, Color.rgb(20, 60, 160), true);
                ui.post(() -> { ansBytes.reset(); ansStart = log.length(); log.append("AI: …\n"); chat.setText(log); });
                StringBuilder line = new StringBuilder();
                for (int x : ids) line.append(x).append(' ');
                line.append('\n');
                Thread.sleep(30);   // ansStart 설정 후 스트림 시작
                tFirst = 0; tWrite = System.currentTimeMillis();
                OutputStream out = procIn;
                if (out == null || !ready) throw new java.io.IOException("모델이 바뀌는 중입니다. 준비된 뒤 다시 보내 주세요.");
                out.write(line.toString().getBytes(StandardCharsets.UTF_8));
                out.flush();
            } catch (Exception e) {
                appendLine("[오류] " + e, Color.RED, false);
                busy = false;
                ui.post(() -> send.setEnabled(true));
            }
        }).start();
    }

    @Override
    protected void onDestroy() {
        loadSeq++;
        Process p = proc; proc = null;
        if (p != null) p.destroyForcibly();
        loader.shutdownNow();
        super.onDestroy();
    }
}
