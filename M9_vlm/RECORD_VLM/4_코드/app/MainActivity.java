package com.hdclabs.llmchat;

import android.app.Activity;
import android.content.Intent;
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
    static final String[][] MODELS = {   // 표시 이름, 보드 폴더, 추가 환경변수 (KCPU=1 → CPU 실행기 libcpuchat.so = llama.cpp)
            {"HCX SEED 0.5B NPU · uint8/int16", "/data/local/tmp/hcxorig_pf4", ""},
            {"HCX SEED 0.5B CPU · 8비트(Q8_0)", "/data/local/tmp/hcxorig_cpu", "KCPU=1 KEOS=100257,100273,100275"},
            {"Kanana-2-o 1.3B CPU · 8비트(Q8_0)", "/data/local/tmp/kanana_cpu", "KCPU=1 KEOS=128010 VLM=1"},
    };
    /** 사진 질문 가능: VLM=1 이고 모델 폴더에 이미지 인코더(vis_q8.onnx)가 있음 */
    /** 이미지 인코더: vis.gguf 가 있으면 LLM 실행기 안에서 ggml 로 (프로세스 하나), 없으면 예전 방식 vis_q8.onnx + libvisenc.so(onnxruntime) */
    /** 실행기 READY 의 VIS=1: model.gguf 안에 이미지 인코더가 같이 든 단일 GGUF (또는 vis.gguf) → 실행기 안에서 계산 */
    private volatile boolean runnerVis = false;
    boolean visGguf(int i) { return (i == curModel && runnerVis) || new File(MODELS[i][1], "vis.gguf").exists(); }
    boolean isVlm(int i) { return i >= 0 && i < MODELS.length && MODELS[i][2].contains("VLM=1") && (visGguf(i) || new File(MODELS[i][1], "vis_q8.onnx").exists() && new File(MODELS[i][1], "libonnxruntime.so").exists()); }
    static final int N_PHOTO = 3;                 // assets/vlm/home<k>.jpg (화면) · home<k>_224.png (인코더 입력, PC에서 bicubic 224로 줄인 것)
    static final String IMG_SUFFIX = " 존댓말로 짧게 답해 주세요.";   // 사진 질문 뒤 지시문 (PC·월패드 시험과 같은 형식)
    static boolean isCpu(int i) { return i >= 0 && i < MODELS.length && MODELS[i][2].contains("KCPU=1"); }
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
    private DemoView demo;            // 월패드 데모 화면 (원더 스타일)
    static final String VOICE = "com.hdclabs.ondevice.voice";

    private volatile Process proc;
    private volatile OutputStream procIn;
    private BpeTokenizer tok;
    private JSONObject tpl;
    private int ctx = 128, tRows = 4;
    private volatile boolean ready = false, busy = false;
    private final List<String[]> history = new ArrayList<>();   // {user, assistant}
    private int curModel = -1;
    private volatile int curPhoto = -1;          // 지금 대화에 쓰는 사진 (-1 = 없음)
    private volatile boolean photoBusy = false;
    private final Object imgLock = new Object();
    private volatile String imgReply;             // 실행기의 "IMG ok n" / "X imgfail"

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
        Button back = new Button(this);
        back.setText("데모 화면");
        back.setOnClickListener(v -> demo.setVisibility(View.VISIBLE));
        top.addView(back);
        Button reset = new Button(this);
        reset.setText("새 대화");
        reset.setOnClickListener(v -> { history.clear(); curPhoto = -1; demo.setPhotoMode(false, isVlm(curModel)); demo.clearConversation(); appendLine("— 새 대화 —", Color.GRAY, false); });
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
        root.setBackgroundColor(Color.WHITE);
        android.widget.FrameLayout frame = new android.widget.FrameLayout(this);
        frame.addView(root);
        demo = new DemoView(this, new DemoView.Listener() {
            @Override public void onTextInput(String t) { autoQ.add(t); pumpAuto(); }
            @Override public void onMicTap() { stopGen("마이크 버튼으로 끊음"); voiceBroadcast("START_AI_WAKEUP"); }
            @Override public void onSettings() { showModelPicker(); }
            @Override public void onDebug() { demo.setVisibility(View.GONE); }
            @Override public void onPhoto() { showPhotoPicker(); }
        });
        frame.addView(demo);
        setContentView(frame);
        getWindow().addFlags(android.view.WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        getWindow().getDecorView().setSystemUiVisibility(View.SYSTEM_UI_FLAG_IMMERSIVE_STICKY
                | View.SYSTEM_UI_FLAG_FULLSCREEN | View.SYSTEM_UI_FLAG_HIDE_NAVIGATION | View.SYSTEM_UI_FLAG_LAYOUT_STABLE);
        // 음성 앱은 모델 로드가 끝난 뒤 startVoice() 로 켠다 (loadModel 참고)
        startLogWatcher();

        int saved = prefs().getInt("model", 0);   // 마지막으로 고른 모델 (재부팅 후에도 그 모델로)
        if (saved > 0 && saved < MODELS.length && new File(MODELS[saved][1], "chat.json").exists()) sp.setSelection(saved, false);
        sp.setOnItemSelectedListener(new AdapterView.OnItemSelectedListener() {
            @Override public void onItemSelected(AdapterView<?> p, View v, int pos, long id) { if (pos != curModel) loadModel(pos); }
            @Override public void onNothingSelected(AdapterView<?> p) { }
        });
        ui.postDelayed(() -> { if (curModel < 0) loadModel(spinner.getSelectedItemPosition()); }, 800);   // setSelection(…, false) 뒤엔 첫 선택 콜백이 안 올 수 있음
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
        if (!autoQ.isEmpty() && ready && !busy && !photoBusy) { input.setText(autoQ.poll()); onSend(); }
        if (!autoQ.isEmpty()) ui.postDelayed(this::pumpAuto, 500);
    }

    /** 월패드에 올라간 모델(chat.json 있는 폴더)만 골라 선택 창 */
    private void showModelPicker() {
        List<Integer> ids = new ArrayList<>();
        for (int i = 0; i < MODELS.length; i++) if (new File(MODELS[i][1], "chat.json").exists()) ids.add(i);
        String[] names = new String[ids.size()]; int[] idx = new int[ids.size()];
        for (int i = 0; i < idx.length; i++) { idx[i] = ids.get(i); names[i] = MODELS[idx[i]][0].split(" · ")[0]; }   // 양자화 방식은 창 설명줄에
        demo.showPicker(names, idx, curModel, id -> ui.post(() -> spinner.setSelection(id)));
    }

    private android.graphics.Bitmap asset(String name) {
        try (java.io.InputStream in = getAssets().open("vlm/" + name)) {
            android.graphics.BitmapFactory.Options o = new android.graphics.BitmapFactory.Options();
            o.inScaled = false; o.inPreferredConfig = android.graphics.Bitmap.Config.ARGB_8888; o.inPremultiplied = false;
            return android.graphics.BitmapFactory.decodeStream(in, null, o);
        } catch (Exception e) { return null; }
    }

    private void showPhotoPicker() {
        if (!isVlm(curModel)) { demo.toast(curModel >= 0 && MODELS[curModel][2].contains("VLM=1") ? "이 모델 파일에는 이미지 인코더가 없어요 (모델 불러오는 중이면 잠시 뒤에)" : "사진 질문은 Kanana 모델에서만 돼요 (위 칩에서 바꿔요)"); return; }
        if (!ready || busy || photoBusy) { demo.toast("답하는 중이에요. 끝난 뒤 사진을 골라 주세요"); return; }
        android.graphics.Bitmap[] th = new android.graphics.Bitmap[N_PHOTO];
        for (int k = 0; k < N_PHOTO; k++) th[k] = asset("home" + (k + 1) + ".jpg");
        demo.showPhotoPicker(th, curPhoto, k -> { if (k < 0) clearPhoto(true); else pickPhoto(k); });
    }

    private void clearPhoto(boolean say) {
        curPhoto = -1;
        history.clear();
        demo.setPhotoMode(false, isVlm(curModel));
        if (say) { demo.clearConversation(); appendLine("— 사진 없이 대화 —", Color.GRAY, false); }
    }

    /** 사진 k: 224px 그림 → pixel_values(196x1536, Qwen2-VL 패치 순서) → 이미지 인코더(libvisenc.so, CPU) → 임베딩 → 실행기에 "I 파일" */
    private void pickPhoto(int k) {
        photoBusy = true;
        send.setEnabled(false);
        android.graphics.Bitmap show = asset("home" + (k + 1) + ".jpg");
        demo.clearConversation();
        history.clear();
        demo.addImage(show, "사진을 보고 있어요… (이미지 인코더 · CPU)");
        appendLine("[사진] home" + (k + 1) + ".jpg", Color.rgb(20, 60, 160), true);
        new Thread(() -> {
            try {
                long t0 = System.currentTimeMillis();
                android.graphics.Bitmap bm = asset("home" + (k + 1) + "_224.png");
                if (bm == null || bm.getWidth() != 224 || bm.getHeight() != 224) throw new Exception("224 그림 없음");
                int[] px = new int[224 * 224];
                bm.getPixels(px, 0, 224, 0, 0, 224, 224);
                java.nio.ByteBuffer bb = java.nio.ByteBuffer.allocate(196 * 1536 * 4).order(java.nio.ByteOrder.LITTLE_ENDIAN);
                java.nio.FloatBuffer fb = bb.asFloatBuffer();
                // 행 = (bh, bw, mh, mw) 7x7x2x2, 열 = (채널 3, 시간 2(같은 그림 복제), py 16, px 16), 값 = (x/255 - 0.5)/0.5
                for (int bh = 0; bh < 7; bh++) for (int bw = 0; bw < 7; bw++) for (int mh = 0; mh < 2; mh++) for (int mw = 0; mw < 2; mw++)
                    for (int ch = 0; ch < 3; ch++) for (int t = 0; t < 2; t++) for (int py = 0; py < 16; py++) for (int q = 0; q < 16; q++) {
                        int y = (bh * 2 + mh) * 16 + py, x = (bw * 2 + mw) * 16 + q, c = px[y * 224 + x];
                        int v = ch == 0 ? (c >> 16) & 255 : ch == 1 ? (c >> 8) & 255 : c & 255;
                        fb.put(v / 127.5f - 1f);
                    }
                File pv = new File(getCacheDir(), "pv.f32"), emb = new File(getCacheDir(), "emb_home" + (k + 1) + ".f32");
                java.nio.file.Files.write(pv.toPath(), bb.array());
                long t1 = System.currentTimeMillis();
                if (visGguf(curModel)) {   // LLM 실행기 안에서 이미지 인코더 (vis.gguf, ggml) → 바로 등록
                    imgReply = null;
                    OutputStream o = procIn;
                    if (o == null || !ready) throw new Exception("모델이 준비되지 않았어요");
                    o.write(("V " + pv.getPath() + "\n").getBytes(StandardCharsets.UTF_8)); o.flush();
                    synchronized (imgLock) { long until = System.currentTimeMillis() + 30000; while (imgReply == null && System.currentTimeMillis() < until) imgLock.wait(200); }
                    if (imgReply == null || !imgReply.startsWith("IMG ok")) throw new Exception("이미지 인코더 실패: " + imgReply);
                    long t2 = System.currentTimeMillis();
                    curPhoto = k;
                    String[] f = imgReply.split(" ");   // IMG ok <rows> load <s> run <s>
                    String meta = String.format("사진을 봤어요 · 이미지 인코더 %.1f초 (CPU int8 GGUF", (t2 - t1) / 1000.0);
                    if (f.length >= 7) meta += ", 불러오기 " + f[4] + "초 · 계산 " + f[6] + "초";
                    meta += String.format(") · 전처리 %.1f초", (t1 - t0) / 1000.0);
                    demo.setImageMeta(meta);
                    demo.setPhotoMode(true, true);
                    appendLine("  " + meta + " · " + imgReply, Color.rgb(0, 110, 60), false);
                    return;
                }
                String lib = getApplicationInfo().nativeLibraryDir;
                ProcessBuilder pb = new ProcessBuilder(lib + "/libvisenc.so", MODELS[curModel][1] + "/vis_q8.onnx", pv.getPath(), emb.getPath(), "4");
                pb.environment().put("LD_LIBRARY_PATH", lib + ":" + MODELS[curModel][1] + ":/system/lib64");   // libonnxruntime.so(1.32, 36MB)는 APK 대신 모델 폴더에 둠
                pb.redirectErrorStream(true);
                emb.delete();
                Process vp = pb.start();
                String out = new String(readAll(vp.getInputStream()), StandardCharsets.UTF_8).trim();
                int code = vp.waitFor();
                long t2 = System.currentTimeMillis();
                if (code != 0 || !emb.exists()) throw new Exception("이미지 인코더 실패 (코드 " + code + ") " + out);
                // 실행기에 임베딩 등록
                imgReply = null;
                OutputStream o = procIn;
                if (o == null || !ready) throw new Exception("모델이 준비되지 않았어요");
                o.write(("I " + emb.getPath() + "\n").getBytes(StandardCharsets.UTF_8)); o.flush();
                synchronized (imgLock) { long until = System.currentTimeMillis() + 5000; while (imgReply == null && System.currentTimeMillis() < until) imgLock.wait(200); }
                if (imgReply == null || !imgReply.startsWith("IMG ok")) throw new Exception("실행기 응답: " + imgReply);
                curPhoto = k;
                String[] f = out.split(" ");   // VIS load <s> run <s> rows <n>
                String meta = String.format("사진을 봤어요 · 이미지 인코더 %.1f초 (CPU int8, 불러오기 포함) · 전처리 %.1f초", (t2 - t1) / 1000.0, (t1 - t0) / 1000.0);
                if (f.length >= 5) meta += " · 계산 " + f[4] + "초";
                demo.setImageMeta(meta);
                demo.setPhotoMode(true, true);
                appendLine("  " + meta + " · " + out, Color.rgb(0, 110, 60), false);
            } catch (Exception e) {
                curPhoto = -1;
                demo.setImageMeta("사진을 읽지 못했어요: " + e.getMessage());
                demo.setPhotoMode(false, isVlm(curModel));
                appendLine("[사진 오류] " + e, Color.RED, false);
            } finally {
                photoBusy = false;
                ui.post(() -> send.setEnabled(ready && !busy));
                ui.post(this::pumpAuto);
            }
        }, "photo").start();
    }

    private static byte[] readAll(java.io.InputStream in) throws java.io.IOException {
        java.io.ByteArrayOutputStream b = new java.io.ByteArrayOutputStream(); byte[] buf = new byte[4096]; int n;
        while ((n = in.read(buf)) > 0) b.write(buf, 0, n);
        return b.toByteArray();
    }

    static final long ANSWER_LIMIT_MS = 30000, ANSWER_LIMIT_IMG_MS = 45000;   // 사진 질문은 입력이 길어(이미지 49토큰) TTFT 약 8초   // 답은 보낸 뒤 30초까지만 (Kanana 64토큰이면 약 55초라)
    private volatile int runnerPid = -1, genId = 0;
    private volatile String stopNote;

    /** 생성 중이면 실행기에 SIGUSR1 → 지금 토큰까지만 내고 끝냄 (모델은 그대로) */
    private void stopGen(String why) {
        if (!busy || runnerPid <= 0 || stopNote != null) return;
        stopNote = why;
        android.os.Process.sendSignal(runnerPid, 10);   // SIGUSR1
    }

    private void setStatus(String s) { ui.post(() -> status.setText(s)); }

    /** 음성 앱(웨이크워드·STT) 켜기 — wallpadux 대신 우리가 켠다. 필러/실패 멘트는 끔 (띵·화면으로 대신) */
    private void startVoice() {
        voiceBroadcast("START_AI_SERVICE");
        Intent mute = new Intent(VOICE + ".action.SET_MENT_VOLUME").setPackage(VOICE);
        mute.putExtra("level", 0); mute.putExtra("reason", "llmchat");
        ui.postDelayed(() -> sendBroadcast(mute), 3000);
    }

    private void voiceBroadcast(String act) {
        Intent it = new Intent(VOICE + ".action." + act).setPackage(VOICE);
        it.putExtra("reason", "llmchat");
        sendBroadcast(it);
    }

    @Override
    public void onBackPressed() { if (demo.getVisibility() != View.VISIBLE) demo.setVisibility(View.VISIBLE); }   // 홈 앱: 뒤로 가기로 나가지 않음

    /** 음성 이벤트 수신: 부팅 서비스(llmdemo_boot.sh, root)가 음성 앱 로그를 읽어 127.0.0.1:7788 로 한 줄씩 보낸다.
     *  (앱이 logcat 을 직접 읽으면 안드로이드 13 '로그 접근 허용' 창이 매번 뜬다)
     *  WAKE / PROC / NOSPEECH / STT <logcat 줄> */
    private void startLogWatcher() {
        new Thread(() -> {
            java.net.ServerSocket ss = null;
            while (!isDestroyed()) {
                try {
                    if (ss == null) { ss = new java.net.ServerSocket(); ss.setReuseAddress(true);
                        ss.bind(new java.net.InetSocketAddress("127.0.0.1", 7788)); }
                    try (java.net.Socket so = ss.accept();
                         BufferedReader r = new BufferedReader(new InputStreamReader(so.getInputStream(), StandardCharsets.UTF_8))) {
                        so.setSoTimeout(2000);
                        String l;
                        while ((l = r.readLine()) != null) onVoiceEvent(l);
                    }
                } catch (Exception e) {
                    try { Thread.sleep(1000); } catch (InterruptedException ie) { return; }
                }
            }
        }, "voice-events").start();
    }

    private void onVoiceEvent(String l) {
        if (l.startsWith("WAKE")) { stopGen("하이원더로 끊음"); demo.onWake(); }
        else if (l.startsWith("PROC")) demo.onProcessing();
        else if (l.startsWith("NOSPEECH")) demo.onNoSpeech("잘 듣지 못했어요. 다시 불러 주세요.");
        else if (l.startsWith("STT ")) {
            int a = l.indexOf("STT: [") + 6, b = l.lastIndexOf("] (");
            String t = a >= 6 && b > a ? l.substring(a, b).trim().replaceAll("\\s+", " ") : "";
            if (t.replace(" ", "").matches("(하이)?원더[야요]?")) { demo.onNoSpeech("네, 말씀해 주세요. 다시 “하이 원더”라고 불러 주세요."); return; }
            if (t.isEmpty() || t.equals("(인식 없음)")) { demo.onNoSpeech("잘 듣지 못했어요. 다시 불러 주세요."); return; }
            demo.hideOverlay();
            // 음성 앱이 서버 위임하며 트는 대기 음악(clip_18, 8초) 끄기 — 재생 시작 시점이 조금 늦어 여러 번 보냄
            for (int ms : new int[]{300, 700, 1200, 2000, 3500}) ui.postDelayed(() -> voiceBroadcast("STOP_AI_VOICE"), ms);
            ui.post(() -> { autoQ.add(t); pumpAuto(); });
        }
    }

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

    private android.content.SharedPreferences prefs() { return getSharedPreferences("demo", MODE_PRIVATE); }

    /** 부팅 서비스(llmdemo_boot.sh, root)에 재부팅 요청 */
    private void requestReboot() {
        new Thread(() -> {
            try (java.net.Socket so = new java.net.Socket("127.0.0.1", 7789)) {
                so.getOutputStream().write("REBOOT\n".getBytes());
            } catch (Exception e) { appendLine("[재부팅 요청 실패] " + e, Color.RED, false); }
        }).start();
    }

    private void loadModel(int idx) {
        prefs().edit().putInt("model", idx).commit();
        ready = false;
        busy = false;          // 생성 중에 바꿔도 다음 모델에서 보내기가 막히지 않게
        curModel = idx;
        if (unloadBtn != null) unloadBtn.setText("모델 내리기");
        history.clear();
        curPhoto = -1;
        runnerVis = false;
        demo.setPhotoMode(false, isVlm(idx));
        final int seq = ++loadSeq;
        String[] m = MODELS[idx];
        final boolean cpu = isCpu(idx);
        for (String need : cpu ? new String[]{"chat.json", "tok.txt", "model.gguf"} : new String[]{"chat.json", "tok.txt", "host.bin", "blocks.txt"}) {
            if (!new File(m[1], need).exists()) {
                setStatus(m[0] + " — 아직 보드에 없음 (" + m[1] + "/" + need + ")");
                appendLine("[" + m[0] + "] 이 모델은 아직 보드에 올라가 있지 않습니다. 다른 모델을 골라 주세요.", Color.rgb(180, 90, 0), false);
                send.setEnabled(false);
                loader.execute(this::stopProcBlocking);
                return;
            }
        }
        setStatus(m[0] + " 로딩 중…");
        demo.setModelName("온디바이스 LLM · " + m[0] + " · 불러오는 중…");
        send.setEnabled(false);
        loader.execute(() -> {
            stopProcBlocking();
            if (seq != loadSeq) return;   // 그 사이 다른 모델을 골랐음
            // NPU 메모리 한계(약 1.75GB): 음성 앱(약 0.17GB)이 떠 있으면 Kanana 로드 중 코드 139로 죽음 → 음성 앱 내리고 로드, 준비되면 다시 켬
            voiceBroadcast("STOP_AI_SERVICE");
            try { Thread.sleep(3000); } catch (InterruptedException ie) { return; }
            if (seq != loadSeq) return;
            try {
                long t0 = System.currentTimeMillis();
                File dir = new File(m[1]);
                tpl = new JSONObject(new String(java.nio.file.Files.readAllBytes(new File(dir, "chat.json").toPath()), StandardCharsets.UTF_8));
                tok = new BpeTokenizer(new File(dir, "tok.txt").getPath());
                long t1 = System.currentTimeMillis();
                String lib = getApplicationInfo().nativeLibraryDir;
                ProcessBuilder pb = new ProcessBuilder(lib + (cpu ? "/libcpuchat.so" : "/libkrunner.so"), dir.getPath(), dir.getPath() + "/prompts_leel.bin",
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
                        if (kv.startsWith("PID=")) runnerPid = Integer.parseInt(kv.substring(4).trim());
                        if (kv.startsWith("VIS=")) runnerVis = kv.trim().equals("VIS=1");
                    }
                    ready = true;
                    prefs().edit().putBoolean("rebooted", false).commit();
                    long t2 = System.currentTimeMillis();
                    setStatus(name + " 준비됨 · 토크나이저 " + (t1 - t0) + "ms, " + (isCpu(curModel) ? "모델 로드 " : "NB 로드 ") + (t2 - t1) + "ms · 문맥 " + ctx + "토큰");
                    ui.post(() -> send.setEnabled(true));
                    appendLine("[" + name + "] 준비됨", Color.GRAY, false);
                    demo.setModelName("온디바이스 LLM · " + name);
                    demo.setAnswerLabel(name.split(" · ")[0]);
                    demo.setPhotoMode(false, isVlm(curModel));
                    startVoice();
                } else if (line.startsWith("IMG ") || line.startsWith("X imgfail")) {
                    imgReply = line;
                    synchronized (imgLock) { imgLock.notifyAll(); }
                } else if (line.startsWith("T ")) {
                    int id = Integer.parseInt(line.substring(2).trim());
                    if (tFirst == 0) tFirst = System.currentTimeMillis();
                    if (!tok.isSpecial(id)) {
                        byte[] bb = tok.bytesOf(id);
                        ansBytes.write(bb, 0, bb.length);
                        String s = utf8Prefix(ansBytes.toByteArray());
                        demo.updateAnswer(s);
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
                    String note = stopNote; stopNote = null;
                    String shown = note != null ? fixed + " …" : fixed;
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
                    demo.endAnswer(shown, String.format("첫 글자(TTFT) %.1f초 · 생성 %.1f TPS · 총 %.1f초 · 입력 %s토큰 · 답 %d토큰 · %s", ttft, tps, tot, f[5], ngen, isCpu(curModel) ? "CPU 4코어" : "NPU " + f[3] + "회")
                            + (note != null ? " · " + note : ""));
                    appendLine(String.format("    입력 %s토큰 · 답 %d토큰 · 전체 기준 %.2f TPS · %s", f[5], ngen, ngen / tot, isCpu(curModel) ? "CPU 4코어" : "NPU " + f[3] + "회"), Color.GRAY, false);
                    busy = false;
                    ui.post(() -> send.setEnabled(true));
                } else if (line.startsWith("X ")) {
                    appendLine("[실행기] " + line + " — 대화가 문맥 길이를 넘었습니다. '새 대화'를 눌러 주세요.", Color.RED, false);
                    demo.endAnswer("(대화가 너무 길어요. 새 대화로 다시 해 주세요.)", "");
                    busy = false;
                    ui.post(() -> send.setEnabled(true));
                } else {
                    appendLine("[실행기] " + line, Color.GRAY, false);
                }
            }
            if (p == proc) {
                int code = p.waitFor();
                boolean wasReady = ready;
                appendLine("[실행기 종료] 코드 " + code, Color.RED, true);
                if (!wasReady && !isCpu(curModel) && (code == 139 || code == 134)) {
                    // 같은 부팅에서 큰 모델을 다시 올리면 NPU 메모리 조각화로 로드 실패 → 재부팅하면 저장된 모델로 다시 뜬다 (1회만)
                    if (!prefs().getBoolean("rebooted", false)) {
                        prefs().edit().putBoolean("rebooted", true).commit();
                        demo.setModelName("NPU 메모리 정리 — 월패드를 다시 시작합니다 (약 1분 30초)");
                        appendLine("  → NPU 메모리 조각화로 로드 실패. 재부팅 후 " + name + " 로 시작합니다.", Color.rgb(180, 90, 0), false);
                        ui.postDelayed(this::requestReboot, 2500);
                        return;
                    }
                    prefs().edit().putInt("model", 0).putBoolean("rebooted", false).commit();   // 재부팅해도 안 되면 기본 모델로
                    demo.setModelName(name + " 로드 실패 · 기본 모델로 돌아갑니다");
                    ui.postDelayed(() -> spinner.setSelection(0), 2000);
                    return;
                }
                demo.setModelName("모델 멈춤 · 눌러서 다시 선택");
                startVoice();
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

    static final char IMG_MARK = '\u0001';   // 프롬프트 문자열 안 사진 자리 → 토큰화 때 [vision_start, image_pad x49, vision_end]

    private String buildPrompt(String user, List<String[]> hist) throws Exception {
        String up = tpl.getString("user_pre"), post = tpl.getString("user_post");
        String hpost = tpl.optString("hist_user_post", post), end = tpl.getString("asst_end");
        boolean img = curPhoto >= 0;
        String suf = img ? IMG_SUFFIX : "";
        StringBuilder s = new StringBuilder(tpl.getString("head"));
        boolean first = true;   // 사진은 남아 있는 가장 앞 사용자 턴에 한 번
        for (String[] h : hist) { s.append(up).append(img && first ? String.valueOf(IMG_MARK) : "").append(h[0]).append(suf).append(hpost).append(h[1]).append(end); first = false; }
        s.append(up).append(img && first ? String.valueOf(IMG_MARK) : "").append(user).append(suf).append(post);
        return s.toString();
    }

    private List<Integer> encodePrompt(String p) {
        int m = p.indexOf(IMG_MARK);
        if (m < 0) return tok.encode(p);
        List<Integer> ids = new ArrayList<>(tok.encode(p.substring(0, m)));
        int vs = tok.idOf("<|vision_start|>"), ip = tok.idOf("<|image_pad|>"), ve = tok.idOf("<|vision_end|>");
        ids.add(vs >= 0 ? vs : 128017);
        for (int i = 0; i < 49; i++) ids.add(ip >= 0 ? ip : 128020);
        ids.add(ve >= 0 ? ve : 128018);
        ids.addAll(tok.encode(p.substring(m + 1)));
        return ids;
    }

    private volatile long tWrite, tFirst, tokMs;   // 응답 지표: 보낸 시각, 첫 토큰 시각, 토크나이저 시간

    private void onSend() {
        String u = input.getText().toString().trim();
        if (u.isEmpty() || !ready || busy || photoBusy) return;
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
                    ids = encodePrompt(buildPrompt(u, h));
                    if (ids.size() + 2 * tRows + 24 < ctx || h.isEmpty()) break;
                    h.remove(0);
                }
                int dropped = memBox.isChecked() ? history.size() - h.size() : 0;
                if (dropped > 0) { history.subList(0, dropped).clear(); appendLine("(문맥 " + ctx + "토큰 제한으로 이전 대화 " + dropped + "턴 생략)", Color.GRAY, false); }
                tokMs = System.currentTimeMillis() - tk0;
                pendingUser = u;
                appendLine("나: " + u, Color.rgb(20, 60, 160), true);
                demo.addTurn(u);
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
                final int g = ++genId;
                long lim = curPhoto >= 0 ? ANSWER_LIMIT_IMG_MS : ANSWER_LIMIT_MS;
                ui.postDelayed(() -> { if (busy && genId == g) stopGen((lim / 1000) + "초 제한으로 끊음"); }, lim);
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
