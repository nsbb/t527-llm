package com.hdclabs.llmchat;

import android.content.Context;
import android.graphics.Color;
import android.graphics.ImageDecoder;
import android.graphics.Typeface;
import android.graphics.drawable.AnimatedImageDrawable;
import android.graphics.drawable.Drawable;
import android.graphics.drawable.GradientDrawable;
import android.media.AudioAttributes;
import android.media.SoundPool;
import android.os.Handler;
import android.os.Looper;
import android.text.TextUtils;
import android.util.TypedValue;
import android.view.Gravity;
import android.view.View;
import android.view.ViewGroup;
import android.view.inputmethod.EditorInfo;
import android.view.inputmethod.InputMethodManager;
import android.widget.EditText;
import android.widget.FrameLayout;
import android.widget.ImageView;
import android.widget.LinearLayout;
import android.widget.ScrollView;
import android.widget.TextView;

import java.text.SimpleDateFormat;
import java.util.Date;
import java.util.Locale;

/**
 * 월패드 데모 화면 (wallpadux 원더 AI 화면 스타일).
 * 대기 → "하이 원더" 감지: 띵 + 테두리 반짝임 + "듣고있어요…" → 발화 끝: "확인하고 있어요…"
 * → STT 결과를 오른쪽 말풍선(큰 글씨)으로, LLM 답을 왼쪽에 스트리밍으로 보여 준다.
 * 좌표·크기는 1080x1920 디자인 px 기준 (월패드 density 160 → 1dp = 1px).
 */
public class DemoView extends FrameLayout {
    public interface Listener {
        void onTextInput(String text);   // 키보드 입력
        void onMicTap();                 // 마이크 버튼 → 강제 웨이크업
        void onSettings();               // 모델 선택 창
        void onDebug();                  // ⚙ 길게: 기존 디버그 화면
    }

    private final Handler ui = new Handler(Looper.getMainLooper());
    private final Listener cb;
    private final Typeface fReg, fLight, fSemi;
    private final TextView clockAmPm, clockTime, clockDate, modelChip, hint, overlayText;
    private final LinearLayout convo;
    private final ScrollView convoScroll;
    private final FrameLayout overlay;
    private final ImageView glow;
    private final LinearLayout inputRow;
    private final EditText inputEdit;
    private Drawable glowDrawable;
    private SoundPool sp;
    private int dingId;
    private TextView curAnswer, curMeta;
    private boolean listening;

    public DemoView(Context c, Listener cb) {
        super(c);
        this.cb = cb;
        fReg = font(c, R.font.pretendard_regular);
        fLight = font(c, R.font.pretendard_light);
        fSemi = font(c, R.font.pretendard_semibold);
        setBackgroundColor(Color.BLACK);

        // 배경: 월패드 메인 사진 + 어둡게
        View bgv = new View(c);   // 어두운 남보라 그라데이션 + 은은한 보라 빛
        bgv.setBackground(new GradientDrawable(GradientDrawable.Orientation.TOP_BOTTOM,
                new int[]{0xFF15151F, 0xFF111226, 0xFF0B0B12, 0xFF050507}));
        addView(bgv, match());
        View aura = new View(c);
        GradientDrawable ag = new GradientDrawable();
        ag.setGradientType(GradientDrawable.RADIAL_GRADIENT);
        ag.setGradientRadius(900);
        ag.setGradientCenter(0.5f, 1.0f);
        ag.setColors(new int[]{0x406C4DFF, 0x00000000});
        aura.setBackground(ag);
        addView(aura, match());

        // 상단: 시계 · 날짜 · 모델 칩 · 설정
        clockAmPm = text(c, 67, fLight, Color.WHITE);
        clockTime = text(c, 68, fReg, Color.WHITE);
        clockDate = text(c, 23, fReg, Color.WHITE);
        LinearLayout clock = new LinearLayout(c);
        clock.setGravity(Gravity.CENTER_VERTICAL);
        clockAmPm.setPadding(0, 0, 14, 0);
        clock.addView(clockAmPm);
        clock.addView(clockTime);
        clockDate.setPadding(18, 0, 0, 0);
        clock.addView(clockDate);
        addView(clock, at(64, 70, ViewGroup.LayoutParams.WRAP_CONTENT));

        LinearLayout topRight = new LinearLayout(c);
        topRight.setGravity(Gravity.CENTER_VERTICAL);
        modelChip = text(c, 28, fReg, 0xE6FFFFFF);
        modelChip.setPadding(32, 12, 32, 12);
        modelChip.setBackground(round(0x26FFFFFF, 40));
        FrameLayout.LayoutParams chp = at(64, 185, ViewGroup.LayoutParams.WRAP_CONTENT);
        addView(modelChip, chp);
        SysMonitorView mon = new SysMonitorView(c);   // CPU · NPU · RAM 실시간 (설정 화면과 같은 그래프)
        mon.setDark(1.55f);
        FrameLayout.LayoutParams monp = new FrameLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT, Gravity.TOP);
        monp.topMargin = 262; monp.leftMargin = 64; monp.rightMargin = 64;
        addView(mon, monp);
        TextView gear = text(c, 46, fReg, 0xCCFFFFFF);
        gear.setText("⚙");
        gear.setPadding(28, 0, 8, 0);
        gear.setOnClickListener(v -> cb.onSettings());
        gear.setOnLongClickListener(v -> { cb.onDebug(); return true; });
        modelChip.setOnClickListener(v -> cb.onSettings());
        ImageView logo = new ImageView(c);   // HDC랩스 로고 (글자만 흰색으로 바꾼 것)
        logo.setImageResource(R.drawable.hdclabs_logo);
        logo.setAdjustViewBounds(true);
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(307, 56);
        lp.gravity = Gravity.CENTER_VERTICAL; lp.rightMargin = 12;
        topRight.addView(logo, lp);
        topRight.addView(gear);
        FrameLayout.LayoutParams trp = new FrameLayout.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT, Gravity.END | Gravity.TOP);
        trp.topMargin = 78; trp.rightMargin = 56;
        addView(topRight, trp);

        // 대화 영역
        convoScroll = new ScrollView(c);
        convoScroll.setVerticalScrollBarEnabled(false);
        convoScroll.setFillViewport(true);
        convo = new LinearLayout(c);
        convo.setOrientation(LinearLayout.VERTICAL);
        convo.setGravity(Gravity.BOTTOM);
        convo.setPadding(64, 20, 64, 40);
        convoScroll.addView(convo, new ScrollView.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT));
        FrameLayout.LayoutParams cp = new FrameLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, 1660 - 420);
        cp.topMargin = 420;
        addView(convoScroll, cp);

        // 하단: 안내 + 마이크 + 키보드
        hint = text(c, 36, fLight, 0xD9FFFFFF);
        hint.setText("“하이 원더”라고 불러 보세요");
        hint.setGravity(Gravity.CENTER);
        FrameLayout.LayoutParams hp = new FrameLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT, Gravity.TOP);
        hp.topMargin = 1690;
        addView(hint, hp);

        TextView mic = circleButton(c, "🎤");
        mic.setOnClickListener(v -> cb.onMicTap());
        FrameLayout.LayoutParams mp = new FrameLayout.LayoutParams(130, 130, Gravity.TOP | Gravity.START);
        mp.topMargin = 1770; mp.leftMargin = 64;
        addView(mic, mp);
        TextView kb = circleButton(c, "⌨");
        FrameLayout.LayoutParams kp = new FrameLayout.LayoutParams(130, 130, Gravity.TOP | Gravity.END);
        kp.topMargin = 1770; kp.rightMargin = 64;
        addView(kb, kp);

        // 키보드 입력 줄 (평소 숨김)
        inputRow = new LinearLayout(c);
        inputRow.setGravity(Gravity.CENTER_VERTICAL);
        inputRow.setPadding(40, 16, 24, 16);
        inputRow.setBackground(round(0xE6202230, 60));
        inputEdit = new EditText(c);
        inputEdit.setTypeface(fReg);
        inputEdit.setTextSize(TypedValue.COMPLEX_UNIT_PX, 40);
        inputEdit.setTextColor(Color.WHITE);
        inputEdit.setHintTextColor(0x80FFFFFF);
        inputEdit.setHint("메시지를 입력하세요");
        inputEdit.setBackground(null);
        inputEdit.setSingleLine(true);
        inputEdit.setImeOptions(EditorInfo.IME_ACTION_SEND);
        inputEdit.setOnEditorActionListener((v, id, e) -> { submitTyped(); return true; });
        inputRow.addView(inputEdit, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1));
        TextView sendBtn = text(c, 36, fSemi, Color.WHITE);
        sendBtn.setText("보내기");
        sendBtn.setPadding(36, 18, 36, 18);
        sendBtn.setBackground(round(0xFF6C4DFF, 50));
        sendBtn.setOnClickListener(v -> submitTyped());
        inputRow.addView(sendBtn);
        inputRow.setVisibility(GONE);
        FrameLayout.LayoutParams ip = new FrameLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT, Gravity.BOTTOM);
        ip.leftMargin = 40; ip.rightMargin = 40; ip.bottomMargin = 40;
        addView(inputRow, ip);
        kb.setOnClickListener(v -> toggleInput());

        // 웨이크업 오버레이: 하단 스크림 + 테두리 반짝임 + 상태 문구
        overlay = new FrameLayout(c);
        View scrim = new View(c);
        scrim.setBackground(new GradientDrawable(GradientDrawable.Orientation.BOTTOM_TOP, new int[]{0xFF000000, 0x00626262}));
        overlay.addView(scrim, match());
        glow = new ImageView(c);
        glow.setScaleType(ImageView.ScaleType.FIT_XY);
        overlay.addView(glow, match());
        overlayText = text(c, 48, fReg, Color.WHITE);
        overlayText.setGravity(Gravity.CENTER);
        FrameLayout.LayoutParams op = new FrameLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT, Gravity.TOP);
        op.topMargin = 1605;
        overlay.addView(overlayText, op);
        overlay.setVisibility(GONE);
        overlay.setOnClickListener(v -> hideOverlay());
        addView(overlay, match());

        try {
            glowDrawable = ImageDecoder.decodeDrawable(ImageDecoder.createSource(c.getResources(), R.raw.wonder_glow));
            glow.setImageDrawable(glowDrawable);
        } catch (Exception ignored) { }
        sp = new SoundPool.Builder().setMaxStreams(2).setAudioAttributes(new AudioAttributes.Builder()
                .setUsage(AudioAttributes.USAGE_ASSISTANCE_SONIFICATION).setContentType(AudioAttributes.CONTENT_TYPE_SONIFICATION).build()).build();
        dingId = sp.load(c, R.raw.ding, 1);

        tickClock();
    }

    // ---------- 외부에서 부르는 상태 전환 ----------
    /** 상단 칩: 앞 점 색으로 상태 — 노랑 불러오는 중 / 초록 준비됨 / 빨강 실패·멈춤. 불러오는 동안은 아래 안내문도 바꿈 */
    public void setModelName(String s) {
        ui.post(() -> {
            boolean loading = s.contains("불러오는 중"), bad = s.contains("실패") || s.contains("멈춤") || s.contains("정리");
            int col = loading ? 0xFFFFC107 : bad ? 0xFFFF5252 : 0xFF4CD964;
            android.text.SpannableString sp = new android.text.SpannableString("● " + s + (loading || bad ? "" : " · 준비됨"));
            sp.setSpan(new android.text.style.ForegroundColorSpan(col), 0, 1, 0);
            modelChip.setText(sp);
            hint.setText(loading ? "모델을 NPU에 올리는 중이에요… 잠시만요" : bad ? "모델을 다시 골라 주세요 (위 칩을 눌러요)" : "“하이 원더”라고 불러 보세요");
        });
    }

    private volatile String answerLabel = "온디바이스 LLM";
    /** 답 위 이름표 "● 원더 · <모델>" */
    public void setAnswerLabel(String s) { answerLabel = s; }

    public interface PickCb { void onPick(int idx); }
    private View picker;

    /** 모델 선택 (어두운 카드, 큰 글씨). names[i] ↔ idx[i], cur = 지금 모델 idx */
    public void showPicker(String[] names, int[] idx, int cur, PickCb cb) {
        ui.post(() -> {
            if (picker != null) removeView(picker);
            Context c = getContext();
            FrameLayout scrim = new FrameLayout(c);
            scrim.setBackgroundColor(0xB3000000);
            scrim.setClickable(true);
            scrim.setOnClickListener(v -> hidePicker());
            LinearLayout card = new LinearLayout(c);
            card.setOrientation(LinearLayout.VERTICAL);
            card.setPadding(56, 50, 56, 40);
            card.setBackground(round(0xFF1C1B2A, 48));
            card.setClickable(true);
            TextView title = text(c, 40, fSemi, Color.WHITE);
            title.setText("모델 선택");
            card.addView(title);
            TextView sub = text(c, 26, fReg, 0x99FFFFFF);
            sub.setText("월패드에 올라간 모델만 표시 · NPU 양자화: 어텐션 uint8 · MLP int16\n바꾸는 데 HCX 약 10초, Kanana 약 30초 · 그동안 음성 인식은 잠시 꺼져요");
            LinearLayout.LayoutParams sp = new LinearLayout.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT);
            sp.topMargin = 10; sp.bottomMargin = 30;
            card.addView(sub, sp);
            for (int i = 0; i < names.length; i++) {
                final int id = idx[i];
                boolean on = id == cur;
                TextView it = text(c, 38, on ? fSemi : fReg, on ? Color.WHITE : 0xDDFFFFFF);
                it.setText((on ? "✓  " : "     ") + names[i]);
                it.setPadding(40, 34, 40, 34);
                it.setBackground(round(on ? 0xFF6C4DFF : 0x1AFFFFFF, 32));
                it.setOnClickListener(v -> { hidePicker(); if (id != cur) cb.onPick(id); });
                LinearLayout.LayoutParams ip = new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
                ip.topMargin = 18;
                card.addView(it, ip);
            }
            TextView close = text(c, 32, fReg, 0xB3FFFFFF);
            close.setText("닫기");
            close.setGravity(Gravity.CENTER);
            close.setPadding(0, 36, 0, 10);
            close.setOnClickListener(v -> hidePicker());
            card.addView(close, new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT));
            FrameLayout.LayoutParams cp = new FrameLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT, Gravity.CENTER);
            cp.leftMargin = 80; cp.rightMargin = 80;
            scrim.addView(card, cp);
            picker = scrim;
            addView(scrim, match());
        });
    }

    public void hidePicker() { ui.post(() -> { if (picker != null) { removeView(picker); picker = null; } }); }

    /** "하이 원더" 감지 */
    public void onWake() {
        ui.post(() -> {
            sp.play(dingId, 1f, 1f, 1, 0, 1f);
            listening = true;
            overlayText.setText("듣고있어요…");
            overlay.setAlpha(0f);
            overlay.setVisibility(VISIBLE);
            overlay.animate().alpha(1f).setDuration(250).start();
            if (glowDrawable instanceof AnimatedImageDrawable) {
                ((AnimatedImageDrawable) glowDrawable).setRepeatCount(AnimatedImageDrawable.REPEAT_INFINITE);
                ((AnimatedImageDrawable) glowDrawable).start();
            }
            ui.removeCallbacks(autoHide);
            ui.postDelayed(autoHide, 15000);
        });
    }

    /** 발화 끝 → STT 중 */
    public void onProcessing() {
        ui.post(() -> {
            if (!listening) return;
            overlayText.setText("확인하고 있어요…");
            ui.removeCallbacks(autoHide);
            ui.postDelayed(autoHide, 10000);
        });
    }

    /** 발화 없음 / 인식 실패 */
    public void onNoSpeech(String msg) {
        ui.post(() -> {
            if (!listening) return;
            overlayText.setText(msg);
            ui.removeCallbacks(autoHide);
            ui.postDelayed(autoHide, 1800);
        });
    }

    public void hideOverlay() {
        ui.post(() -> {
            listening = false;
            ui.removeCallbacks(autoHide);
            overlay.animate().alpha(0f).setDuration(250).withEndAction(() -> {
                overlay.setVisibility(GONE);
                if (glowDrawable instanceof AnimatedImageDrawable) ((AnimatedImageDrawable) glowDrawable).stop();
            }).start();
        });
    }

    private final Runnable autoHide = this::hideOverlay;

    /** 사용자 말풍선 (오른쪽, 큰 글씨) + AI 답 자리 */
    public void addTurn(String user) {
        ui.post(() -> {
            hint.setVisibility(GONE);
            TextView u = text(getContext(), 48, fReg, Color.WHITE);
            u.setText(user);
            u.setMaxWidth(860);
            u.setLineSpacing(11, 1f);
            u.setPadding(50, 20, 50, 20);
            u.setBackground(round(0x33FFFFFF, 55));
            LinearLayout.LayoutParams up = new LinearLayout.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT);
            up.gravity = Gravity.END; up.topMargin = 56;
            convo.addView(u, up);

            TextView who = text(getContext(), 28, fSemi, 0xFFB9A6FF);
            who.setText("● 원더 · " + answerLabel);
            LinearLayout.LayoutParams wp = new LinearLayout.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT);
            wp.topMargin = 44;
            convo.addView(who, wp);
            curAnswer = text(getContext(), 44, fReg, Color.WHITE);
            curAnswer.setLineSpacing(16, 1f);
            curAnswer.setText("생각하고 있어요 ·");
            curAnswer.setAlpha(0.6f);
            LinearLayout.LayoutParams ap = new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
            ap.topMargin = 14; ap.rightMargin = 60;
            convo.addView(curAnswer, ap);
            curMeta = text(getContext(), 24, fReg, 0x80FFFFFF);
            convo.addView(curMeta);
            dots = 0;
            ui.removeCallbacks(dotAnim);
            ui.postDelayed(dotAnim, 350);
            trim();
            scrollDown();
        });
    }

    private int dots;
    private final Runnable dotAnim = new Runnable() {
        @Override public void run() {
            if (curAnswer == null || curAnswer.getAlpha() >= 1f) return;
            dots = (dots + 1) % 3;
            curAnswer.setText("생각하고 있어요 " + "···".substring(0, dots + 1));
            ui.postDelayed(this, 350);
        }
    };

    public void updateAnswer(String s) {
        ui.post(() -> {
            if (curAnswer == null || s.isEmpty()) return;
            curAnswer.setAlpha(1f);
            curAnswer.setText(s);
            scrollDown();
        });
    }

    public void endAnswer(String finalText, String meta) {
        ui.post(() -> {
            if (curAnswer == null) return;
            curAnswer.setAlpha(1f);
            if (finalText != null && !finalText.isEmpty()) curAnswer.setText(finalText);
            if (curMeta != null) curMeta.setText(meta);
            scrollDown();
        });
    }

    public void clearConversation() {
        ui.post(() -> { convo.removeAllViews(); curAnswer = null; curMeta = null; hint.setVisibility(VISIBLE); });
    }

    // ---------- 내부 ----------
    private void toggleInput() {
        boolean show = inputRow.getVisibility() != VISIBLE;
        inputRow.setVisibility(show ? VISIBLE : GONE);
        InputMethodManager imm = (InputMethodManager) getContext().getSystemService(Context.INPUT_METHOD_SERVICE);
        if (show) { inputEdit.requestFocus(); imm.showSoftInput(inputEdit, 0); }
        else imm.hideSoftInputFromWindow(inputEdit.getWindowToken(), 0);
    }

    private void submitTyped() {
        String t = inputEdit.getText().toString().trim();
        if (t.isEmpty()) return;
        inputEdit.setText("");
        toggleInput();
        cb.onTextInput(t);
    }

    private void trim() {   // 오래된 대화는 지운다 (한 턴 = 4개 뷰)
        while (convo.getChildCount() > 4 * 6) convo.removeViewAt(0);
    }

    private void scrollDown() { convoScroll.post(() -> convoScroll.fullScroll(View.FOCUS_DOWN)); }

    private void tickClock() {
        Date d = new Date();
        clockAmPm.setText(new SimpleDateFormat("a", Locale.US).format(d));
        clockTime.setText(new SimpleDateFormat("hh:mm", Locale.US).format(d));
        clockDate.setText(new SimpleDateFormat("M월 d일\nEEEE", Locale.KOREAN).format(d));
        ui.postDelayed(this::tickClock, 10000);
    }

    private TextView circleButton(Context c, String s) {
        TextView t = text(c, 52, fReg, Color.WHITE);
        t.setText(s);
        t.setGravity(Gravity.CENTER);
        GradientDrawable o = new GradientDrawable();
        o.setShape(GradientDrawable.OVAL);
        o.setColor(0x33FFFFFF);
        t.setBackground(o);
        return t;
    }

    private static TextView text(Context c, int px, Typeface f, int color) {
        TextView t = new TextView(c);
        t.setTextSize(TypedValue.COMPLEX_UNIT_PX, px);
        if (f != null) t.setTypeface(f);
        t.setTextColor(color);
        t.setEllipsize(TextUtils.TruncateAt.END);
        return t;
    }

    private static GradientDrawable round(int color, int r) {
        GradientDrawable g = new GradientDrawable();
        g.setColor(color);
        g.setCornerRadius(r);
        return g;
    }

    private static Typeface font(Context c, int id) {
        try { return c.getResources().getFont(id); } catch (Exception e) { return Typeface.DEFAULT; }
    }

    private static FrameLayout.LayoutParams match() {
        return new FrameLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT);
    }

    private static FrameLayout.LayoutParams at(int x, int y, int w) {
        FrameLayout.LayoutParams p = new FrameLayout.LayoutParams(w, ViewGroup.LayoutParams.WRAP_CONTENT, Gravity.TOP | Gravity.START);
        p.leftMargin = x; p.topMargin = y;
        return p;
    }
}
