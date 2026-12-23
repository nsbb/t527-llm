package com.hdclabs.llmchat;

import java.io.BufferedReader;
import java.io.FileInputStream;
import java.io.InputStreamReader;
import java.nio.charset.StandardCharsets;
import java.text.Normalizer;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/** HF byte-level BPE (GPT-2 / Qwen2 / Kanana 계열) 최소 구현. tools/export_tok.py가 만든 tok.txt를 읽는다. */
public class BpeTokenizer {
    private final Map<String, Integer> vocab = new HashMap<>();
    private final Map<Integer, String> inv = new HashMap<>();
    private final Map<String, Integer> rank = new HashMap<>();
    private final List<String> added = new ArrayList<>();          // 긴 것부터
    private final Map<String, Integer> addedId = new HashMap<>();
    private final Map<Integer, String> addedInv = new HashMap<>();
    private Pattern split;
    private boolean nfc, ignoreMerges;
    private static final char[] B2U = new char[256];
    private static final Map<Character, Integer> U2B = new HashMap<>();

    static {   // GPT-2 bytes_to_unicode
        int n = 0;
        for (int b = 0; b < 256; b++) {
            boolean keep = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
            B2U[b] = keep ? (char) b : (char) (256 + n++);
            U2B.put(B2U[b], b);
        }
    }

    private static String unhex(String h) {
        byte[] b = new byte[h.length() / 2];
        for (int i = 0; i < b.length; i++) b[i] = (byte) Integer.parseInt(h.substring(2 * i, 2 * i + 2), 16);
        return new String(b, StandardCharsets.UTF_8);
    }

    public BpeTokenizer(String path) throws Exception {
        try (BufferedReader r = new BufferedReader(new InputStreamReader(new FileInputStream(path), StandardCharsets.UTF_8), 1 << 16)) {
            String line;
            while ((line = r.readLine()) != null) {
                String[] p = line.split(" ");
                switch (p[0]) {
                    case "R": { String rx = unhex(p[1]);
                        try { split = Pattern.compile(rx, Pattern.UNICODE_CHARACTER_CLASS); }   // 데스크톱 Java: \\s 등을 유니코드로
                        catch (IllegalArgumentException e) { split = Pattern.compile(rx); }   // Android(ICU)는 원래 유니코드, 이 플래그 미지원
                        break; }
                    case "F": nfc = p[1].equals("1"); ignoreMerges = p[2].equals("1"); break;
                    case "V": { int n = Integer.parseInt(p[1]);
                        for (int i = 0; i < n; i++) { String[] q = r.readLine().split(" "); int id = Integer.parseInt(q[0]); String s = unhex(q[1]); vocab.put(s, id); inv.put(id, s); }
                        break; }
                    case "M": { int n = Integer.parseInt(p[1]);
                        for (int i = 0; i < n; i++) { String[] q = r.readLine().split(" "); rank.put(unhex(q[0]) + "\u0000" + unhex(q[1]), i); }
                        break; }
                    case "A": { int n = Integer.parseInt(p[1]);
                        for (int i = 0; i < n; i++) { String[] q = r.readLine().split(" "); int id = Integer.parseInt(q[0]); String s = unhex(q[1]); added.add(s); addedId.put(s, id); addedInv.put(id, s); }
                        added.sort((a, b) -> b.length() - a.length());
                        break; }
                }
            }
        }
    }

    public int idOf(String special) { Integer i = addedId.get(special); return i == null ? -1 : i; }

    public List<Integer> encode(String text) {
        List<Integer> out = new ArrayList<>();
        int i = 0, start = 0;
        while (i < text.length()) {   // added/special 토큰을 먼저 통째로
            String hit = null;
            for (String a : added) if (text.startsWith(a, i)) { hit = a; break; }
            if (hit != null) {
                if (i > start) encodePlain(text.substring(start, i), out);
                out.add(addedId.get(hit)); i += hit.length(); start = i;
            } else i++;
        }
        if (start < text.length()) encodePlain(text.substring(start), out);
        return out;
    }

    private void encodePlain(String s, List<Integer> out) {
        if (nfc) s = Normalizer.normalize(s, Normalizer.Form.NFC);
        Matcher m = split.matcher(s);
        while (m.find()) {
            byte[] b = m.group().getBytes(StandardCharsets.UTF_8);
            StringBuilder w = new StringBuilder(b.length);
            for (byte x : b) w.append(B2U[x & 0xff]);
            String word = w.toString();
            if (ignoreMerges && vocab.containsKey(word)) { out.add(vocab.get(word)); continue; }
            for (String piece : bpe(word)) {
                Integer id = vocab.get(piece);
                if (id != null) out.add(id);
                else for (char c : piece.toCharArray()) out.add(vocab.get(String.valueOf(c)));   // 이론상 없음
            }
        }
    }

    private List<String> bpe(String word) {
        List<String> sym = new ArrayList<>();
        for (int i = 0; i < word.length(); ) { int cp = word.codePointAt(i); int n = Character.charCount(cp); sym.add(word.substring(i, i + n)); i += n; }
        while (sym.size() > 1) {
            int best = Integer.MAX_VALUE, bi = -1;
            for (int i = 0; i + 1 < sym.size(); i++) {
                Integer rk = rank.get(sym.get(i) + "\u0000" + sym.get(i + 1));
                if (rk != null && rk < best) { best = rk; bi = i; }
            }
            if (bi < 0) break;
            String a = sym.get(bi), b = sym.get(bi + 1);
            List<String> nx = new ArrayList<>(sym.size());
            for (int i = 0; i < sym.size(); ) {
                if (i + 1 < sym.size() && sym.get(i).equals(a) && sym.get(i + 1).equals(b)) { nx.add(a + b); i += 2; }
                else { nx.add(sym.get(i)); i++; }
            }
            sym = nx;
        }
        return sym;
    }

    /** 토큰 id → 바이트 (스트리밍 디코드용: 바이트를 모았다가 UTF-8로 끊어 읽는다) */
    public byte[] bytesOf(int id) {
        String a = addedInv.get(id);
        if (a != null) return a.getBytes(StandardCharsets.UTF_8);
        String s = inv.get(id);
        if (s == null) return new byte[0];
        byte[] b = new byte[s.length()];
        int n = 0;
        for (char c : s.toCharArray()) { Integer x = U2B.get(c); if (x != null) b[n++] = (byte) (int) x; }
        return java.util.Arrays.copyOf(b, n);
    }

    public boolean isSpecial(int id) { return addedInv.containsKey(id); }

    public String decode(List<Integer> ids) {
        java.io.ByteArrayOutputStream o = new java.io.ByteArrayOutputStream();
        for (int id : ids) { byte[] b = bytesOf(id); o.write(b, 0, b.length); }
        return new String(o.toByteArray(), StandardCharsets.UTF_8);
    }
}
