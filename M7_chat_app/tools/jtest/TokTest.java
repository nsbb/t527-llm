import com.hdclabs.llmchat.BpeTokenizer;
import java.nio.file.*; import java.util.*;
public class TokTest {
    public static void main(String[] a) throws Exception {
        long t0 = System.currentTimeMillis();
        BpeTokenizer t = new BpeTokenizer(a[0] + "/tok.txt");
        long t1 = System.currentTimeMillis();
        int ok = 0, n = 0, dok = 0;
        for (String line : Files.readAllLines(Paths.get(a[0] + "/tok_ref.txt"))) {
            String[] p = line.split("\t", -1);
            byte[] b = new byte[p[0].length() / 2];
            for (int i = 0; i < b.length; i++) b[i] = (byte) Integer.parseInt(p[0].substring(2 * i, 2 * i + 2), 16);
            String s = new String(b, "UTF-8");
            List<Integer> ref = new ArrayList<>(); for (String x : p[1].trim().split(" ")) if (!x.isEmpty()) ref.add(Integer.parseInt(x));
            List<Integer> got = t.encode(s); n++;
            if (got.equals(ref)) ok++; else if (n - ok <= 3) System.out.println("MISMATCH " + s.replace("\n", "\\n") + "\n ref " + ref + "\n got " + got);
            if (t.decode(ref).equals(s)) dok++;
        }
        System.out.println(a[0] + " encode " + ok + "/" + n + " decode " + dok + "/" + n + " load " + (t1 - t0) + "ms");
    }
}
