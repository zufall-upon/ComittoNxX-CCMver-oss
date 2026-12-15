package src.comitton.jni;

import androidx.annotation.Keep;

import com.google.ai.edge.litert.Accelerator;
import com.google.ai.edge.litert.CompiledModel;
import com.google.ai.edge.litert.TensorBuffer;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

/**
 * LiteRT（Google の TensorFlow Lite の後継）でモデルを動かす。人物検出（RT-DETR）の前半
 * （backbone と encoder、計算の約9割）を GPU で動かすのに使う。後半は ccm-core が ONNX Runtime で動かす。
 * ccm-core（Rust）から JNI で呼ぶ。GPU で開けない・動かないときは例外を投げる（CPU で動かすかは呼ぶ側が決める）。
 */
@Keep
public final class CcmLiteRt {
	private CcmLiteRt() {
	}

	private static final class Model {
		CompiledModel model;
		List<TensorBuffer> in;
		List<TensorBuffer> out;
		int[] order; // 出力を大きい順に並べた番号
		java.util.HashMap<String, TensorBuffer> namedIn;
		java.util.HashMap<String, TensorBuffer> namedOut;
		boolean gpu;
		String name = "";
		int runs;
		long runNs, maxNs, waitMs;
	}

	/** ComiColorMate: 画面を触っている間・メニューの開け閉めの間は、新しい GPU 推論を始めない（描画と GPU を取り合わない） */
	private static volatile long sUiBusyUntil = 0;

	/** 画面の操作があった。ms ミリ秒のあいだ GPU 推論を始めるのを待つ */
	public static void uiBusy(long ms) {
		long t = android.os.SystemClock.uptimeMillis() + ms;
		if (t > sUiBusyUntil) sUiBusyUntil = t;
	}

	/** GPU の推論を始める前に、画面の操作が落ち着くまで待つ（最大3秒）。待った ms を返す */
	private static long waitUi() {
		long start = android.os.SystemClock.uptimeMillis();
		long now = start;
		while (now < sUiBusyUntil && now - start < 3000) {
			try {
				Thread.sleep(Math.min(50, sUiBusyUntil - now));
			} catch (InterruptedException e) {
				Thread.currentThread().interrupt();
				break;
			}
			now = android.os.SystemClock.uptimeMillis();
		}
		return now - start;
	}

	/** GPU の1回分の時間を数え、20回ごとにログに書く */
	private static void note(Model m, long ns, long waited) {
		m.runs++;
		m.runNs += ns;
		if (ns > m.maxNs) m.maxNs = ns;
		m.waitMs += waited;
		if (m.runs >= 20) {
			CallCcmLibrary.log(CallCcmLibrary.LOG_INFO, String.format(java.util.Locale.ROOT,
					"GPU %s: %d回 平均%.0fms 最大%.0fms、画面の操作で待った合計%dms",
					m.name, m.runs, m.runNs / 1e6 / m.runs, m.maxNs / 1e6, m.waitMs));
			m.runs = 0;
			m.runNs = 0;
			m.maxNs = 0;
			m.waitMs = 0;
		}
	}

	private static final String SIGNATURE = "serving_default";

	private static final ArrayList<Model> sModels = new ArrayList<>();
	/** GPU のコンパイル結果を置く場所（2回目から読み込みが速くなる）。null なら置かない */
	static volatile String sCacheDir;

	/** 直近に開いた GPU のモデルが、一部 CPU に落として動いているか（ログ用） */
	static volatile boolean sLastMixed = false;
	/** 直近に全部GPUで開けなかった理由（診断用） */
	static volatile String sLastGpuError = "";
	/** GPU診断のときは組み込み結果を保存しない（毎回の組み込み時間を測る・大きなファイルを残さない） */
	private static volatile boolean sNoCache = false;

	/** GPU の計算の細かさ: 0 FP16、1 FP16（足し算は FP32）、2 FP32。着色の試しで答えが合う最初のものを使う */
	private static final CompiledModel.GpuOptions.Precision[] PRECISIONS = {
			CompiledModel.GpuOptions.Precision.FP16, CompiledModel.GpuOptions.Precision.FP16_WITH_FP32_ACCUM,
			CompiledModel.GpuOptions.Precision.FP32,
	};

	private static CompiledModel.Options gpuOptions(String path, boolean strict, int precision) {
		CompiledModel.Options options = new CompiledModel.Options(Accelerator.GPU);
		if (strict) options = options.disableAutoFallbackToCpu();
		String cache = sNoCache ? null : sCacheDir;
		int p = Math.max(0, Math.min(PRECISIONS.length - 1, precision));
		java.io.File f = new java.io.File(path);
		String key = cache != null ? f.getName() + "-" + f.length() + "-p" + p + (strict ? "" : "-mixed") : null;
		options.setGpuOptions(new CompiledModel.GpuOptions(null, null, null, PRECISIONS[p],
				null, null, cache, key, cache != null ? Boolean.TRUE : null, null, null, null, null,
				CompiledModel.GpuOptions.Priority.LOW, null));	// 画面の描画が割り込めるように、推論は低い優先度で
		return options;
	}

	/** GPU で開けなかったときの理由（LiteRT が logcat に書いた行のうち関係ありそうな最後の数行） */
	/** gpuLog が「ここから後ろ」を拾う目印（開く前に logcat に書く） */
	private static final String MARK = "CCM-LiteRT-open-mark";

	private static String gpuLog() {
		try {
			Process p = Runtime.getRuntime().exec(new String[]{"logcat", "-d", "-v", "tag", "--pid=" + android.os.Process.myPid(), "-t", "400"});
			java.util.ArrayList<String> keep = new java.util.ArrayList<>();
			try (java.io.BufferedReader r = new java.io.BufferedReader(new java.io.InputStreamReader(p.getInputStream()))) {
				String line;
				while ((line = r.readLine()) != null) {
					if (line.contains(MARK)) {
						keep.clear();	// 今回開いたぶんより前の行は捨てる
						continue;
					}
					String l = line.toLowerCase(java.util.Locale.ROOT);
					if (l.contains("options->")) continue;	// 設定の一覧は理由にならない
					if (l.contains("registeraccelerator") || l.contains("destroyaccelerator") || l.contains("attempting to load")
							|| l.contains("dynamically loaded") || l.contains("accelerator registered") || l.contains("npu accelerator")
							|| l.contains("litert environment") || l.contains("全部gpuでは開けない")) continue;	// 毎回出る行
					boolean warn = line.startsWith("E/") || line.startsWith("W/") || line.startsWith("F/");
					if (warn || l.contains("litert") || l.contains("tflite") || l.contains("drift") || l.contains("opencl")
							|| l.contains("unsupported") || l.contains("not supported") || l.contains("failed")) {
						keep.add(line.trim());
					}
				}
			}
			p.destroy();
			int from = Math.max(0, keep.size() - 30);
			return String.join(" | ", keep.subList(from, keep.size()));
		} catch (Throwable e) {
			return "";
		}
	}

	/**
	 * モデルを開いて番号を返す。gpu=false なら CPU（XNNPACK）。
	 * gpu=true なら、まず全部 GPU で開く。だめなら理由を記録して、GPU で動かない演算だけ CPU に回して開く
	 * （速いかどうかは試しで CPU と比べて決める）。
	 */
	@Keep
	public static int open(String path, boolean gpu, int threads) throws Exception {
		return open(path, gpu, threads, 0);
	}

	/** precision: 0 FP16、1 FP16（足し算は FP32）、2 FP32（GPU のときだけ） */
	@Keep
	public static synchronized int open(String path, boolean gpu, int threads, int precision) throws Exception {
		android.util.Log.i("CCM", MARK + " " + new java.io.File(path).getName() + " p" + precision);
		CompiledModel.Options options;
		if (gpu) {
			sLastMixed = false;
			sLastGpuError = "";
			try {
				return mark(add(CompiledModel.create(path, gpuOptions(path, true, precision))), path);
			} catch (Exception strictError) {
				String why = gpuLog();
				sLastGpuError = strictError + (why.isEmpty() ? "" : " / " + why);
				android.util.Log.w("CCM", "LiteRT: 全部GPUでは開けない: " + sLastGpuError);
				try {
					int h = mark(add(CompiledModel.create(path, gpuOptions(path, false, precision))), path);
					sLastMixed = true;
					return h;
				} catch (Exception mixedError) {
					String why2 = gpuLog();
					throw new Exception(strictError.getMessage() + " / 一部CPUでも: " + mixedError.getMessage()
							+ (why2.isEmpty() ? "" : " / log: " + why2), mixedError);
				}
			}
		}
		options = new CompiledModel.Options(Accelerator.CPU);
		options.setCpuOptions(new CompiledModel.CpuOptions(Math.max(1, threads), null, null));
		return add(CompiledModel.create(path, options));
	}

	/**
	 * GPU診断: モデルを開いて（GPU なら全部GPU→だめなら一部CPU）、入力を全部埋めて3回動かし、
	 * "ok 読込Xms 1回目Yms 2回目… [一部CPU（理由）]" / "error: …" を返す。入力の形はモデルから取る。
	 */
	public static String diag(String path, boolean gpu, int threads) {
		return diag(path, gpu, threads, false);
	}

	/** cached: 組み込み結果を保存して2回開く（"読込 1回目→2回目"、2回目が保存から開く速さ） */
	public static String diag(String path, boolean gpu, int threads, boolean cached) {
		long t0 = android.os.SystemClock.uptimeMillis();
		int h = -1;
		StringBuilder sb = new StringBuilder();
		sNoCache = !cached;
		try {
			String firstLoad = "";
			if (cached) {
				int h0 = open(path, gpu, threads);
				firstLoad = (android.os.SystemClock.uptimeMillis() - t0) + "ms→";
				close(h0);
				t0 = android.os.SystemClock.uptimeMillis();
			}
			h = open(path, gpu, threads);
			long load = android.os.SystemClock.uptimeMillis() - t0;
			boolean mixed = gpu && sLastMixed;
			String why = sLastGpuError;
			Model m;
			synchronized (CcmLiteRt.class) {
				m = sModels.get(h);
			}
			int inputs = 0;
			for (TensorBuffer b : m.in) {
				inputs++;
				try {
					float[] v = b.readFloat();
					for (int i = 0; i < v.length; i++) v[i] = ((i * 7919) % 255) / 255f;
					b.writeFloat(v);
				} catch (Exception notFloat) {
					int[] v = b.readInt();
					java.util.Arrays.fill(v, 0);
					b.writeInt(v);
				}
			}
			sb.append("ok 読込").append(firstLoad).append(load).append("ms");
			for (int r = 1; r <= 3; r++) {
				long t = android.os.SystemClock.uptimeMillis();
				m.model.run(m.in, m.out);
				try {
					m.out.get(0).readFloat();
				} catch (Exception notFloat) {
					m.out.get(0).readInt();
				}
				sb.append(" ").append(r).append("回目").append(android.os.SystemClock.uptimeMillis() - t).append("ms");
			}
			if (inputs > 1) sb.append(" 入力").append(inputs);
			if (mixed) sb.append(" 一部CPU（全部GPUは不可: ").append(why.length() > 600 ? why.substring(0, 600) : why).append("）");
			return sb.toString();
		} catch (Throwable e) {
			String msg = e.getMessage() != null ? e.getMessage() : e.toString();
			return "error: " + msg + "（" + (android.os.SystemClock.uptimeMillis() - t0) + "ms）";
		} finally {
			sNoCache = false;
			if (h >= 0) {
				try {
					close(h);
				} catch (Throwable ignored) {
				}
			}
		}
	}

	/** 直近に全部GPUで開けなかった理由（なければ空） */
	@Keep
	public static String lastGpuError() {
		return sLastGpuError;
	}

	/** GPU で開いたモデルの一部が CPU に落ちているか */
	@Keep
	public static boolean lastMixed() {
		return sLastMixed;
	}

	private static int mark(int h, String path) {
		Model m = sModels.get(h);
		m.gpu = true;
		m.name = new java.io.File(path).getName();
		return h;
	}

	private static int add(CompiledModel model) throws Exception {
		Model m = new Model();
		m.model = model;
		m.in = m.model.createInputBuffers();
		m.out = m.model.createOutputBuffers();
		for (int i = 0; i < sModels.size(); i++) {
			if (sModels.get(i) == null) {
				sModels.set(i, m);
				return i;
			}
		}
		sModels.add(m);
		return sModels.size() - 1;
	}

	/** 1枚分を動かす。入力は1つ（float）。出力は全部 float で、大きいものから順につなげて返す。 */
	@Keep
	public static float[] run(int handle, float[] input) throws Exception {
		Model m;
		synchronized (CcmLiteRt.class) {
			m = handle >= 0 && handle < sModels.size() ? sModels.get(handle) : null;
		}
		if (m == null) throw new IllegalStateException("LiteRT model " + handle + " is closed");
		synchronized (m) {
			m.in.get(0).writeFloat(input);
			long waited = m.gpu ? waitUi() : 0;
			long t0 = System.nanoTime();
			m.model.run(m.in, m.out);
			if (m.gpu) note(m, System.nanoTime() - t0, waited);
			float[][] outs = new float[m.out.size()][];
			int total = 0;
			for (int i = 0; i < outs.length; i++) {
				outs[i] = m.out.get(i).readFloat();
				total += outs[i].length;
			}
			Integer[] idx = new Integer[outs.length];
			for (int i = 0; i < idx.length; i++) idx[i] = i;
			Arrays.sort(idx, (a, b) -> Integer.compare(outs[b].length, outs[a].length));
			float[] all = new float[total];
			int at = 0;
			for (Integer i : idx) {
				System.arraycopy(outs[i], 0, all, at, outs[i].length);
				at += outs[i].length;
			}
			return all;
		}
	}

	/**
	 * 入力が複数あるモデル（着色）: 入力と出力を名前で渡す。出力は outNames の順につなげて返す。
	 */
	@Keep
	public static float[] runNamed(int handle, String[] inNames, float[][] inputs, String[] outNames) throws Exception {
		Model m;
		synchronized (CcmLiteRt.class) {
			m = handle >= 0 && handle < sModels.size() ? sModels.get(handle) : null;
		}
		if (m == null) throw new IllegalStateException("LiteRT model " + handle + " is closed");
		synchronized (m) {
			if (m.namedIn == null) {
				m.namedIn = new java.util.HashMap<>();
				m.namedOut = new java.util.HashMap<>();
				for (String n : inNames) m.namedIn.put(n, m.model.createInputBuffer(n, SIGNATURE));
				for (String n : outNames) m.namedOut.put(n, m.model.createOutputBuffer(n, SIGNATURE));
			}
			for (int i = 0; i < inNames.length; i++) {
				TensorBuffer b = m.namedIn.get(inNames[i]);
				if (b == null) throw new IllegalArgumentException("no input " + inNames[i]);
				b.writeFloat(inputs[i]);
			}
			long waited = m.gpu ? waitUi() : 0;
			long t0 = System.nanoTime();
			m.model.run(m.namedIn, m.namedOut, SIGNATURE);
			if (m.gpu) note(m, System.nanoTime() - t0, waited);
			float[][] outs = new float[outNames.length][];
			int total = 0;
			for (int i = 0; i < outNames.length; i++) {
				outs[i] = m.namedOut.get(outNames[i]).readFloat();
				total += outs[i].length;
			}
			float[] all = new float[total];
			int at = 0;
			for (float[] o : outs) {
				System.arraycopy(o, 0, all, at, o.length);
				at += o.length;
			}
			return all;
		}
	}

	@Keep
	public static synchronized void close(int handle) {
		if (handle < 0 || handle >= sModels.size()) return;
		Model m = sModels.get(handle);
		sModels.set(handle, null);
		if (m == null) return;
		synchronized (m) {
			for (TensorBuffer b : m.in) b.close();
			for (TensorBuffer b : m.out) b.close();
			if (m.namedIn != null) for (TensorBuffer b : m.namedIn.values()) b.close();
			if (m.namedOut != null) for (TensorBuffer b : m.namedOut.values()) b.close();
			m.model.close();
		}
	}
}
