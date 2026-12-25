package src.comitton.jni;

import android.app.Activity;
import android.app.AlertDialog;
import android.content.Context;
import android.content.Intent;
import android.net.Uri;
import android.os.SystemClock;
import android.widget.TextView;
import android.widget.Toast;

import java.io.BufferedReader;
import java.io.File;
import java.io.InputStreamReader;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.Locale;
import java.util.Map;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * 「GPU診断」: 全モデル × 全方式（CPU標準・XNNPACK・NNAPI・LiteRT GPU/CPU）と、GPU の演算1つずつの小さなモデルを、
 * 試しのプロセス（:ccmtrial）で1つずつ動かして、読み込みと1回あたりの時間を測る。落ちても本体は落ちない
 * （落ちた項目は「crash」、長すぎる項目は「timeout」にして残りを続ける）。終わったら結果を1つのテキストにして共有の画面を出す。
 */
public final class CcmDiag {
	private CcmDiag() {
	}

	/** 1項目の時間の上限。GPU・NNAPI の組み込みは長いことがある */
	private static final long ITEM_LIMIT_MS = 180_000;

	/** 着色の答え合わせは CPU で1枚＋GPU 3通り×2回の読み込みなので長い */
	private static long limitMs(String item) {
		return item != null && (item.startsWith("gpu:acc:") || item.startsWith("gpu:v6:")) ? 720_000 : ITEM_LIMIT_MS;
	}

	private static final String[][] MODELS = {
			{"color", "着色"}, {"rt640", "人物640"}, {"tagger", "表情"}, {"letters", "擬音"},
	};
	/** 診断用 LiteRT モデル（assets/ccm-diag）の名前の頭 → 表示名。enc は人物640の前半 */
	private static final String[][] DG_MODELS = {
			{"enc", "人物640前半"}, {"letters", "擬音"}, {"color", "着色"}, {"tagger", "表情"},
	};
	/** attention の書き換え方（gpu_variants.py）。orig は元のまま */
	private static final String[][] FORMS = {
			{"mul", "×1を挟む"}, {"manual", "softmax手組み"}, {"tr", "転置で掛ける"}, {"orig", "元のまま"},
	};
	/** 診断3 のモデルの部品（名前の後ろ） */
	private static final String[] PARTS = {
			"orig-seg", "before", "after", "p1", "p2", "p3", "p4", "p5", "p6", "p7", "orig", "manual",
	};
	/** 小さな attention 試験（入力 1x64x64x8）の並び */
	private static final String[] ATTN = {
			"reduce_max", "exp", "reduce_sum", "softmax-256", "qk-softmax", "softmax-v",
			"attn-same", "attn-qkv", "attn-noscale", "attn-qkv-mul", "attn-qkv-manual", "attn-qkv-tr",
			"attn-heads", "attn-heads-mul", "attn-heads-manual", "attn-heads-tr",
	};

	private static volatile boolean sCancel = false;
	private static volatile Thread sThread;

	static File dir(Context context) {
		return new File(context.getApplicationContext().getFilesDir(), "ccm-diag");
	}

	static String fileName(String item) {
		return item.replaceAll("[^A-Za-z0-9._-]", "_") + ".txt";
	}

	/**
	 * 測る項目（"方式:モデル"、"gpu:dg:名前" は診断用 LiteRT モデル）。小さい試験 → attention 部分だけ → いつもの ONNX →
	 * attention の前後 → モデル丸ごと（大きく落ちやすいので最後）の順
	 */
	private static ArrayList<String> items(Context app, boolean quick) {
		java.util.HashSet<String> have = new java.util.HashSet<>();
		try {
			String[] names = app.getAssets().list("ccm-diag");
			if (names != null) {
				for (String n : names) {
					if (n.endsWith(".tfdiag")) have.add(n.substring(0, n.length() - ".tfdiag".length()));
				}
			}
		} catch (Exception ignored) {
		}
		ArrayList<String> list = new ArrayList<>();
		File dir = CallCcmLibrary.modelDir();
		// 着色 GPU の答え合わせ（細かさ3通り、それぞれ2回開いて2回目は保存したプログラムから）と、人物GPUの2回開き
		// 自分の V6 の GPU 版（端末で変換したもの）があれば、その答え合わせを先に
		File user = CcmModels.userModel(app);
		if (user != null && CallCcmLibrary.v6GpuTarget(user).isFile()) list.add("gpu:v6:" + user.getAbsolutePath());
		if (dir != null && new File(dir, CallCcmLibrary.gpuFile("color")).isFile()) list.add("gpu:acc:color");
		if (dir != null && new File(dir, CallCcmLibrary.gpuFile("rt640")).isFile()) list.add("gpu:pmc:rt640");
		if (dir != null && new File(dir, CallCcmLibrary.gpuFile("tagger")).isFile()) list.add("gpu:pmc:tagger");
		if (quick) return list;
		// 本番の GPU モデル（実物の重み）と、比べる CPU
		for (String[] g : CallCcmLibrary.GPU_MODELS) {
			if (dir != null && new File(dir, g[1]).isFile()) list.add("gpu:pm:" + g[0]);
		}
		list.add("xnnpack:color");
		list.add("cpu:rt640");
		for (String a : ATTN) {
			if (have.contains(a)) list.add("gpu:dg:" + a);
		}
		// GPU診断3: 形を全部固定・シグネチャなしの版。attention 部分・前・後ろ・先頭から k/8・丸ごと（元・手組み）
		for (String[] m : DG_MODELS) {
			for (String part : PARTS) {
				if (have.contains(m[0] + "-" + part)) list.add("gpu:dg:" + m[0] + "-" + part);
			}
		}
		return list;
	}

	public static boolean running() {
		Thread t = sThread;
		return t != null && t.isAlive();
	}

	/** ボタンから。進み具合の窓を出して裏で回し、終わったら共有の画面を出す */
	public static void start(Activity activity) {
		start(activity, false);
	}

	/**
	 * adb から: am start -n パッケージ/src.comitton.fileview.FileSelectActivity --es ccm_gpu_diag quick（または full）。
	 * モデルの準備を待ってから始める。結果は外部キャッシュの ccm-log/gpu-diag-latest.txt にも置く
	 */
	public static void fromIntent(final Activity activity, android.content.Intent intent) {
		final String mode = intent != null ? intent.getStringExtra("ccm_gpu_diag") : null;
		if (mode == null) return;
		intent.removeExtra("ccm_gpu_diag");
		android.util.Log.i("CCM", "GPU診断をadbから: " + mode);
		new Thread(() -> {
			for (int i = 0; i < 300 && !(CallCcmLibrary.isLoaded() && CallCcmLibrary.modelDir() != null); i++) {
				try {
					Thread.sleep(1000);
				} catch (InterruptedException e) {
					return;
				}
			}
			activity.runOnUiThread(() -> {
				if (!activity.isFinishing()) start(activity, !"full".equals(mode));
			});
		}, "ccm-gpu-diag-wait").start();
	}

	public static void start(Activity activity, boolean quick) {
		final Context app = activity.getApplicationContext();
		final File modelDir = CallCcmLibrary.modelDir();
		if (!CallCcmLibrary.isLoaded() || modelDir == null) {
			Toast.makeText(activity, CcmModels.t("モデルの準備がまだです。少し待ってからもう一度押してください", "The models are not ready yet. Wait a little, then press again", "模型尚未准备好。请稍候再按一次"), Toast.LENGTH_LONG).show();
			return;
		}
		if (running()) {
			Toast.makeText(activity, CcmModels.t("GPU診断はもう動いています", "The GPU check is already running", "GPU诊断已在运行"), Toast.LENGTH_SHORT).show();
			return;
		}
		final ArrayList<String> items = items(app, quick);
		final TextView tv = new TextView(activity);
		tv.setPadding(48, 32, 48, 16);
		tv.setTextSize(14);
		src.comitton.dialog.CcmUi.dark(tv, true);
		tv.setText(CcmModels.t("準備中…", "Preparing…", "准备中…"));
		final AlertDialog dialog = new AlertDialog.Builder(activity)
				.setCustomTitle(src.comitton.dialog.CcmUi.title(activity, CcmModels.t("GPU診断", "GPU check", "GPU诊断")))
				.setView(tv)
				.setCancelable(false)
				.setNegativeButton(CcmModels.t("中止", "Stop", "停止"), (d, w) -> {
					sCancel = true;
					killTrial(app);
				})
				.show();
		sCancel = false;
		sThread = new Thread(() -> {
			String report;
			try {
				report = run(app, modelDir, items, text -> activity.runOnUiThread(() -> tv.setText(text)));
			} catch (Throwable t) {
				report = "GPU診断が途中で止まりました: " + t;
			}
			final String text = report;
			activity.runOnUiThread(() -> {
				try {
					dialog.dismiss();
				} catch (Exception ignored) {
				}
				if (activity.isFinishing() || activity.isDestroyed()) return;
				share(activity, text);
			});
		}, "ccm-gpu-diag");
		sThread.start();
	}

	private interface Progress {
		void show(String text);
	}

	private static void killTrial(Context app) {
		int pid = CallCcmLibrary.trialPid(app);
		if (pid > 0) android.os.Process.killProcess(pid);
	}

	private static String run(Context app, File modelDir, ArrayList<String> items, Progress progress) throws InterruptedException {
		CallCcmLibrary.sDiagRunning = true;
		long begin = SystemClock.uptimeMillis();
		String busyBefore = busy();
		LinkedHashMap<String, String> crashes = new LinkedHashMap<>();
		boolean pausedOk = false;
		try {
			// いつもの試しが動いていれば止めて診断を優先する（待たない。止めた試しは診断のあとでやり直す）
			if (CallCcmLibrary.trialWatchAlive() || CallCcmLibrary.trialRunning(app)) {
				progress.show(CcmModels.t("いつもの試しを止めています…", "Stopping the usual trials…", "正在停止平常的试运行…"));
				CallCcmLibrary.stopTrialsForDiag(app);
			}
			// 裏の着色・動きの解析を止めて、いま動いている1件が終わるのを待つ（重なると CPU の時間が倍になる）
			CallCcmLibrary.setPaused(true);
			for (int i = 0; i < 120 && CallCcmLibrary.busy() && !sCancel; i++) {
				progress.show(CcmModels.t("裏の解析が一区切りつくのを待っています…（", "Waiting for background analysis to pause… (", "正在等待后台分析告一段落…（") + (i / 2) + CcmModels.t("秒）", " s)", "秒）"));
				Thread.sleep(500);
			}
			pausedOk = !CallCcmLibrary.busy();
			File out = dir(app);
			File[] old = out.listFiles();
			if (old != null) {
				for (File f : old) {
					//noinspection ResultOfMethodCallIgnored
					f.delete();
				}
			}
			if (!out.exists() && !out.mkdirs()) return "診断の置き場所を作れません";
			int threads = CallCcmLibrary.threads(app);
			for (int round = 0; round < items.size() + 2 && !sCancel; round++) {
				ArrayList<String> left = new ArrayList<>();
				for (String it : items) {
					if (!new File(out, fileName(it)).isFile()) left.add(it);
				}
				if (left.isEmpty()) break;
				Intent intent = new Intent(app, CcmTrialService.class);
				intent.putExtra(CcmTrialService.EXTRA_DIR, modelDir.getAbsolutePath());
				intent.putExtra(CcmTrialService.EXTRA_WHICH, left.toArray(new String[0]));
				intent.putExtra(CcmTrialService.EXTRA_THREADS, threads);
				intent.putExtra(CcmTrialService.EXTRA_DIAG, true);
				app.startService(intent);
				for (int i = 0; i < 20 && !CallCcmLibrary.trialRunning(app); i++) {
					Thread.sleep(500);
				}
				String current = null;
				long currentSince = SystemClock.uptimeMillis();
				while (CallCcmLibrary.trialRunning(app) && !sCancel) {
					Thread.sleep(500);
					String now = null;
					for (String it : left) {
						if (new File(out, fileName(it) + ".try").isFile()) {
							now = it;
							break;
						}
					}
					if (now != null && !now.equals(current)) {
						current = now;
						currentSince = SystemClock.uptimeMillis();
					}
					int done = 0;
					for (String it : items) {
						if (new File(out, fileName(it)).isFile()) done++;
					}
					long sec = (SystemClock.uptimeMillis() - currentSince) / 1000;
					progress.show(CcmModels.t("GPU診断中 ", "Checking the GPU ", "GPU诊断中 ") + done + "/" + items.size() + "\n"
							+ (current != null ? CcmModels.t(label(current), current, current) + CcmModels.t("（", " (", "（") + sec + CcmModels.t("秒）", " s)", "秒）") : "") + "\n\n"
							+ CcmModels.t("全部で5分ほどかかります。終わると共有の画面が出ます。\nこの画面のままお待ちください。", "This takes about 5 minutes. A share screen opens when it is done.\nPlease keep this screen open.", "全部约需5分钟。结束后会出现分享画面。\n请停留在此画面等待。"));
					if (current != null && SystemClock.uptimeMillis() - currentSince > limitMs(current)) {
						File trying = new File(out, fileName(current) + ".try");
						String stage = CallCcmLibrary.readText(trying);
						killTrial(app);
						for (int i = 0; i < 20 && CallCcmLibrary.trialRunning(app); i++) {
							Thread.sleep(250);
						}
						CallCcmLibrary.writeText(new File(out, fileName(current)), "timeout: " + (limitMs(current) / 1000) + "秒で終わらない（" + oneLine(stage) + "）");
						//noinspection ResultOfMethodCallIgnored
						trying.delete();
					}
				}
				Thread.sleep(300);
				// 試しのプロセスが消えて .try が残っている = その項目で落ちた
				for (String it : left) {
					File trying = new File(out, fileName(it) + ".try");
					if (trying.isFile()) {
						String stage = CallCcmLibrary.readText(trying);
						String sum = stage == null ? "" : CcmCrashInfo.summary(stage);
						CallCcmLibrary.writeText(new File(out, fileName(it)), sCancel ? "中止" : "crash: " + oneLine(sum));
						if (!sCancel) crashes.put(it, stage == null ? "" : stage);
						//noinspection ResultOfMethodCallIgnored
						trying.delete();
					}
				}
			}
		} finally {
			CallCcmLibrary.setPaused(false);
			CallCcmLibrary.sDiagRunning = false;
		}
		String report = report(app, items, crashes, SystemClock.uptimeMillis() - begin, busyBefore + (pausedOk ? "（診断中は止めた）" : "（止めきれず重なった）"), busy());
		CallCcmLibrary.log(CallCcmLibrary.LOG_INFO, "GPU診断が終わりました（" + items.size() + "項目）");
		// 普段の試しはそのまま（診断の結果で方式は変えない）
		CallCcmLibrary.startXnnTrials(app);
		return report;
	}

	private static String busy() {
		int[] g = CallCcmLibrary.gauge();
		int m = CallCcmLibrary.motionPending();
		return "動きの解析待ち " + m + (g != null && g.length > 0 ? "・ゲージ " + java.util.Arrays.toString(g) : "");
	}

	private static String oneLine(String s) {
		if (s == null) return "";
		s = s.trim().replace("\n", " / ");
		return s.length() > 400 ? s.substring(0, 400) + "…" : s;
	}

	private static String label(String item) {
		String[] p = item.split(":", 2);
		String what = p.length > 1 ? p[1] : "";
		boolean dg = what.startsWith("dg:");
		if (what.startsWith("v6:")) return "自分のV6の答え合わせ（端末で変換したGPU版、FP16 / FP16+FP32計算）";
		if (what.startsWith("acc:")) return "着色の答え合わせ（GPUの細かさ FP16 / FP16+FP32計算 / FP32、各2回読み込み）";
		if (what.startsWith("pmc:")) {
			// 人物640は前半だけが GPU 用モデル。表情などはそのモデルの名前を出す
			what = what.substring(4);
			for (String[] m : MODELS) {
				if (m[0].equals(what)) what = m[1];
			}
			return what + ("人物640".equals(what) ? "前半" : "") + "（本番のGPU用モデル、保存したプログラムあり・2回読み込み） / LiteRT GPU";
		}
		if (what.startsWith("pm:")) {
			what = what.substring(3);
			for (String[] m : MODELS) {
				if (m[0].equals(what)) what = m[1];
			}
			return what + "（本番のGPU用モデル） / LiteRT GPU";
		}
		String method = p[0].equals("gpu") ? "LiteRT GPU" : p[0].equals("cpu") ? (dg ? "LiteRT CPU" : "CPU標準")
				: p[0].equals("xnnpack") ? "XNNPACK" : p[0].equals("nnapi") ? "NNAPI" : p[0];
		if (dg) {
			what = dgLabel(what.substring(3));
		} else {
			for (String[] m : MODELS) {
				if (m[0].equals(what)) what = m[1];
			}
		}
		return what + " / " + method;
	}

	private static String dgLabel(String name) {
		for (String[] m : DG_MODELS) {
			if (!name.startsWith(m[0] + "-")) continue;
			String rest = name.substring(m[0].length() + 1);
			if (rest.matches("p[1-7]")) return m[1] + " 先頭から" + rest.substring(1) + "/8";
			if (rest.equals("before")) return m[1] + "（attentionより前）";
			if (rest.equals("after")) return m[1] + "（attentionより後ろ）";
			boolean seg = rest.endsWith("-seg");
			if (seg) rest = rest.substring(0, rest.length() - 4);
			for (String[] f : FORMS) {
				if (f[0].equals(rest)) rest = f[1];
			}
			return m[1] + (seg ? "のattention部分 " : "丸ごと ") + rest;
		}
		return "試験 " + name;
	}

	/** 1件の結果を短く: 2・3回目の速いほうの ms、または 落ちる・時間切れ・失敗 */
	private static String brief(String r) {
		if (r == null) return "未";
		if (r.startsWith("ok")) return steady(r) + "ms" + (r.contains("一部CPU") ? "(一部CPU)" : "");
		if (r.startsWith("crash")) return "落ちる";
		if (r.startsWith("timeout")) return "時間切れ";
		if (r.startsWith("cpu")) return "載らず";
		return "失敗";
	}

	private static final Pattern RUN = Pattern.compile("(\\d+)回目(\\d+)ms");

	/** 2回目・3回目のうち速いほう（1回目は準備込みで遅いことがある）。測れていなければ -1 */
	private static long steady(String result) {
		if (result == null || !(result.startsWith("ok") || result.startsWith("cpu"))) return -1;
		Matcher m = RUN.matcher(result);
		long best = -1, first = -1;
		while (m.find()) {
			int n = Integer.parseInt(m.group(1));
			long ms = Long.parseLong(m.group(2));
			if (n == 1) first = ms;
			else if (best < 0 || ms < best) best = ms;
		}
		return best >= 0 ? best : first;
	}

	private static String report(Context app, ArrayList<String> items, Map<String, String> crashes, long totalMs, String busyBefore, String busyAfter) {
		File out = dir(app);
		StringBuilder b = new StringBuilder();
		b.append("ComittoNxX-CCMver GPU診断 ").append(CcmCrashInfo.now("yyyy-MM-dd HH:mm:ss"))
				.append("（").append(totalMs / 1000).append("秒）\n\n");
		b.append(CcmCrashInfo.deviceInfo(app));
		b.append("[設定] 実行方式 ").append(CallCcmLibrary.accel(app) == 0 ? "CPU標準" : CallCcmLibrary.accelName(app))
				.append("・スレッド ").append(CallCcmLibrary.threads(app)).append("（自動なら ").append(CallCcmLibrary.autoThreads()).append("）\n");
		b.append("いつもの試しの結果: ").append(CallCcmLibrary.xnnSummary(app)).append("\n");
		b.append("裏の処理（始め）: ").append(busyBefore).append("\n裏の処理（終わり）: ").append(busyAfter).append("\n");
		String[] libs = {"/vendor/lib64/libOpenCL.so", "/system/vendor/lib64/libOpenCL.so", "/vendor/lib64/egl/libGLES_mali.so",
				"/vendor/lib64/egl/libGLESv2_adreno.so", "/vendor/lib64/libvulkan.so", "/system/lib64/libvulkan.so"};
		b.append("GPUのライブラリ: ");
		for (String l : libs) {
			File f = new File(l);
			b.append(f.getName()).append(f.exists() ? "あり " : "なし ");
		}
		b.append("\n\n");

		// モデルごとの一番速い方式
		b.append("[まとめ: 1ページあたり（2・3回目の速いほう）]\n");
		for (String[] m : MODELS) {
			StringBuilder row = new StringBuilder();
			String best = null;
			long bestMs = Long.MAX_VALUE;
			for (String method : new String[]{"cpu", "xnnpack", "nnapi", "gpu"}) {
				String it = method.equals("gpu") ? "gpu:pm:" + m[0] : method + ":" + m[0];
				if (!items.contains(it)) continue;
				String r = CallCcmLibrary.readText(new File(out, fileName(it)));
				long ms = steady(r);
				String name = label(it).replaceFirst("^.* / ", "");
				row.append(name).append(" ");
				if (r == null) row.append("未");
				else if (r.startsWith("ok")) row.append(ms).append("ms");
				else if (r.startsWith("cpu")) row.append("載らず");
				else if (r.startsWith("crash")) row.append("落ちる");
				else if (r.startsWith("timeout")) row.append("時間切れ");
				else row.append("失敗");
				row.append("・");
				if (r != null && r.startsWith("ok") && ms >= 0 && ms < bestMs) {
					bestMs = ms;
					best = name;
				}
			}
			if (row.length() == 0) continue;
			row.setLength(row.length() - 1);
			b.append(m[1]).append(": ").append(best != null ? "最速 " + best + " " + bestMs + "ms" : "最速なし").append("（").append(row).append("）\n");
		}
		b.append("\n[LiteRT GPU（形を固定した試験モデル。重みは試験用の値なので速さと載るかだけ）]\n");
		for (String[] m : DG_MODELS) {
			StringBuilder row = new StringBuilder();
			for (String part : PARTS) {
				String it = "gpu:dg:" + m[0] + "-" + part;
				if (!items.contains(it)) continue;
				String name = part.equals("orig-seg") ? "attention部分" : part.equals("before") ? "前" : part.equals("after") ? "後ろ"
						: part.equals("orig") ? "丸ごと" : part.equals("manual") ? "丸ごと手組み" : part.substring(1) + "/8";
				row.append(name).append(" ").append(brief(CallCcmLibrary.readText(new File(out, fileName(it))))).append("・");
			}
			if (row.length() == 0) continue;
			row.setLength(row.length() - 1);
			b.append(m[1]).append(": ").append(row).append("\n");
		}
		StringBuilder ops = new StringBuilder();
		for (String a : ATTN) {
			String it = "gpu:dg:" + a;
			if (items.contains(it)) ops.append(a).append(" ").append(brief(CallCcmLibrary.readText(new File(out, fileName(it))))).append("・");
		}
		if (ops.length() > 0) {
			ops.setLength(ops.length() - 1);
			b.append("小さな試験: ").append(ops).append("\n");
		}
		b.append("\n");

		b.append("[全部の結果]\n");
		for (String it : items) {
			String r = CallCcmLibrary.readText(new File(out, fileName(it)));
			b.append(label(it)).append(": ").append(r == null ? "未（中止）" : r).append("\n");
		}
		b.append("\n");
		if (!crashes.isEmpty()) {
			b.append("[落ちた項目の手順と場所]\n");
			for (Map.Entry<String, String> e : crashes.entrySet()) {
				b.append("== ").append(label(e.getKey())).append(" ==\n").append(e.getValue().trim()).append("\n");
			}
			b.append("\n");
		}
		b.append(CcmCrashInfo.exitInfo(app, 6, true));
		b.append("[logcat（診断のプロセス、GPU・LiteRT・ONNX 関係）]\n").append(trialLogcat(app, 250));
		return b.toString();
	}

	/** 本体のプロセスの行は除いて（本のファイル名が入ることがある）、試しのプロセスの GPU 関係の行だけ */
	private static String trialLogcat(Context app, int lines) {
		StringBuilder b = new StringBuilder();
		Process p = null;
		String me = " " + android.os.Process.myPid() + " ";
		try {
			p = new ProcessBuilder("logcat", "-d", "-v", "threadtime", "-t", "6000").redirectErrorStream(true).start();
			java.util.ArrayDeque<String> keep = new java.util.ArrayDeque<>();
			try (BufferedReader r = new BufferedReader(new InputStreamReader(p.getInputStream(), StandardCharsets.UTF_8))) {
				String line;
				while ((line = r.readLine()) != null) {
					if (line.length() > 30 && line.substring(18, Math.min(line.length(), 32)).contains(me)) continue;
					String l = line.toLowerCase(Locale.ROOT);
					if (!(l.contains("litert") || l.contains("tflite") || l.contains("gpu") || l.contains("opencl") || l.contains("drift")
							|| l.contains("nnapi") || l.contains("neuralnetworks") || l.contains("xnnpack") || l.contains("onnx")
							|| line.contains("GPU診断") || line.contains(" DEBUG") || line.contains(" libc ") || l.contains("fatal"))) {
						continue;
					}
					keep.addLast(line);
					if (keep.size() > lines) keep.removeFirst();
				}
			}
			for (String l : keep) b.append(l).append("\n");
		} catch (Throwable t) {
			b.append("logcat を読めません: ").append(t).append("\n");
		} finally {
			if (p != null) p.destroy();
		}
		return b.toString();
	}

	private static void share(Activity activity, String text) {
		final Context app = activity.getApplicationContext();
		File dir = new File(app.getExternalCacheDir() != null ? app.getExternalCacheDir() : app.getCacheDir(), "ccm-log");
		//noinspection ResultOfMethodCallIgnored
		dir.mkdirs();
		File file = new File(dir, "ComittoNxX-CCMver-GPU診断-" + CcmCrashInfo.now("MMdd-HHmmss") + ".txt");
		CallCcmLibrary.writeText(file, text);
		CallCcmLibrary.writeText(new File(dir, "gpu-diag-latest.txt"), text);
		android.util.Log.i("CCM", "GPU診断の結果: " + file.getAbsolutePath());
		try {
			Uri uri = androidx.core.content.FileProvider.getUriForFile(app, app.getPackageName() + ".provider", file);
			Intent send = new Intent(Intent.ACTION_SEND);
			send.setType("text/plain");
			send.putExtra(Intent.EXTRA_STREAM, uri);
			send.putExtra(Intent.EXTRA_SUBJECT, file.getName());
			send.addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION);
			activity.startActivity(Intent.createChooser(send, CcmModels.t("GPU診断の結果を共有", "Share the GPU check result", "分享GPU诊断结果")));
		} catch (Throwable t) {
			Intent send = new Intent(Intent.ACTION_SEND);
			send.setType("text/plain");
			send.putExtra(Intent.EXTRA_TEXT, text.length() > 90000 ? text.substring(0, 90000) : text);
			activity.startActivity(Intent.createChooser(send, CcmModels.t("GPU診断の結果を共有", "Share the GPU check result", "分享GPU诊断结果")));
		}
	}
}
