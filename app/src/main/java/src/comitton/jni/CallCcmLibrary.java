package src.comitton.jni;

import android.content.Context;
import android.content.SharedPreferences;
import android.content.res.AssetFileDescriptor;
import android.content.res.AssetManager;
import android.graphics.Bitmap;
import android.util.Log;

import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;

/**
 * ComiColorMate 着色コア (Rust: ccm-core, libccm_core.so) への入口。
 *
 * ページの着色そのものは native の拡大縮小処理 (ImageColorize.cpp) から呼ばれるので、
 * Java 側はモデルフォルダの指定と状態の取得だけを行う。
 *
 * v0.4.1: 大きいモデルは APK に入れず、初めて使うときにダウンロードする（CcmModels）。
 * 小さいファイル（null-tokens.bin など）だけ APK に入れて、初回起動時にアプリ内へ展開する。
 * 着色モデルがまだ無い間はページを白黒のまま出す。
 */
public class CallCcmLibrary {
	private static final String TAG = "CallCcmLibrary";
	private static boolean sLoaded = false;
	private static String sLang = "";	// 着色コアに渡した言語

	static {
		load();
	}

	/** libcomitton.so より先に読み込む（ImageColorize.cpp が dlopen で同じものを掴む）。 */
	public static synchronized boolean load() {
		if (!sLoaded) {
			try {
				System.loadLibrary("ccm_core");
				sLoaded = true;
				syncLang();
				try {
					nativeInitLiteRt(CcmLiteRt.class);
				} catch (Throwable e) {
					Log.w(TAG, "LiteRT: " + e);
				}
			} catch (UnsatisfiedLinkError e) {
				Log.w(TAG, "libccm_core.so is not packaged: " + e.getMessage());
			}
		}
		return sLoaded;
	}

	/** 着色コアが作る文（状態・エラー）も端末の言語にする。言語の設定は使っている間に変わることがある。 */
	private static void syncLang() {
		String lang = java.util.Locale.getDefault().getLanguage();
		if (!sLoaded || lang.equals(sLang)) return;
		try {
			nativeSetLang(lang);
			sLang = lang;
		} catch (Throwable e) {
			Log.w(TAG, "nativeSetLang: " + e);
		}
	}

	private static native void nativeSetLang(String code);

	public static boolean isLoaded() {
		return sLoaded;
	}

	private static native void nativeSetModelDir(String dir, int threads);
	private static native void nativeInitLiteRt(Class<?> liteRt);

	/** LiteRT の GPU が作ったプログラムを置く場所（2回目から速く開く） */
	static void setLiteRtCache(Context context) {
		File d = new File(context.getApplicationContext().getCacheDir(), "litert-gpu");
		if (d.isDirectory() || d.mkdirs()) CcmLiteRt.sCacheDir = d.getAbsolutePath();
	}
	private static native String nativeStatus();
	private static native String nativeVersion();
	private static native int nativeColorizeBitmap(Bitmap bitmap);
	private static native String nativeStats();
	private static native void nativeSetSizes(int guided, int small);
	private static native void nativeSetBook(String refFile);
	private static native boolean nativeHasReference();
	private static native boolean nativeTakeReferenceChanged();
	private static native int nativeLearnReference(Bitmap bitmap);
	private static native int nativePickReference(String refFile, Bitmap bitmap);
	private static native boolean nativeUnpickReference(String refFile);
	private static native boolean nativeHasPicked();
	private static native void nativePreload();
	private static native String nativeLastError();
	private static native String nativeRecentLog();
	private static native void nativeLog(int prio, String msg);
	private static native int nativeMotionPending();
	private static native int[] nativeGauge();
	static native void nativeTrialBegin(String path);
	static native void nativeTrialEnd();
	private static native void nativeSetRunConfig(int threads, int accel, boolean spin);	// accel: 0 CPU, 1 XNNPACK, 2 NNAPI
	private static native void nativeSetCache(String dir, int limitMb);
	private static native void nativeClearCache();
	private static native int nativeClearSaved(String refFile, String colorDir, String motionDir, boolean color, boolean motion);
	private static native void nativeSetRedo(boolean on);
	private static native void nativeRedoMotionPage(int page);
	private static native int nativeCacheUsedMb();
	private static native void nativeSetPaused(boolean on);
	private static native boolean nativeBusy();
	private static native void nativeMotionConfig(int mode, int threads, int xnnpack, String cacheDir);
	private static native void nativeSetColoring(boolean on);
	static native String nativeXnnTrial(String dir, String which, int threads, int guided, int small);
	private static native void nativeSetDiagPath(String path);
	private static native void nativeGifBegin();
	private static native void nativeGifCancel();
	private static native int nativeGifAdd(Bitmap bitmap, int x, int y, int w, int h, boolean rotated, long timeMs);
	private static native String nativeGifFinish(String path);
	private static native int nativeMotionDraw(Bitmap bitmap, int page, int half, int dl, int dt, int w, int h, boolean rotated, long timeMs, boolean reuse);
	private static native void nativeMotionRotated(boolean on);
	private static native void nativeMotionOptions(String spec);
	private static native void nativeRetryLoad();
	private static native void nativeSetUserModel(String path);
	private static native String nativeProbeModel(String path);
	private static native String nativeV6MakeGpu(String onnx, String template, String out);
	private static native int nativeV6Progress();

	// ccm-core の結果コード（ccm-core/src/lib.rs と同じ）
	public static final int RESULT_ERROR = -1;
	public static final int RESULT_MODEL = 0;
	public static final int RESULT_DUMMY = 1;
	public static final int RESULT_SKIPPED = 2;
	public static final int RESULT_BUSY = 3;
	public static final int RESULT_NOT_READY = 4;

	// ログの重要度（android.util.Log と同じ値）
	public static final int LOG_DEBUG = 3;
	public static final int LOG_INFO = 4;
	public static final int LOG_WARN = 5;
	public static final int LOG_ERROR = 6;

	/** logcat のタグ。adb logcat -s CCM で読める */
	public static final String LOG_TAG = "CCM";

	/**
	 * 推論のロックを待つ可能性がある呼び出し（モデル読み込み・推論サイズ・本の切替・表紙の学習）はすべてここで順に実行する。
	 * UIスレッドからは着色エンジンを待つ呼び出しをしない。
	 */
	private static final java.util.concurrent.ExecutorService BG =
			java.util.concurrent.Executors.newSingleThreadExecutor(r -> {
				Thread t = new Thread(r, "ccm-bg");
				t.setPriority(Thread.MIN_PRIORITY);
				return t;
			});

	public static void runInBackground(Runnable r) {
		BG.execute(() -> {
			try {
				r.run();
			} catch (Throwable e) {
				log(LOG_ERROR, CcmModels.t("裏処理でエラー: ", "Error in the background: ", "后台处理出错: ") + e);
			}
		});
	}

	/** logcat（タグ CCM）とアプリ内のログに1行書く。 */
	public static void log(int prio, String msg) {
		if (sLoaded) {
			try {
				nativeLog(prio, msg);
				return;
			} catch (Throwable ignored) {
			}
		}
		Log.println(prio, LOG_TAG, msg);
	}

	/** 直近の警告・エラー（時刻つき）。無ければ空文字。 */
	public static String lastError() {
		if (sPrepareError != null) return CcmModels.t("モデルの準備に失敗: ", "Could not prepare the models: ", "模型准备失败: ") + sPrepareError;
		return sLoaded ? nativeLastError() : "";
	}

	/** アプリ内のログ（古い順、最大60行）。 */
	public static String recentLog() {
		return sLoaded ? nativeRecentLog() : "";
	}

	/** モデルを裏で読み込む（展開が終わるのを待ってから）。着色をオンにしたときに呼ぶ。 */
	public static void preloadAsync() {
		if (!load()) return;
		runInBackground(() -> {
			for (int i = 0; i < 600 && sPreparing; i++) {
				try {
					Thread.sleep(200);
				} catch (InterruptedException e) {
					return;
				}
			}
			if (sPrepareError == null) {
				nativePreload();
			}
		});
	}

	// ---------------------------------------------------------------- 診断（UI停止の見張り・落ちたときの記録）

	private static File sDiagFile;
	private static Thread sWatchdog;
	private static volatile long sPong;

	/**
	 * UIスレッドが止まっていないかを見張る。3秒以上応答が無ければ、そのときのUIスレッドの場所を
	 * logcat とアプリ内ログ、files/ccm-diag.txt に書く（固まって操作できなくても、次に開いたときに見られる）。
	 * 落ちたときの例外も同じファイルに残す。
	 */
	public static synchronized void startDiagnostics(Context context) {
		final Context app = context.getApplicationContext();
		sDiagFile = new File(app.getFilesDir(), "ccm-diag.txt");
		final Thread.UncaughtExceptionHandler prev = Thread.getDefaultUncaughtExceptionHandler();
		if (!(prev instanceof CrashRecorder)) {
			Thread.setDefaultUncaughtExceptionHandler(new CrashRecorder(prev));
		}
		if (sWatchdog != null && sWatchdog.isAlive()) return;
		final android.os.Handler main = new android.os.Handler(android.os.Looper.getMainLooper());
		sPong = android.os.SystemClock.uptimeMillis();
		sWatchdog = new Thread(() -> {
			long stallStart = 0;
			boolean reported = false;
			long lastLoop = android.os.SystemClock.uptimeMillis();
			android.app.ActivityManager.RunningAppProcessInfo me = new android.app.ActivityManager.RunningAppProcessInfo();
			while (!Thread.currentThread().isInterrupted()) {
				main.post(() -> sPong = android.os.SystemClock.uptimeMillis());
				try {
					Thread.sleep(1000);
				} catch (InterruptedException e) {
					return;
				}
				long now = android.os.SystemClock.uptimeMillis();
				// v0.4.1: 裏に回っている間（画面に出ていない・プロセスごと止められていた）は UI 停止に数えない
				boolean frozen = now - lastLoop > 2500;	// 見張り自身も止められていた
				lastLoop = now;
				boolean background = false;
				try {
					android.app.ActivityManager.getMyMemoryState(me);
					background = me.importance > android.app.ActivityManager.RunningAppProcessInfo.IMPORTANCE_FOREGROUND;
				} catch (Throwable ignored) {
				}
				if (frozen || background) {
					sPong = now;
					if (reported) {
						reported = false;
						String msg = "UIの見張り: 裏に回ったので止まっていた時間は数えない";
						log(LOG_INFO, msg);
						appendDiag(msg);
					}
					continue;
				}
				long late = now - sPong;
				if (late > 3000) {
					if (!reported) {
						reported = true;
						stallStart = now - late;
						StringBuilder b = new StringBuilder(CcmModels.t("UIが止まっている（", "The screen is frozen (", "界面已停顿（") + (late / 1000) + CcmModels.t("秒）:", " s):", "秒）:"));
						StackTraceElement[] st = android.os.Looper.getMainLooper().getThread().getStackTrace();
						for (int i = 0; i < st.length && i < 14; i++) {
							b.append("\n  at ").append(st[i]);
						}
						String msg = b.toString();
						log(LOG_WARN, msg);
						appendDiag(msg);
					}
				}
				else if (reported) {
					reported = false;
					String msg = CcmModels.t("UIが戻った（止まっていた時間 約", "The screen is back (frozen for about ", "界面已恢复（停顿约") + ((now - stallStart) / 1000) + CcmModels.t("秒）", " s)", "秒）");
					log(LOG_WARN, msg);
					appendDiag(msg);
				}
			}
		}, "ccm-watchdog");
		sWatchdog.setDaemon(true);
		sWatchdog.start();
	}

	public static synchronized void stopDiagnostics() {
		if (sWatchdog != null) {
			sWatchdog.interrupt();
			sWatchdog = null;
		}
	}

	private static class CrashRecorder implements Thread.UncaughtExceptionHandler {
		private final Thread.UncaughtExceptionHandler mPrev;
		CrashRecorder(Thread.UncaughtExceptionHandler prev) {
			mPrev = prev;
		}
		@Override
		public void uncaughtException(Thread t, Throwable e) {
			try {
				java.io.StringWriter sw = new java.io.StringWriter();
				e.printStackTrace(new java.io.PrintWriter(sw));
				String trace = sw.toString();
				if (trace.length() > 3000) trace = trace.substring(0, 3000);
				appendDiag("アプリが落ちた（スレッド " + t.getName() + "）:\n" + trace);
			} catch (Throwable ignored) {
			}
			if (mPrev != null) {
				mPrev.uncaughtException(t, e);
			}
		}
	}

	private static synchronized void appendDiag(String msg) {
		File f = sDiagFile;
		if (f == null) return;
		try {
			// 大きくなりすぎないよう、16KB を超えたら後ろ半分だけ残す
			if (f.length() > 16 * 1024) {
				byte[] all = java.nio.file.Files.readAllBytes(f.toPath());
				byte[] tail = java.util.Arrays.copyOfRange(all, all.length / 2, all.length);
				java.nio.file.Files.write(f.toPath(), tail);
			}
			String time = new java.text.SimpleDateFormat("MM/dd HH:mm:ss", java.util.Locale.JAPAN).format(new java.util.Date());
			try (OutputStream os = new FileOutputStream(f, true)) {
				os.write(("[" + time + "] " + msg + "\n").getBytes(java.nio.charset.StandardCharsets.UTF_8));
			}
		} catch (Throwable ignored) {
		}
	}

	/** files/ccm-diag.txt の中身（前回までのUI停止・落ちた記録）。 */
	public static String diagText() {
		File f = sDiagFile;
		if (f == null || !f.isFile()) return "";
		try {
			return new String(java.nio.file.Files.readAllBytes(f.toPath()), java.nio.charset.StandardCharsets.UTF_8);
		} catch (Throwable e) {
			return "";
		}
	}

	public static void clearDiag() {
		File f = sDiagFile;
		if (f != null) f.delete();
	}

	private static volatile boolean sPreparing = false;
	private static volatile String sPrepareError = null;

	/**
	 * モデルフォルダを設定する。読み込みは最初の着色時に、画像処理スレッド上で行われる。
	 *
	 * 1. Android/data/&lt;applicationId&gt;/files/ccm/ にモデルがあればそれを使う（adb 等での差し替え用）
	 * 2. 無ければ APK 同梱の assets/ccm/ をアプリ内 (files/ccm/) へ展開して使う（初回のみ、裏で実行）
	 */
	private static volatile boolean sDirSet = false;

	public static synchronized void init(Context context) {
		// 2冊目以降は何もしない（前の本の着色が残っていても UI スレッドが待たないように）
		if (!load() || sPreparing || sDirSet) return;
		final Context app = context.getApplicationContext();
		sApp = app;
		setLiteRtCache(app);
		final int threads = threads(app);
		// 推論サイズは Windows版と同じ 1152/768 に固定（768/512 は色が崩れるので廃止）
		nativeSetSizes(1152, 768);
		applySettings(app, null);

		File ext = app.getExternalFilesDir(null);
		if (ext != null) {
			File extDir = new File(ext, "ccm");
			if (hasModel(extDir)) {
				nativeSetModelDir(extDir.getAbsolutePath(), threads);
				sModelDir = extDir;
				sDirSet = true;
				applyUserModel(app);
				startXnnTrials(app);
				return;
			}
		}

		final File dir = new File(app.getFilesDir(), "ccm");
		sPreparing = true;
		new Thread(() -> {
			try {
				extractAssets(app, dir);
				sPrepareError = null;
				nativeSetModelDir(dir.getAbsolutePath(), threads);
				sModelDir = dir;
				sDirSet = true;
				applyUserModel(app);
				// 動きのモデルがあるかで動きの段階が変わるので、展開のあとで渡し直す
				applySettings(app, null);
			} catch (IOException e) {
				sPrepareError = e.getMessage();
				Log.w(TAG, "model extract failed", e);
			} finally {
				sPreparing = false;
			}
		}, "ccm-model-extract").start();
	}

	private static boolean hasModel(File dir) {
		if (!new File(dir, "null-tokens.bin").isFile()) return false;
		return new File(dir, "colorunet-int8-sm.onnx").isFile() || new File(dir, "colorunet-int8.onnx").isFile()
				|| new File(dir, "colorizer-ref-fp16.onnx").isFile();
	}

	/** assets/ccm/ の各ファイルを dir へコピーする。同じサイズのファイルがあれば飛ばす。 */
	private static void extractAssets(Context context, File dir) throws IOException {
		AssetManager am = context.getAssets();
		String[] names = am.list("ccm");
		if (names == null) names = new String[0];
		if (!dir.exists() && !dir.mkdirs()) {
			throw new IOException("cannot create " + dir);
		}
		// 以前の版で展開した、今は同梱もダウンロードもしないモデルを消す（ダウンロードしたものは残す）
		java.util.Set<String> keep = new java.util.HashSet<>(java.util.Arrays.asList(names));
		File[] old = dir.listFiles();
		if (old != null) {
			for (File f : old) {
				if (f.isFile() && !keep.contains(f.getName()) && !CcmModels.isDownloaded(f.getName())) {
					f.delete();
				}
			}
		}
		byte[] buf = new byte[1 << 20];
		for (String name : names) {
			String path = "ccm/" + name;
			File out = new File(dir, name);
			long size = -1;
			try (AssetFileDescriptor fd = am.openFd(path)) {
				size = fd.getLength();
			} catch (IOException ignored) {
				// 圧縮されている場合は openFd できない。展開後の長さは available() で分かる
				try (InputStream in = am.open(path)) {
					size = in.available();
				} catch (IOException ignored2) {
					size = -1;
				}
			}
			if (size >= 0 && out.isFile() && out.length() == size) {
				continue;
			}
			File tmp = new File(dir, name + ".tmp");
			try (InputStream in = am.open(path); OutputStream os = new FileOutputStream(tmp)) {
				int n;
				while ((n = in.read(buf)) > 0) {
					os.write(buf, 0, n);
				}
			}
			if (!tmp.renameTo(out)) {
				throw new IOException("cannot rename " + tmp);
			}
		}
	}

	public static String status() {
		syncLang();
		if (!sLoaded) return CcmModels.t("着色コア未同梱", "The coloring core is not included", "未包含上色核心");
		if (sPreparing) return CcmModels.t("モデルを準備中（初回のみ。少し待ってからオンにし直してください）", "Preparing the models (first time only). Wait a little, then turn it on again", "正在准备模型（仅首次）。请稍候再重新打开");
		if (sPrepareError != null) return CcmModels.t("モデルの準備に失敗: ", "Could not prepare the models: ", "模型准备失败: ") + sPrepareError;
		return nativeStatus();
	}

	/** 画面に出す1行（最後の1ページの着色時間と平均）。 */
	public static String stats() {
		syncLang();
		if (!sLoaded) return CcmModels.t("AI着色: 着色コア未同梱", "AI coloring: the coloring core is not included", "AI上色: 未包含上色核心");
		if (sPreparing) return CcmModels.t("AI着色: モデルを準備中（初回のみ）", "AI coloring: preparing the models (first time only)", "AI上色: 正在准备模型（仅首次）");
		if (sPrepareError != null) return CcmModels.t("AI着色: モデルの準備に失敗: ", "AI coloring: could not prepare the models: ", "AI上色: 模型准备失败: ") + sPrepareError;
		return nativeStats();
	}

	// ------------------------------------------------------------ 速さの設定（端末で比べる用）

	private static volatile Context sApp;
	private static final String PREFS = "ccm-settings";
	public static final String KEY_EP = "ep";            // "cpu" / "xnnpack" / "nnapi"
	static final String KEY_GPU_DEFAULT_DONE = "ep_gpu_default_v04";
	public static final String KEY_THREADS = "threads";  // 0 = 自動
	public static final String KEY_SPIN = "spin";
	public static final String KEY_AHEAD = "ahead3";     // 先読みして着色するページ数（0 = 開いている本の全ページ。前のキー ahead/ahead2 で選んだページ数は引き継がず、全ページに戻す）
	public static final String KEY_CACHE_MB = "cacheMb2"; // 0 = 保存しない（前のキー cacheMb の 512MB 既定は引き継がない）
	/** 着色の保存の既定。1ページ約1.6MBで約500ページ（先回りは8割まで＝約500ページ弱）。古い順（最後に使った順）に消える。 */
	public static final int CACHE_MB_DEFAULT = 1024;
	public static final String KEY_MOTION = "motion";    // 動き: 0=オフ 1=段階1 2=段階2・640 3=段階2・1280
	public static final String KEY_COLORING_ON = "coloringOn"; // AI着色のオン・オフ（既定オン）
	public static final String KEY_MOTION_ON = "motionOn";     // 動きのオン・オフ（着色とは別。既定オン）

	/** 動きの詳細（Windows版 v0.4.0 の項目と同じキー）: "x=1;sfx=1;h=a1;sh=a1;hp=a1;fs=30;fb=30;bs=40;hu=30;as=45;f=3;s=1;sp=100" */
	public static final String KEY_MOTION_OPTS = "motion_opts";
	/** 既定値（ccm-core/src/motion.rs Opts::default と合わせる） */
	public static final String[][] MOTION_OPT_DEFAULTS = {
		{"x", "1"}, {"sfx", "1"}, {"h", "a1"}, {"sh", "a1"}, {"hp", "a1"},
		{"fs", "30"}, {"fb", "30"}, {"bs", "40"}, {"hu", "30"}, {"as", "45"},
		{"f", "3"}, {"s", "1"}, {"sp", "100"},
	};

	public static final int MOTION_OFF = 0;
	public static final String[] MOTION_LABELS = {"オフ", "段階1（顔だけ・追加モデルなし）", "段階2・640（速い）", "段階2・1280（Windows版と同じ）"};
	/** motionDraw の戻り値（ccm-core/src/motion.rs と合わせる） */
	public static final int MOTION_MOVED = 2;
	public static final int MOTION_IDLE = 1;
	public static final int MOTION_NOBODY = 0;
	public static final int MOTION_PENDING = -1;
	public static final int MOTION_NONE = -2;
	private static volatile int sMotionMode = 2;

	private static volatile boolean sPrefsMigrated = false;

	public static SharedPreferences prefs(Context context) {
		SharedPreferences sp = context.getApplicationContext().getSharedPreferences(PREFS, Context.MODE_PRIVATE);
		if (!sPrefsMigrated) {
			sPrefsMigrated = true;
			// v0.4: GPU（とNNAPI）を既定で使う。前の版の保存値があれば、1回だけ既定（GPU＋NNAPI）にする
			if (!sp.getBoolean(KEY_GPU_DEFAULT_DONE, false)) {
				SharedPreferences.Editor e = sp.edit().putBoolean(KEY_GPU_DEFAULT_DONE, true);
				String old = sp.getString(KEY_EP, null);
				if (old != null && !"nnapi".equals(old)) {
					e.putString(KEY_EP, "nnapi");
					Log.i(TAG, "設定: 実行方式「" + old + "」を既定の「自動（GPU＋NNAPI）」にした（v0.4 の初回）");
				}
				e.apply();
			}
		}
		return sp;
	}

	/**
	 * 自動のスレッド数: 一番遅いコアより速いコアの数（Snapdragon 662 は A73 の4つ、
	 * Tensor G2 は X1 と A78 の4つ）。全部同じ速さなら最大4。
	 */
	public static int autoThreads() {
		int n = Runtime.getRuntime().availableProcessors();
		long[] freq = new long[n];
		long min = Long.MAX_VALUE;
		int known = 0;
		for (int i = 0; i < n; i++) {
			File f = new File("/sys/devices/system/cpu/cpu" + i + "/cpufreq/cpuinfo_max_freq");
			try (java.io.BufferedReader r = new java.io.BufferedReader(new java.io.FileReader(f))) {
				freq[i] = Long.parseLong(r.readLine().trim());
				min = Math.min(min, freq[i]);
				known++;
			} catch (Exception e) {
				freq[i] = -1;
			}
		}
		int fast = 0;
		if (known == n) {
			for (long v : freq) {
				if (v > min) fast++;
			}
		}
		if (fast == 0) fast = Math.min(4, n);
		return Math.max(1, Math.min(8, fast));
	}

	public static int threads(Context context) {
		int t = prefs(context).getInt(KEY_THREADS, 0);
		return t <= 0 ? autoThreads() : Math.min(8, t);
	}

	/**
	 * 動きの解析（裏で長く回る CPU の推論）のスレッド数。自動のときは速いコアを1つ画面の描き直しに残す
	 * （Tab P11 の A73×4 を全部使うと、描き直しと取り合ってカクつくため）。数を指定していればその数。
	 */
	public static int motionThreads(Context context) {
		int t = prefs(context).getInt(KEY_THREADS, 0);
		if (t > 0) return Math.min(8, t);
		int a = autoThreads();
		return a >= 3 ? a - 1 : a;
	}

	/** 速くする仕組みを使うか（XNNPACK か NNAPI。CPU標準 なら false） */
	public static boolean useXnnpack(Context context) {
		return accel(context) != 0;
	}

	/**
	 * 実行方式: 0 CPU標準、1 XNNPACK、2 NNAPI（既定）。着色と動きの両方。
	 * どちらもモデルごとに別プロセスで試して、通ったモデルだけ使う（それ以外は CPU標準）。
	 */
	public static int accel(Context context) {
		String ep = prefs(context).getString(KEY_EP, "nnapi");
		return "cpu".equals(ep) ? 0 : "nnapi".equals(ep) ? 2 : 1;
	}

	public static String accelName(Context context) {
		return accel(context) == 2 ? "NNAPI" : "XNNPACK";
	}

	/** 試しのプロセスに渡すモデル名（NNAPI のときは "nnapi:" を付ける） */
	static String trialName(Context context, String which) {
		return accel(context) == 2 ? "nnapi:" + which : which;
	}

	public static boolean spin(Context context) {
		return prefs(context).getBoolean(KEY_SPIN, false);
	}

	/** 先読みの設定値。0 は開いている本の全ページ（標準）、1〜8 は表示中のページの先のページ数。 */
	public static int aheadSetting() {
		Context app = sApp;
		return app == null ? 0 : Math.max(0, Math.min(8, prefs(app).getInt(KEY_AHEAD, 0)));
	}

	/** 表示中のページの先、何ページまで裏で着色しておくか（全ページのときはメモリにあるページ全部）。 */
	public static int aheadPages() {
		int a = aheadSetting();
		return a == 0 ? Integer.MAX_VALUE / 4 : a;
	}

	/**
	 * 本の全ページを先回りして着色するか。着色の保存がオフのときは塗っても残らないのでしない。
	 * @return 先回りで塗ってよいページ数の上限（保存の上限の8割に収まるように。1ページ約1.6MBで見積もる）。0 ならしない
	 */
	public static int aheadAllLimitPages() {
		Context app = sApp;
		if (app == null || aheadSetting() != 0) return 0;
		int mb = cacheLimitMb(app);
		return mb <= 0 ? 0 : (int) (mb * 0.8 / 1.6);
	}

	/**
	 * 画面のゲージ用の数字（読めなければ null）。
	 * [着色の状態 0オフ/1準備中/2待機/3着色中/4失敗, 最後の1枚のミリ秒, 方式 0CPU/1XNNPACK/2NNAPI,
	 *  動きの状態 0オフ/1オン/2エラー, 解析済みページ, 解析待ち, 表示中ページ 0なし/1待ち/2人物まで/3済み, 人物がGPU 0/1]
	 */
	public static int[] gauge() {
		if (!sLoaded) return null;
		try {
			int[] g = nativeGauge();
			return g != null && g.length >= 8 ? g : null;
		} catch (Throwable e) {
			return null;
		}
	}

	/** モデルの準備（展開）中・準備に失敗したか（ゲージ用）: 0 なし, 1 準備中, 2 失敗 */
	public static int prepareState() {
		if (sPreparing) return 1;
		if (sPrepareError != null) return 2;
		return 0;
	}

	/** 動きの解析待ちのページ数（動きがオフなら -1） */
	public static int motionPending() {
		if (!sLoaded) return -1;
		try {
			return nativeMotionPending();
		} catch (Throwable e) {
			return -1;
		}
	}

	public static int cacheLimitMb(Context context) {
		return Math.max(0, prefs(context).getInt(KEY_CACHE_MB, CACHE_MB_DEFAULT));
	}

	/** 動きの設定。既定は段階2・640（1280 は Tab P11 では重いので比べる用）。 */
	/** 動きの詳細の1項目（未設定なら既定値）。 */
	public static String motionOpt(Context context, String key) {
		String spec = prefs(context).getString(KEY_MOTION_OPTS, "");
		for (String part : spec.split(";")) {
			int eq = part.indexOf('=');
			if (eq > 0 && part.substring(0, eq).trim().equals(key)) return part.substring(eq + 1).trim();
		}
		for (String[] d : MOTION_OPT_DEFAULTS) {
			if (d[0].equals(key)) return d[1];
		}
		return "";
	}

	public static int motionOptInt(Context context, String key) {
		try {
			return Integer.parseInt(motionOpt(context, key));
		} catch (NumberFormatException e) {
			for (String[] d : MOTION_OPT_DEFAULTS) {
				if (d[0].equals(key)) return Integer.parseInt(d[1].replaceAll("[^0-9]", "0"));
			}
			return 0;
		}
	}

	/** 動きの詳細の1項目を保存する（反映は applySettings）。value が null なら既定へ戻す。 */
	public static void setMotionOpt(Context context, String key, String value) {
		StringBuilder sb = new StringBuilder();
		for (String[] d : MOTION_OPT_DEFAULTS) {
			String v = d[0].equals(key) ? (value == null ? d[1] : value) : motionOpt(context, d[0]);
			if (sb.length() > 0) sb.append(';');
			sb.append(d[0]).append('=').append(v);
		}
		prefs(context).edit().putString(KEY_MOTION_OPTS, sb.toString()).apply();
	}

	public static String motionOpts(Context context) {
		StringBuilder sb = new StringBuilder();
		for (String[] d : MOTION_OPT_DEFAULTS) {
			if (sb.length() > 0) sb.append(';');
			sb.append(d[0]).append('=').append(motionOpt(context, d[0]));
		}
		// 表情の GPU の細かさ（試しで答えが合ったもの。P11 は FP16 でずれた）
		String t = sModelDir == null ? null : trialResult(context, "tagger", "gpu");
		sb.append(";tp=").append(t != null && t.startsWith("ok:") ? t.substring(3).trim() : "0");
		return sb.toString();
	}

	public static int motionMode(Context context) {
		return Math.max(0, Math.min(3, prefs(context).getInt(KEY_MOTION, 2)));
	}

	private static volatile String sMotionMissLogged;
	private static volatile boolean sColoringOn = false;
	private static volatile boolean sMotionOn = false;

	/** 保存したオン・オフ（どちらも既定はオン）。 */
	public static boolean coloringPref(Context context) {
		return prefs(context).getBoolean(KEY_COLORING_ON, true);
	}

	public static boolean motionPref(Context context) {
		return prefs(context).getBoolean(KEY_MOTION_ON, true);
	}

	/**
	 * AI着色と動きのオン・オフ（別々）。どちらかがオンならページは着色の処理に通り（白黒ページはその前に
	 * 動きの解析へ回る）、着色がオフなら白黒のまま戻る。動きがオフなら解析しない。
	 */
	public static void setCcmOn(Context context, boolean coloring, boolean motion) {
		boolean changed = sMotionOn != motion;
		sColoringOn = coloring;
		sMotionOn = motion;
		if (context != null) {
			prefs(context).edit().putBoolean(KEY_COLORING_ON, coloring).putBoolean(KEY_MOTION_ON, motion).apply();
		}
		if (load()) {
			try {
				nativeSetColoring(coloring);
			} catch (Throwable e) {
				Log.w(TAG, "nativeSetColoring: " + e);
			}
		}
		if (changed && context != null) {
			applySettings(context, null);
		}
	}

	/**
	 * 縦持ち（疑似横画面）かどうかを伝える。縦持ちでは拡大縮小したページが右へ90度回っているので、
	 * 解析へ渡すときに元の向きへ戻す（解析結果と保存は縦横で共通）。
	 */
	public static void setMotionRotated(boolean on) {
		if (!load()) return;
		try {
			nativeMotionRotated(on);
		} catch (Throwable e) {
			log(LOG_WARN, "nativeMotionRotated: " + e);
		}
	}

	public static boolean coloringOn() {
		return sColoringOn;
	}

	public static boolean motionOn() {
		return sLoaded && sMotionOn && sMotionMode != MOTION_OFF;
	}

	/** 着色か動きのどちらかがオン（ページを着色の処理に通す）。 */
	public static boolean ccmOn() {
		return sColoringOn || sMotionOn;
	}

	/**
	 * 表示用 Bitmap に書いたばかりのページ（page, half、左上 dl,dt、大きさ w×h）を、動きの timeMs 時点の形にゆがめる。
	 * rotated は縦持ち（疑似横画面）で、ページが右へ90度回って書かれているとき。w×h は回った後の大きさ。
	 * 解析がまだなら MOTION_PENDING、人がいなければ MOTION_NOBODY。描画スレッドから呼ぶ（数ミリ秒〜十数ミリ秒）。
	 * reuse: ページを書き直していない（前のコマが残っている）。前のコマで変えた所を元に戻してから描く。
	 */
	public static int motionDraw(Bitmap bitmap, int page, int half, int dl, int dt, int w, int h, boolean rotated, long timeMs, boolean reuse) {
		if (!motionOn() || bitmap == null) return MOTION_NONE;
		try {
			return nativeMotionDraw(bitmap, page, half, dl, dt, w, h, rotated, timeMs, reuse);
		} catch (Throwable e) {
			return MOTION_NONE;
		}
	}

	// ------------------------------------------------------------ GIFに保存（ccm-core/src/gif_record.rs）

	/** 録画のはじめ。 */
	public static boolean gifBegin() {
		if (!sLoaded) return false;
		try {
			nativeGifBegin();
			return true;
		} catch (Throwable e) {
			return false;
		}
	}

	public static void gifCancel() {
		if (!sLoaded) return;
		try {
			nativeGifCancel();
		} catch (Throwable ignored) {
		}
	}

	/** 描いたばかりのページの範囲（x,y,w,h、rotated は縦持ちでページが右へ回って書かれているとき）を1コマ足す。-1 で中止。 */
	public static int gifAdd(Bitmap bitmap, int x, int y, int w, int h, boolean rotated, long timeMs) {
		if (!sLoaded || bitmap == null) return -1;
		try {
			return nativeGifAdd(bitmap, x, y, w, h, rotated, timeMs);
		} catch (Throwable e) {
			return -1;
		}
	}

	/** GIF を書く（裏のスレッドから）。"" は保存した、"still" は動かなかったので保存しない、それ以外は失敗の理由。 */
	public static String gifFinish(File file) {
		if (!sLoaded) return CcmModels.t("着色コア未同梱", "The coloring core is not included", "未包含上色核心");
		try {
			String r = nativeGifFinish(file.getAbsolutePath());
			return r == null ? CcmModels.t("GIFを作れませんでした", "Could not make the GIF", "无法生成GIF") : r;
		} catch (Throwable e) {
			return String.valueOf(e);
		}
	}

	public static int cacheUsedMb() {
		return sLoaded ? nativeCacheUsedMb() : 0;
	}

	/** 設定を着色コアへ渡す（裏で）。実行方式やスレッド数が変わるとモデルを読み直す。終わったら then。 */
	public static void applySettings(Context context, Runnable then) {
		if (!load()) return;
		final Context app = context.getApplicationContext();
		final int motionThreads = motionThreads(app);
		final int motion = motionMode(app);
		startXnnTrials(app);
		// v0.4.1: 着色の GPU を試しているあいだは、CPU の着色のスレッドを半分にする（試しの CPU の答え作り・
		// 動きの描き直しと CPU を取り合って、P11 で描き直しが 4回/秒まで落ちた 12-15）。試しが終われば読み直す
		sPendingAt = -10_000;
		final int threads = colorGpuPending(app) ? Math.max(1, threads(app) / 2) : threads(app);
		// モデルごとに、別プロセスで試して通った一番速い方式（NNAPI → XNNPACK → CPU標準）
		// 着色は、GPU の試しが通っていれば縦長のページだけ GPU（+4）。他のページは上の方式
		final int accel = bestAccel(app, "color") | (colorGpu(app) ? 4 | (colorGpuPrecision(app) << 3) : 0);
		final int motionXnn = motionXnnMask(app, motion);
		final boolean spin = spin(app);
		final int cacheMb = cacheLimitMb(app);
		final File cacheDir = new File(app.getCacheDir(), "ccm-colors");
		final File motionDir = new File(app.getCacheDir(), "ccm-motion");
		final String motionOpts = motionOpts(app);
		final int motionRun = sMotionOn ? effectiveMotionMode(app, motion) : MOTION_OFF;
		if (sMotionOn && motion >= 2 && motionRun < 2) {
			String miss = String.valueOf(CcmModels.missing(app, CcmModels.PACK_MOTION));
			if (!miss.equals(sMotionMissLogged)) {
				sMotionMissLogged = miss;
				log(LOG_INFO, "動き: 動きのモデルがそろっていない（足りない: " + miss + "）ので、段階1（顔だけ）で動かす。メニューの「AI着色・動き」から入れられる");
			}
		}
		sMotionMode = motion;
		runInBackground(() -> {
			nativeMotionOptions(motionOpts);
			nativeMotionConfig(motionRun, motionThreads, motionXnn, motionDir.getAbsolutePath());
			File diag = sDiagFile;
			if (diag != null) nativeSetDiagPath(diag.getAbsolutePath());
			nativeSetRunConfig(threads, accel, spin);
			nativeSetCache(cacheDir.getAbsolutePath(), cacheMb);
			if (then != null) then.run();
		});
	}

	/**
	 * 保存した着色・動きを消す（裏で）。bookPath が null なら全部、そうでなければその本の分だけ
	 * （本ごとの一覧に載った分。この版より前に保存した分は「全部」でしか消えない）。
	 * 開いている本なら、表示中のページは解析し直される。then には消したファイル数。
	 */
	public static void clearSaved(Context context, String bookPath, boolean color, boolean motion, java.util.function.IntConsumer then) {
		if (!load()) return;
		final Context app = context.getApplicationContext();
		final String ref = bookPath == null ? null : refPath(app, bookPath);
		final File colorDir = new File(app.getCacheDir(), "ccm-colors");
		final File motionDir = new File(app.getCacheDir(), "ccm-motion");
		runInBackground(() -> {
			int n = nativeClearSaved(ref, colorDir.getAbsolutePath(), motionDir.getAbsolutePath(), color, motion);
			if (then != null) then.accept(n);
		});
	}

	/** 「このページを解析し直す」: 着色のとき保存した色を使わない（キャッシュスレッドで着色の前後に呼ぶ）。 */
	public static void setRedo(boolean on) {
		if (sLoaded) nativeSetRedo(on);
	}

	/** 「このページを解析し直す」: そのページの保存した動きを消して解析し直す（裏で）。 */
	public static void redoMotionPage(int page) {
		if (!load()) return;
		runInBackground(() -> nativeRedoMotionPage(page));
	}

	/** 本の表紙の特徴を置くファイル（同じ名前の .keys がその本の保存の一覧）。 */
	static String refPath(Context context, String bookPath) {
		if (bookPath == null || bookPath.isEmpty()) return null;
		File dir = new File(context.getApplicationContext().getFilesDir(), "ccm-refs");
		return new File(dir, sha1(bookPath) + ".bin").getAbsolutePath();
	}

	/** 開いている本を伝える（裏で）。表紙の色の特徴は本ごとにアプリ内のファイルへ保存する。 */
	public static void setBook(Context context, String bookPath) {
		if (!load()) return;
		final String ref = refPath(context, bookPath);
		runInBackground(() -> nativeSetBook(ref));
	}

	public static boolean hasReference() {
		return sLoaded && nativeHasReference();
	}

	/** 表紙の特徴を覚えた直後に一度だけ true（着色済みのページを塗り直す合図）。 */
	public static boolean takeReferenceChanged() {
		return sLoaded && nativeTakeReferenceChanged();
	}

	/** カラーの表紙（どの形式でも可）を参照として渡す。覚えたら true。着色中は待つので UI スレッドから呼ばない。 */
	public static boolean learnReference(Bitmap bitmap) {
		if (!sLoaded || bitmap == null || sPreparing) return false;
		Bitmap argb = bitmap.getConfig() == Bitmap.Config.ARGB_8888 ? bitmap : bitmap.copy(Bitmap.Config.ARGB_8888, false);
		if (argb == null) return false;
		return nativeLearnReference(argb) == 1;
	}

	// pickReference の結果（ccm-core/src/lib.rs の PICK_* と同じ）。ほかは失敗
	public static final int PICK_NOT_COLOR = 0;
	public static final int PICK_OK = 1;
	public static final int PICK_NO_MODEL = 2;

	/** この本の色の基準を、このカラーページにする（本ごとに保存）。着色中は待つので UI スレッドから呼ばない。 */
	public static int pickReference(Context context, String bookPath, Bitmap bitmap) {
		String ref = refPath(context, bookPath);
		if (!sLoaded || ref == null || bitmap == null) return RESULT_ERROR;
		if (sPreparing) return PICK_NO_MODEL;
		Bitmap argb = bitmap.getConfig() == Bitmap.Config.ARGB_8888 ? bitmap : bitmap.copy(Bitmap.Config.ARGB_8888, false);
		if (argb == null) return RESULT_ERROR;
		return nativePickReference(ref, argb);
	}

	/** 選んだ色の基準をやめて、表紙（か最初のカラーページ）の色に戻す。着色中は待つので UI スレッドから呼ばない。 */
	public static boolean unpickReference(Context context, String bookPath) {
		String ref = refPath(context, bookPath);
		return sLoaded && ref != null && nativeUnpickReference(ref);
	}

	/** 開いている本の色の基準は、選んだページになっている。 */
	public static boolean hasPicked() {
		return sLoaded && nativeHasPicked();
	}

	private static String sha1(String s) {
		try {
			java.security.MessageDigest md = java.security.MessageDigest.getInstance("SHA-1");
			byte[] d = md.digest(s.getBytes(java.nio.charset.StandardCharsets.UTF_8));
			StringBuilder b = new StringBuilder();
			for (byte x : d) b.append(String.format("%02x", x));
			return b.toString();
		} catch (java.security.NoSuchAlgorithmException e) {
			return Integer.toHexString(s.hashCode());
		}
	}

	public static String version() {
		return sLoaded ? nativeVersion() : "";
	}

	/** ARGB_8888 の Bitmap をその場で着色する。0=モデル, 1=仮の着色, 2=カラー/白紙で素通し, -1=失敗。 */
	public static int colorizeBitmap(Bitmap bitmap) {
		if (!sLoaded || bitmap == null || bitmap.getConfig() != Bitmap.Config.ARGB_8888 || !bitmap.isMutable()) {
			return -1;
		}
		return nativeColorizeBitmap(bitmap);
	}

	// ------------------------------------------------------------ XNNPACK の試し（別プロセス）

	/**
	 * XNNPACK はモデルや端末によって ONNX Runtime の中で落ちることがあり、そうなるとアプリごと落ちる
	 * （着色オンで必ず落ちた件）。なので各モデルをまず別プロセス（:ccmtrial、CcmTrialService）で
	 * XNNPACK で1回動かし、落ちなかったモデルだけ本体で XNNPACK を使う。試す前と落ちたモデルは CPU標準。
	 * 結果は files/ccm-xnn/ に、アプリの版とモデルの大きさごとに残す（版が変わればやり直す）。
	 */
	private static volatile File sModelDir;
	static final String TRIAL_PROCESS = ":ccmtrial";
	/** 試すモデル（which）とファイル名 */
	static final String[][] TRIAL_MODELS = {
		{"color", "colorunet-int8-sm.onnx"},
		{"rt640", "rtdetr-640-enc.tfl"},
		{"rt1280", "rtdetr-1280-int8.onnx"},
		{"tagger", "wd-convnext.tfl"},
		{"letters", "koharu-layout-768-int8.onnx"},
	};
	private static Thread sTrialWatch;
	/** GPU診断の最中（試しのプロセスを診断が使う） */
	static volatile boolean sDiagRunning = false;

	/** GPU診断の間、裏の着色の先読みと動きの解析を止める（時間を正しく測るため） */
	public static boolean diagRunning() {
		return sDiagRunning;
	}

	static void setPaused(boolean on) {
		if (sLoaded) nativeSetPaused(on);
	}

	static boolean busy() {
		return sLoaded && nativeBusy();
	}

	static boolean trialWatchAlive() {
		Thread t = sTrialWatch;
		return t != null && t.isAlive();
	}

	/**
	 * GPU診断を優先する: いつもの試しの見張りを止め、試しのプロセスを終わらせる。途中だった試しは
	 * 「落ちた」にせず（.try を消す）、診断のあとでやり直す。
	 */
	static void stopTrialsForDiag(Context context) throws InterruptedException {
		stopTrials(context, "GPU診断のため、いつもの試しを止めました（診断のあとでやり直します）");
	}

	private static void stopTrials(Context context, String why) throws InterruptedException {
		Thread t = sTrialWatch;
		if (t != null && t.isAlive()) {
			t.interrupt();
			t.join(3000);
		}
		int pid = trialPid(context);
		if (pid > 0) {
			android.os.Process.killProcess(pid);
			for (int i = 0; i < 40 && trialRunning(context); i++) {
				Thread.sleep(250);
			}
		}
		File[] files = trialDir(context).listFiles();
		if (files != null) {
			for (File f : files) {
				if (f.getName().endsWith(".try")) {
					//noinspection ResultOfMethodCallIgnored
					f.delete();
				}
			}
		}
		if (pid > 0 && why != null) log(LOG_INFO, why);
	}

	/**
	 * 自分の V6 の GPU 版ができたとき: いま回っている試しは前の一覧のままなので、止めて（落ちた扱いにしない）、
	 * V6 の GPU の試しを先頭にして始め直す。裏のスレッドで呼ぶ。
	 */
	public static void restartTrials(Context context) {
		restartTrials(context, "自分のV6のGPU版ができたので、試しを始め直します");
	}

	/**
	 * 着色モデル（標準 ⇔ 自分の V6）を変えたとき: 回っている試しは前のモデルの一覧のまま（標準の着色の GPU を
	 * 数分かけて試していた、P11 12-15）なので、今のモデルの着色を先頭にして始め直す。試しが回っていなければ何もしない。
	 */
	public static void restartTrialsIfRunning(Context context) {
		final Context app = context.getApplicationContext();
		new Thread(() -> {
			if (trialRunning(app) || trialWatchAlive()) restartTrials(app, "着色モデルを変えたので、試しを始め直します");
		}, "ccm-trial-check").start();
	}

	public static void restartTrials(Context context, final String why) {
		final Context app = context.getApplicationContext();
		new Thread(() -> {
			try {
				synchronized (CallCcmLibrary.class) {
					if (sDiagRunning) return;
					sDiagRunning = true;   // 止めているあいだ「試しで落ちた」と数えない・新しく始めない
				}
				try {
					if (trialRunning(app) || trialWatchAlive()) {
						stopTrials(app, why);
					}
				} finally {
					sDiagRunning = false;
				}
				startXnnTrials(app);
			} catch (InterruptedException ignored) {
				sDiagRunning = false;
			}
		}, "ccm-trial-restart").start();
	}

	static File modelDir() {
		return sModelDir;
	}

	// ------------------------------------------------------------ v0.4.1: 後から落とすモデル・自分のモデル

	/**
	 * 実際に動かす動きの段階。動きのモデルをまだ落としていなければ段階1（顔だけ・追加モデルなし）、
	 * 1280 を選んでいて 1280 が無ければ 640。
	 */
	public static int effectiveMotionMode(Context context, int mode) {
		if (mode >= 2 && !CcmModels.installed(context, CcmModels.PACK_MOTION)) return 1;
		if (mode == 3 && !CcmModels.installed(context, CcmModels.PACK_MOTION1280)) return 2;
		return mode;
	}

	/** 着色に使うモデルがそろっているか（自分のモデルを選んでいればそれがあるか）。 */
	public static boolean coloringModelReady(Context context) {
		if (CcmModels.userModel(context) != null) return true;
		return CcmModels.installed(context, CcmModels.PACK_COLOR);
	}

	/** モデルを落とした・消したあと: 着色は読み込みをやり直し、動きは段階を決め直す。 */
	public static void onModelsChanged(Context context) {
		if (!load()) return;
		final Context app = context.getApplicationContext();
		runInBackground(CallCcmLibrary::nativeRetryLoad);
		applySettings(app, null);
		if (sColoringOn) preloadAsync();
	}

	/** 設定の「自分の着色モデル」を着色コアへ渡す（裏で）。 */
	public static void applyUserModel(Context context) {
		if (!load()) return;
		File f = CcmModels.userModel(context);
		final String path = f == null ? "" : f.getAbsolutePath();
		runInBackground(() -> nativeSetUserModel(path));
		// 自分の V6 の GPU 版の試し・GPU を使うかの設定もやり直す
		applySettings(context.getApplicationContext(), null);
		if (sColoringOn) preloadAsync();
	}

	/** 自分の V6 から GPU 用ファイルを作る（APK の雛形に重みを埋める）。"ok:..." か "!" と理由。裏のスレッドから呼ぶ。 */
	public static String makeV6Gpu(File onnx, File template, File out) {
		if (!load()) return CcmModels.t("!着色コア未同梱", "!The coloring core is not included", "!未包含上色核心");
		try {
			String r = nativeV6MakeGpu(onnx.getAbsolutePath(), template.getAbsolutePath(), out.getAbsolutePath());
			return r == null ? "!?" : r;
		} catch (Throwable e) {
			return "!" + e;
		}
	}

	/** makeV6Gpu の進み具合（0〜1000） */
	public static int v6Progress() {
		if (!load()) return 0;
		try {
			return nativeV6Progress();
		} catch (Throwable e) {
			return 0;
		}
	}

	/** V6 の GPU 用ファイルの置き場所（.onnx の横の「名前-gpu.tfl」）。あるかどうかは見ない */
	public static File v6GpuTarget(File model) {
		String name = model.getName();
		int dot = name.lastIndexOf('.');
		return new File(model.getParentFile(), (dot > 0 ? name.substring(0, dot) : name) + "-gpu.tfl");
	}

	/** モデルの形を調べる: "v6" / "colorunet"、使えなければ "!" と理由。裏のスレッドから呼ぶ（数秒かかる）。 */
	public static String probeModel(File f) {
		if (!load()) return CcmModels.t("!着色コア未同梱", "!The coloring core is not included", "!未包含上色核心");
		try {
			String r = nativeProbeModel(f.getAbsolutePath());
			return r == null ? "!?" : r;
		} catch (Throwable e) {
			return "!" + e;
		}
	}

	/** 試しのプロセス（:ccmtrial）の番号。動いていなければ 0 */
	static int trialPid(Context context) {
		android.app.ActivityManager am = (android.app.ActivityManager) context.getSystemService(Context.ACTIVITY_SERVICE);
		if (am == null) return 0;
		java.util.List<android.app.ActivityManager.RunningAppProcessInfo> list = am.getRunningAppProcesses();
		if (list == null) return 0;
		String name = context.getPackageName() + TRIAL_PROCESS;
		for (android.app.ActivityManager.RunningAppProcessInfo p : list) {
			if (name.equals(p.processName)) return p.pid;
		}
		return 0;
	}
	private static int sTrialStarts = 0;
	/** 「GPUが速くない」の測り直しを、このアプリの起動でもう考えた */
	private static boolean sSlowChecked = false;
	private static final java.util.regex.Pattern SLOW = java.util.regex.Pattern.compile("速くない（(\\d{1,9})ms、CPU (\\d{1,9})ms");

	static File trialDir(Context context) {
		return new File(context.getApplicationContext().getFilesDir(), "ccm-xnn");
	}

	/** GPU（LiteRT）で試すモデルのファイル */
	static final String[][] GPU_MODELS = {
		{"color", "colorunet-gpu.tfl"},
		{"rt640", "rtdetr-640-enc.tfl"},
		{"tagger", "wd-convnext.tfl"},
		{"letters", "koharu-768-enc.tfl"},
	};

	/** 自分の V6 の GPU 版（tools/v6_to_tflite.py で作って .onnx の横に置いた「名前-gpu.tfl」）。無ければ null */
	static File userV6GpuFile(Context context) {
		File m = CcmModels.userModel(context);
		if (m == null) return null;
		String name = m.getName();
		int dot = name.lastIndexOf('.');
		File f = new File(m.getParentFile(), (dot > 0 ? name.substring(0, dot) : name) + "-gpu.tfl");
		return f.isFile() ? f : null;
	}

	/** 試しのプロセスへ渡す名前: 自分の V6 は "gpu:v6:<.onnx のパス>" */
	static String trialArg(Context context, String which) {
		if (which.equals("gpu:v6")) {
			File m = CcmModels.userModel(context);
			return m == null ? which : "gpu:v6:" + m.getAbsolutePath();
		}
		return which;
	}

	static String gpuFile(String which) {
		for (String[] m : GPU_MODELS) {
			if (m[0].equals(which)) return m[1];
		}
		return null;
	}

	static String trialFile(String which) {
		for (String[] m : TRIAL_MODELS) {
			if (m[0].equals(which)) return m[1];
		}
		return null;
	}

	/** 試した結果を置くファイル名（モデルの大きさとアプリの版が変われば別） */
	static String trialKey(Context context, File modelDir, String which) {
		String prefix = "";
		if (which.startsWith("nnapi:")) {
			which = which.substring("nnapi:".length());
			prefix = "nnapi-";
		} else if (which.startsWith("gpu:")) {
			which = which.substring("gpu:".length());
			prefix = "gpu-";
		}
		File model;
		if (prefix.equals("gpu-") && which.equals("v6")) {
			// 自分の V6: 置いた GPU 版のファイルで決める（大きさが変われば試し直し）
			model = userV6GpuFile(context);
			if (model == null) return null;
		} else {
			String name = prefix.equals("gpu-") ? gpuFile(which) : trialFile(which);
			if (name == null || modelDir == null) return null;
			model = new File(modelDir, name);
			if (!model.isFile()) return null;
		}
		return prefix + which + "-" + model.length() + "-" + appStamp(context);
	}

	/** 試しの結果の鍵に入れる、アプリの版と入れた日時（入れ直せば試し直す）。 */
	static long appStamp(Context context) {
		long version = 0;
		try {
			android.content.pm.PackageInfo info = context.getPackageManager().getPackageInfo(context.getPackageName(), 0);
			version = info.versionCode;
			version = version * 1000000L + (info.lastUpdateTime / 1000L) % 1000000L;
		} catch (Exception ignored) {
		}
		return version;
	}

	static boolean trialRunning(Context context) {
		android.app.ActivityManager am = (android.app.ActivityManager) context.getSystemService(Context.ACTIVITY_SERVICE);
		if (am == null) return false;
		java.util.List<android.app.ActivityManager.RunningAppProcessInfo> list = am.getRunningAppProcesses();
		if (list == null) return false;
		String name = context.getPackageName() + TRIAL_PROCESS;
		for (android.app.ActivityManager.RunningAppProcessInfo p : list) {
			if (name.equals(p.processName)) return true;
		}
		return false;
	}

	static String readText(File f) {
		try {
			return new String(java.nio.file.Files.readAllBytes(f.toPath()), java.nio.charset.StandardCharsets.UTF_8).trim();
		} catch (Exception e) {
			return null;
		}
	}

	static void writeText(File f, String text) {
		try (OutputStream os = new FileOutputStream(f)) {
			os.write(text.getBytes(java.nio.charset.StandardCharsets.UTF_8));
		} catch (Exception ignored) {
		}
	}

	/**
	 * そのモデルを XNNPACK で試した結果: "ok"（使える）、"cpu: …"（XNNPACK に載らない）、"error: …"、
	 * "crash"（試しのプロセスが落ちた）。まだなら null。
	 */
	public static String xnnTrialResult(Context context, String which) {
		return trialResult(context, which, accel(context) == 2);
	}

	/**
	 * そのモデルに使う方式: 2 NNAPI（NNAPI を選んでいて試しが通った）、1 XNNPACK（試しが通った）、0 CPU標準。
	 * NNAPI で落ちたモデルも、XNNPACK で通っていれば XNNPACK で動かす。
	 */
	public static int bestAccel(Context context, String which) {
		if (cpuOnly(which)) return 0;
		int a = accel(context);
		if (a == 0) return 0;
		if (gpuOnly(which)) {
			String r = trialResult(context, which, "gpu");
			return r != null && (r.equals("ok") || r.startsWith("ok:")) ? 2 : 0;
		}
		// 擬音: GPU（前半 LiteRT）が通れば GPU（本体へは NNAPI のビットで渡す）。だめなら XNNPACK。ONNX Runtime の NNAPI は使わない
		if ("letters".equals(which)) {
			if ("ok".equals(trialResult(context, which, "gpu"))) return 2;
			return "ok".equals(trialResult(context, which, false)) ? 1 : 0;
		}
		if (a == 2 && "ok".equals(trialResult(context, which, true))) return 2;
		return "ok".equals(trialResult(context, which, false)) ? 1 : 0;
	}

	/**
	 * いつも CPU標準 で動かすモデル。人物（RT-DETR）は ONNX Runtime 1.22 の XNNPACK/NNAPI が
	 * モデルを読み込む段階で落ちる（INT8 の Q/DQ の組を調べるところ。QDQ形式・QOperator形式とも、
	 * Pixel 7 Pro で確認 2026-12-14）。試しても毎回落ちるだけなので、試さない。
	 */
	static boolean cpuOnly(String which) {
		return "rt1280".equals(which);
	}

	/**
	 * 人物640は XNNPACK/NNAPI は試さず、GPU（LiteRT、前半 rtdetr-640-enc.tfl）だけ試す。
	 * 通れば GPU、だめなら ONNX Runtime の CPU（INT8）。結果は本体へ NNAPI のビットで渡す（ccm-core motion）。
	 */
	static boolean gpuOnly(String which) {
		// v0.4.1: 表情（wd-convnext）も GPU だけ試す。だめなら LiteRT の CPU
		return "rt640".equals(which) || "tagger".equals(which);
	}

	public static String trialResult(Context context, String which, boolean nnapi) {
		return trialResult(context, which, nnapi ? "nnapi" : "");
	}

	/** mode: "" XNNPACK、"nnapi"、"gpu"（LiteRT） */
	public static synchronized String trialResult(Context context, String which, String mode) {
		File modelDir = sModelDir;
		boolean nnapi = "nnapi".equals(mode);
		String accelName = nnapi ? "NNAPI" : "gpu".equals(mode) ? "GPU" : "XNNPACK";
		String key = trialKey(context, modelDir, mode.isEmpty() ? which : mode + ":" + which);
		if (key == null) return null;
		File dir = trialDir(context);
		File done = new File(dir, key);
		if (done.isFile()) return readText(done);
		File trying = new File(dir, key + ".try");
		if (trying.isFile() && !trialRunning(context) && !sDiagRunning) {
			// 試している途中で試しのプロセスが消えた = その方式で落ちた（GPU診断が止めたときは除く）。
			// アプリの入れ直しやユーザーの停止で終わったときは落ちたにせず、もう一度試す
			if (CcmCrashInfo.trialStoppedFromOutside(context, trying.lastModified())) {
				trying.delete();
				log(LOG_INFO, accelName + "の試し " + which + " はアプリの入れ直しなどで止まったので、もう一度試す");
				return null;
			}
			String stage = readText(trying);
			writeText(done, "crash");
			trying.delete();
			String info = CcmCrashInfo.collect(context, accelName + " " + which, stage);
			String fallback = nnapi && "ok".equals(trialResult(context, which, false)) ? "XNNPACK" : "gpu".equals(mode) ? "CPU" : CcmModels.t("CPU標準", "the standard CPU", "标准CPU");
			appendDiag(accelName + "の試しで落ちた: " + which + "（このモデルは " + fallback + " で動かす。本体は落ちていない）"
					+ (info != null ? "\n  " + info.replace("\n", "\n  ") : ""));
			log(LOG_WARN, accelName + CcmModels.t("の試しで落ちた: ", " crashed in its trial: ", " 试运行时崩溃: ") + which + " → " + fallback);
			return "crash";
		}
		return null;
	}

	/** 動きのモデルのうち XNNPACK で動かしてよいもの（ccm-core motion::XNN_* のビット） */
	private static int motionXnnMask(Context context, int motion) {
		int mask = 0;
		String people = motion == 3 ? "rt1280" : motion == 2 ? "rt640" : null;
		String[] which = {people, "tagger", "letters"};
		for (int i = 0; i < 3; i++) {
			if (which[i] == null) continue;
			int a = bestAccel(context, which[i]);
			if (a > 0) mask |= 1 << i;
			if (a == 2) mask |= 8 << i;   // ccm-core motion::XNN_NNAPI_SHIFT
		}
		return mask;
	}

	/** 着色の GPU の試しの結果。自分のモデルを選んでいれば、その V6 の GPU 版の試し */
	static String colorGpuTrial(Context context) {
		if (CcmModels.userModel(context) != null) return trialResult(context, "v6", "gpu");
		return trialResult(context, "color", "gpu");
	}

	/** 着色の GPU（標準の GPU 版か自分の V6 の GPU 版）をまだ試し終えていない（そのあいだは CPU で塗る） */
	public static boolean colorGpuPending(Context context) {
		// 画面のゲージから何度も呼ばれるので、ファイルを見るのは3秒に1回
		long now = android.os.SystemClock.elapsedRealtime();
		if (now - sPendingAt < 3000) return sPending;
		boolean p = false;
		if (sModelDir != null && accel(context) != 0) {
			boolean user = CcmModels.userModel(context) != null;
			String which = user ? "v6" : "color";
			p = trialKey(context, sModelDir, "gpu:" + which) != null && trialResult(context, which, "gpu") == null;
		}
		sPending = p;
		sPendingAt = now;
		return p;
	}

	private static volatile boolean sPending;
	private static volatile long sPendingAt = -10_000;

	/** 着色を GPU（LiteRT）で動かしてよいか（速さ優先の設定で、試しが通ったとき） */
	static boolean colorGpu(Context context) {
		String r = colorGpuTrial(context);
		return accel(context) != 0 && r != null && (r.equals("ok") || r.startsWith("ok:"));
	}

	/** 着色の GPU の試しで答えが合った細かさ（0 FP16、1 FP16＋FP32計算、2 FP32） */
	static int colorGpuPrecision(Context context) {
		String r = colorGpuTrial(context);
		if (r == null || !r.startsWith("ok:")) return 0;
		try {
			return Math.max(0, Math.min(2, Integer.parseInt(r.substring(3).trim())));
		} catch (NumberFormatException e) {
			return 0;
		}
	}

	/** まだ試していないモデル（今の設定で使うもの） */
	private static java.util.ArrayList<String> untried(Context context) {
		java.util.ArrayList<String> list = new java.util.ArrayList<>();
		// 実際に動かす段階で（動きのモデルがそろっていなければ段階1 = 人物・表情・擬音のモデルは使わないので試さない）
		int motion = effectiveMotionMode(context, motionMode(context));
		for (String[] m : TRIAL_MODELS) {
			String which = m[0];
			if (which.equals("rt640") && motion != 2) continue;
			if (which.equals("rt1280") && motion != 3) continue;
			if ((which.equals("tagger") || which.equals("letters")) && motion < 2) continue;
			if (cpuOnly(which)) continue;
			if (gpuOnly(which)) {
				// GPU は一番効くので先に試す
				if (trialKey(context, sModelDir, "gpu:" + which) != null && trialResult(context, which, "gpu") == null) list.add(0, "gpu:" + which);
				continue;
			}
			if (trialKey(context, sModelDir, which) == null) continue;
			// 自分のモデルを選んでいるあいだは標準の着色（ColorUNet）を使わないので試さない（CPU の答え作りだけで数十秒かかり、
			// 自分の V6 の GPU の試しが後回しになる）。標準に戻したときに試す
			if (which.equals("color") && CcmModels.userModel(context) != null) continue;
			// 着色は GPU も試す（一番効くので先に）
			if (which.equals("color") && accel(context) != 0 && trialKey(context, sModelDir, "gpu:color") != null
					&& trialResult(context, which, "gpu") == null) list.add(0, "gpu:color");
			// 擬音は GPU（前半 LiteRT）を先に試す。ONNX Runtime の NNAPI は試さない（組み込めない端末が多く、GPU の方が効く）
			if (which.equals("letters")) {
				if (accel(context) != 0 && trialKey(context, sModelDir, "gpu:letters") != null && trialResult(context, which, "gpu") == null) list.add(0, "gpu:letters");
				if (trialResult(context, which, false) == null) list.add(which);
				continue;
			}
			// NNAPI を選んでいても XNNPACK も試す（NNAPI で落ちたモデルの戻り先）
			if (trialResult(context, which, false) == null) list.add(which);
			if (accel(context) == 2 && trialResult(context, which, true) == null) list.add("nnapi:" + which);
		}
		// 標準の着色の GPU も一番先に（毎ページ使うので一番効く。表情・人物の GPU の試しより前）
		if (list.remove("gpu:color")) list.add(0, "gpu:color");
		// 自分の V6 の GPU 版を置いていれば、それを一番先に（着色は毎ページ使うので一番効く。人物の GPU の試しより前）
		if (accel(context) != 0 && trialKey(context, sModelDir, "gpu:v6") != null && trialResult(context, "v6", "gpu") == null) list.add(0, "gpu:v6");
		return list;
	}

	/** 設定の「実行方式」に出す、試した結果の要約 */
	public static String xnnSummary(Context context) {
		if (!useXnnpack(context)) return "";
		StringBuilder sb = new StringBuilder();
		String[][] names = {{"color", CcmModels.t("着色", "Coloring", "上色")}, {"rt640", CcmModels.t("人物", "People", "人物")}, {"rt1280", CcmModels.t("人物", "People", "人物")}, {"tagger", CcmModels.t("表情", "Expressions", "表情")}, {"letters", CcmModels.t("擬音", "Sound effects", "拟声词")}};
		int want = motionMode(context);
		int motion = effectiveMotionMode(context, want);
		for (String[] n : names) {
			if (n[0].equals("rt640") && motion != 2) continue;
			if (n[0].equals("rt1280") && motion != 3) continue;
			if ((n[0].equals("tagger") || n[0].equals("letters")) && motion < 2) continue;
			if (cpuOnly(n[0])) {
				if (sb.length() > 0) sb.append(CcmModels.t("・", ", ", "・"));
				sb.append(n[1]).append(CcmModels.t(" CPU（固定）", " CPU (fixed)", " CPU（固定）"));
				continue;
			}
			if (gpuOnly(n[0])) {
				String r = trialResult(context, n[0], "gpu");
				boolean noGpuModel = trialKey(context, sModelDir, "gpu:" + n[0]) == null;
				String v = noGpuModel ? "CPU" : r == null ? CcmModels.t("試し中", "testing", "试运行中") : r.equals("ok") ? "GPU" : r.startsWith("ok:") ? CcmModels.t("GPU（", "GPU (", "GPU（") + (r.endsWith("2") ? "FP32" : CcmModels.t("FP16＋FP32計算", "FP16 + FP32 math", "FP16＋FP32计算")) + CcmModels.t("）", ")", "）") : r.equals("crash") ? CcmModels.t("CPU（GPUで落ちる）", "CPU (crashes on GPU)", "CPU（GPU 会崩溃）")
						: r.contains("different") ? CcmModels.t("CPU（GPUで答えが違う）", "CPU (GPU result differs)", "CPU（GPU 结果不同）") : r.contains("速くない") ? CcmModels.t("CPU（GPUが速くない）", "CPU (GPU is not faster)", "CPU（GPU 不更快）") : CcmModels.t("CPU（GPUは使えない）", "CPU (GPU not available)", "CPU（GPU 不可用）");
				if (sb.length() > 0) sb.append(CcmModels.t("・", ", ", "・"));
				sb.append(n[1]).append(" ").append(v);
				continue;
			}
			String r = xnnTrialResult(context, n[0]);
			String a = accelName(context);
			int best = bestAccel(context, n[0]);
			String use = best == 2 ? "NNAPI" : best == 1 ? "XNNPACK" : "CPU";
			String v = r == null ? CcmModels.t("試し中", "testing", "试运行中") : r.equals("ok") ? a : r.equals("crash") ? use + CcmModels.t("（", " (", "（") + a + CcmModels.t("で落ちる）", " crashes)", " 会崩溃）") : use;
			if (n[0].equals("color") && CcmModels.userModel(context) != null) {
				// 自分のモデルは CPU 標準。V6 の GPU 版を置いていれば、その試しの結果
				String g = trialKey(context, sModelDir, "gpu:v6") == null ? null : trialResult(context, "v6", "gpu");
				v = trialKey(context, sModelDir, "gpu:v6") == null ? CcmModels.t("自分のモデル CPU", "Your own model CPU", "自己的模型 CPU") : g == null ? CcmModels.t("自分のV6 GPU試し中", "Your own V6 testing GPU", "自己的V6 GPU试运行中") : g.equals("ok") || g.startsWith("ok:") ? CcmModels.t("自分のV6 GPU", "Your own V6 GPU", "自己的V6 GPU") + (g.startsWith("ok:") ? CcmModels.t("（", " (", "（") + new String[]{"FP16", CcmModels.t("FP16＋FP32計算", "FP16 + FP32 math", "FP16＋FP32计算"), "FP32"}[colorGpuPrecision(context)] + CcmModels.t("）", ")", "）") : "")
						: g.equals("crash") ? CcmModels.t("自分のV6 CPU（GPUで落ちる）", "Your own V6 CPU (crashes on GPU)", "自己的V6 CPU（GPU 会崩溃）") : g.contains("different") ? CcmModels.t("自分のV6 CPU（GPUで答えが違う）", "Your own V6 CPU (GPU result differs)", "自己的V6 CPU（GPU 结果不同）") : g.contains("速くない") ? CcmModels.t("自分のV6 CPU（GPUが速くない）", "Your own V6 CPU (GPU is not faster)", "自己的V6 CPU（GPU 不更快）") : CcmModels.t("自分のV6 CPU（GPUは使えない）", "Your own V6 CPU (GPU not available)", "自己的V6 CPU（GPU 不可用）");
			} else if (n[0].equals("letters") && trialKey(context, sModelDir, "gpu:letters") != null) {
				String g = trialResult(context, "letters", "gpu");
				String c = best == 1 ? "XNNPACK" : "CPU";
				v = g == null ? CcmModels.t("GPU試し中・", "testing GPU, ", "GPU试运行中・") + c : g.equals("ok") ? "GPU" : g.equals("crash") ? c + CcmModels.t("（GPUで落ちる）", " (crashes on GPU)", "（GPU 会崩溃）")
						: g.contains("different") ? c + CcmModels.t("（GPUで答えが違う）", " (GPU result differs)", "（GPU 结果不同）") : g.contains("速くない") ? c + CcmModels.t("（GPUが速くない）", " (GPU is not faster)", "（GPU 不更快）") : c + CcmModels.t("（GPUは使えない）", " (GPU not available)", "（GPU 不可用）");
			} else if (n[0].equals("color") && trialKey(context, sModelDir, "gpu:color") != null) {
				String g = trialResult(context, "color", "gpu");
				v = g == null ? CcmModels.t("GPU試し中・", "testing GPU, ", "GPU试运行中・") + v : g.equals("ok") || g.startsWith("ok:") ? "GPU" + (g.startsWith("ok:") ? CcmModels.t("（", " (", "（") + new String[]{"FP16", CcmModels.t("FP16＋FP32計算", "FP16 + FP32 math", "FP16＋FP32计算"), "FP32"}[colorGpuPrecision(context)] + CcmModels.t("）", ")", "）") : "") + CcmModels.t("（横長はCPU ", " (wide pages: CPU ", "（横向页用CPU ") + v + CcmModels.t("）", ")", "）") : g.equals("crash") ? v + CcmModels.t("（GPUで落ちる）", " (crashes on GPU)", "（GPU 会崩溃）")
						: g.contains("different") ? v + CcmModels.t("（GPUで答えが違う）", " (GPU result differs)", "（GPU 结果不同）") : g.contains("速くない") ? v + CcmModels.t("（GPUが速くない）", " (GPU is not faster)", "（GPU 不更快）") : v + CcmModels.t("（GPUは使えない）", " (GPU not available)", "（GPU 不可用）");
			}
			if (sb.length() > 0) sb.append(CcmModels.t("・", ", ", "・"));
			sb.append(n[1]).append(" ").append(v);
		}
		if (want >= 2 && motion < 2) {
			if (sb.length() > 0) sb.append(CcmModels.t("・", ", ", "・"));
			sb.append(CcmModels.t("動き 段階1（動きのモデルがそろっていない）", "Motion stage 1 (motion models are incomplete)", "动作 阶段1（动作模型不齐全）"));
		}
		return sb.toString();
	}

	/** GPU の試しの結果が「速くない」で、差が大きくない（GPU が CPU の2倍以内）。混んでいただけかもしれない。 */
	static boolean nearlyFast(String result) {
		java.util.regex.Matcher m = SLOW.matcher(result == null ? "" : result);
		return m.find() && Long.parseLong(m.group(1)) <= 2 * Long.parseLong(m.group(2));
	}

	/**
	 * 速さは着色や操作と重なると悪く出るので、惜しかった GPU の試しは、次のアプリの起動で測り直す（2回まで）。
	 * 結果のファイルを消すと、まだ試していない扱いになる。
	 */
	private static void retimeSlowGpu(File[] files) {
		if (sSlowChecked) return;
		sSlowChecked = true;
		if (files == null) return;
		for (File f : files) {
			if (!f.getName().matches("gpu-[a-z0-9]+-[0-9]+-[0-9]+") || !f.isFile() || !nearlyFast(readText(f))) continue;
			File count = new File(f.getPath() + ".again");
			String n = count.isFile() ? readText(count) : "0";
			if (!"0".equals(n) && !"1".equals(n)) continue;
			writeText(count, "0".equals(n) ? "1" : "2");
			//noinspection ResultOfMethodCallIgnored
			f.delete();
			log(LOG_INFO, "GPUの速さを測り直します: " + f.getName());
		}
	}

	/**
	 * まだ試していないモデルを別プロセスで試す（XNNPACK 優先のときだけ）。終わったら設定を渡し直し、
	 * 通ったモデルから XNNPACK に切り替わる。試しのプロセスが落ちたら、残りを続けて試す。
	 */
	public static synchronized void startXnnTrials(Context context) {
		final Context app = context.getApplicationContext();
		if (!sLoaded || sModelDir == null || !useXnnpack(app) || sDiagRunning) return;
		if (sTrialWatch != null && sTrialWatch.isAlive()) return;
		// アプリの入れ直しなどで止まった試しの残り（.try）を片付ける（今の設定で使わないモデルの分も）。
		// 前に入れた版の結果は二度と使わない（鍵に入れた日時が入る）ので消す
		if (!trialRunning(app)) {
			File[] tries = trialDir(app).listFiles();
			String stamp = "-" + appStamp(app);
			if (tries != null) {
				for (File f : tries) {
					String n = f.getName();
					String base = n.endsWith(".try") ? n.substring(0, n.length() - 4) : n.endsWith(".again") ? n.substring(0, n.length() - 6) : n;
					if (base.matches("[a-z0-9-]+-[0-9]+-[0-9]+") && !base.endsWith(stamp)) {
						//noinspection ResultOfMethodCallIgnored
						f.delete();
						continue;
					}
					if (n.endsWith(".try") && CcmCrashInfo.trialStoppedFromOutside(app, f.lastModified())) {
						//noinspection ResultOfMethodCallIgnored
						f.delete();
					}
				}
			}
			retimeSlowGpu(trialDir(app).listFiles());
		}
		if (sTrialStarts >= 14 || untried(app).isEmpty()) return;
		sTrialWatch = new Thread(() -> {
			// 試しのプロセスは startService だけだと裏の扱い（小さいコアだけ）になり、CPUの答え作りが何倍も遅い
			// （Pixel で V6 が 27秒）。本体からつないでおくと、本体が前面のあいだは同じ扱いで動く
			android.content.ServiceConnection conn = new android.content.ServiceConnection() {
				@Override public void onServiceConnected(android.content.ComponentName n, android.os.IBinder b) { }
				@Override public void onServiceDisconnected(android.content.ComponentName n) { }
			};
			boolean bound = false;
			try {
				bound = app.bindService(new android.content.Intent(app, CcmTrialService.class), conn, Context.BIND_IMPORTANT);
			} catch (Exception e) {
				log(LOG_WARN, CcmModels.t("試しのプロセスにつなげない: ", "Cannot reach the trial process: ", "无法连接试运行进程: ") + e);
			}
			try {
				for (int round = 0; round < TRIAL_MODELS.length * 2 + 1; round++) {
					java.util.ArrayList<String> list = untried(app);
					if (list.isEmpty()) break;
					if (!trialRunning(app)) {
						android.content.Intent intent = new android.content.Intent(app, CcmTrialService.class);
						intent.putExtra(CcmTrialService.EXTRA_DIR, sModelDir.getAbsolutePath());
						intent.putExtra(CcmTrialService.EXTRA_WHICH, list.toArray(new String[0]));
						intent.putExtra(CcmTrialService.EXTRA_THREADS, threads(app));
						try {
							sTrialStarts++;
							app.startService(intent);
						} catch (Exception e) {
							log(LOG_WARN, accelName(app) + CcmModels.t("の試しを始められません: ", " trial cannot start: ", " 试运行无法开始: ") + e);
							return;
						}
						log(LOG_INFO, accelName(app) + "の試し: " + list);
					}
					// プロセスが立ち上がるのを待ち（最大10秒）、終わる（または落ちる）まで待つ。1モデル数秒〜十数秒
					for (int i = 0; i < 20 && !trialRunning(app); i++) {
						Thread.sleep(500);
					}
					// 1モデル終わるごとに本体へ渡す（全部終わるまで CPU標準 のままにしない）
					String seen = xnnSummary(app);
					for (int i = 0; i < 300 && trialRunning(app); i++) {
						Thread.sleep(1000);
						String now = xnnSummary(app);
						if (!now.equals(seen)) {
							seen = now;
							log(LOG_INFO, accelName(app) + "の試し途中: " + now);
							applySettings(app, null);
						}
					}
					Thread.sleep(500);
				}
				String summary = xnnSummary(app);
				log(LOG_INFO, accelName(app) + "の試し結果: " + summary);
				appendDiag(accelName(app) + "の試し結果: " + summary);
				applySettings(app, null);
			} catch (InterruptedException ignored) {
			} finally {
				if (bound) {
					try {
						app.unbindService(conn);
					} catch (Exception ignored) {
					}
				}
			}
		}, "ccm-xnn-trial");
		sTrialWatch.start();
	}
}
