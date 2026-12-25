package src.comitton.jni;

import android.app.ActivityManager;
import android.app.ApplicationExitInfo;
import android.content.Context;
import android.content.Intent;
import android.net.Uri;
import android.os.Build;

import java.io.BufferedReader;
import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.InputStream;
import java.io.InputStreamReader;
import java.nio.charset.StandardCharsets;
import java.text.SimpleDateFormat;
import java.util.Arrays;
import java.util.Date;
import java.util.List;
import java.util.Locale;

/**
 * ComiColorMate: 落ちたときの情報を集める・ログをまとめて共有する。
 * <ul>
 * <li>試しのプロセス（:ccmtrial）が落ちたら、.try ファイルに残った「手順・シグナル・落ちた場所」と、
 * Android の終了記録（API 30+）・その時のこのアプリのログ（logcat）を files/ccm-crash/ に保存する。</li>
 * <li>「ログを共有」: 端末情報・設定・試しの結果・落ちた記録・アプリ内ログ・logcat を1つのテキストにして共有する。</li>
 * </ul>
 * 本の画像は入れない（ページ番号・ファイル名はログに出ることがある）。
 */
public final class CcmCrashInfo {
	private CcmCrashInfo() {
	}

	static File crashDir(Context c) {
		return new File(c.getApplicationContext().getFilesDir(), "ccm-crash");
	}

	static String now(String pattern) {
		return new SimpleDateFormat(pattern, Locale.US).format(new Date());
	}

	/**
	 * 試しで落ちたときに呼ぶ。.try の中身から短い要約（手順・シグナル・場所）を返し、
	 * 詳しい記録（終了記録・logcat）は裏で files/ccm-crash/ に書く。
	 */
	static String collect(Context context, String label, String tryText) {
		final Context app = context.getApplicationContext();
		final String text = tryText == null ? "" : tryText;
		new Thread(() -> {
			try {
				File dir = crashDir(app);
				if (!dir.exists() && !dir.mkdirs()) return;
				StringBuilder b = new StringBuilder();
				b.append("== ").append(label).append(" ").append(now("yyyy-MM-dd HH:mm:ss")).append(" ==\n");
				b.append("[試しの手順と落ちた場所]\n").append(text).append("\n");
				b.append(exitInfo(app, 3, true));
				b.append("[このアプリのログ（落ちる直前）]\n").append(logcat(800, true)).append("\n");
				CallCcmLibrary.writeText(new File(dir, now("MMdd-HHmmss") + "-" + label.replace(' ', '-').replace(':', '-') + ".txt"), b.toString());
				// 古い記録は20件まで
				File[] files = dir.listFiles();
				if (files != null && files.length > 20) {
					Arrays.sort(files, (x, y) -> Long.compare(x.lastModified(), y.lastModified()));
					for (int i = 0; i < files.length - 20; i++) {
						//noinspection ResultOfMethodCallIgnored
						files[i].delete();
					}
				}
			} catch (Throwable ignored) {
			}
		}, "ccm-crash-info").start();
		return summary(text);
	}

	/** .try の中身から1〜4行の要約: 最後の手順・シグナル・落ちた場所（最初の数フレーム） */
	static String summary(String text) {
		String stage = null, crash = null;
		java.util.ArrayList<String> all = new java.util.ArrayList<>();
		for (String line : text.split("\n")) {
			String l = line.trim();
			if (l.isEmpty()) continue;
			if (l.startsWith("crash:")) {
				crash = l.substring("crash:".length()).trim();
			}
			else if (l.startsWith("#")) {
				all.add(l.replaceFirst("^#\\d+ pc ", ""));
			}
			else if (crash == null) {
				stage = l;
			}
		}
		// 先頭は記録する側（シグナルの受け口と戻り口）なので、その次から4つ
		int from = 0;
		for (int i = 0; i < Math.min(4, all.size()); i++) {
			String f = all.get(i);
			if (f.contains("sigreturn") || f.contains("vdso") || (i == 0 && f.startsWith("libccm_core.so"))) from = i + 1;
		}
		StringBuilder frames = new StringBuilder();
		for (int i = from; i < Math.min(from + 4, all.size()); i++) {
			if (frames.length() > 0) frames.append(" / ");
			frames.append(all.get(i));
		}
		StringBuilder b = new StringBuilder();
		if (stage != null) b.append("手順: ").append(stage);
		if (crash != null) b.append(b.length() > 0 ? "\n" : "").append("シグナル: ").append(crash);
		else b.append(b.length() > 0 ? "\n" : "").append("シグナルの記録なし（Javaの外で強制終了した可能性）");
		if (frames.length() > 0) b.append("\n場所: ").append(frames);
		return b.toString();
	}

	/** Android の終了記録（API 30+）。trialOnly なら :ccmtrial だけ */
	static String exitInfo(Context context, int max, boolean trialOnly) {
		if (Build.VERSION.SDK_INT < 30) {
			return "[Androidの終了記録] この端末の Android では取れません（11以上）\n\n";
		}
		StringBuilder b = new StringBuilder("[Androidの終了記録]\n");
		try {
			ActivityManager am = (ActivityManager) context.getSystemService(Context.ACTIVITY_SERVICE);
			List<ApplicationExitInfo> list = am.getHistoricalProcessExitReasons(context.getPackageName(), 0, 20);
			int n = 0;
			for (ApplicationExitInfo e : list) {
				boolean trial = e.getProcessName() != null && e.getProcessName().endsWith(":ccmtrial");
				if (trialOnly && !trial) continue;
				if (n++ >= max) break;
				b.append(new SimpleDateFormat("MM/dd HH:mm:ss", Locale.US).format(new Date(e.getTimestamp())))
						.append(" ").append(e.getProcessName())
						.append(" 理由=").append(reasonName(e.getReason()))
						.append(" 状態=").append(e.getStatus())
						.append(" pid=").append(e.getPid());
				if (e.getDescription() != null) b.append(" ").append(e.getDescription());
				b.append("\n");
				if (e.getReason() == ApplicationExitInfo.REASON_CRASH_NATIVE || e.getReason() == ApplicationExitInfo.REASON_CRASH) {
					String t = traceStrings(e);
					if (t != null && !t.isEmpty()) b.append(t).append("\n");
				}
			}
			if (n == 0) b.append("（記録なし）\n");
		} catch (Throwable t) {
			b.append("取れません: ").append(t).append("\n");
		}
		return b.append("\n").toString();
	}

	private static String reasonName(int r) {
		switch (r) {
			case ApplicationExitInfo.REASON_CRASH_NATIVE: return "ネイティブで落ちた";
			case ApplicationExitInfo.REASON_CRASH: return "Javaで落ちた";
			case ApplicationExitInfo.REASON_ANR: return "応答なし";
			case ApplicationExitInfo.REASON_LOW_MEMORY: return "メモリ不足";
			case ApplicationExitInfo.REASON_SIGNALED: return "シグナルで終了";
			case ApplicationExitInfo.REASON_EXIT_SELF: return "自分で終了";
			case ApplicationExitInfo.REASON_USER_REQUESTED: return "ユーザーが終了";
			case ApplicationExitInfo.REASON_OTHER: return "その他";
			default: return String.valueOf(r);
		}
	}

	/**
	 * 落ちた記録（tombstone、Android 12 からは protobuf）から読める文字だけ抜き出す。
	 * 中断メッセージ・ライブラリ名・関数名が入る。長いので最大60行。
	 */
	private static String traceStrings(ApplicationExitInfo e) {
		try (InputStream in = e.getTraceInputStream()) {
			if (in == null) return null;
			ByteArrayOutputStream out = new ByteArrayOutputStream();
			byte[] buf = new byte[8192];
			int n, total = 0;
			while ((n = in.read(buf)) > 0 && total < 2 * 1024 * 1024) {
				out.write(buf, 0, n);
				total += n;
			}
			byte[] data = out.toByteArray();
			StringBuilder b = new StringBuilder("  （落ちた記録から読める文字）\n");
			StringBuilder cur = new StringBuilder();
			int lines = 0;
			String last = null;
			for (int i = 0; i <= data.length && lines < 60; i++) {
				int c = i < data.length ? data[i] & 0xff : 0;
				if (c >= 0x20 && c < 0x7f) {
					cur.append((char) c);
					continue;
				}
				if (cur.length() >= 6) {
					String s = cur.toString();
					boolean useful = s.contains(".so") || s.contains("abort") || s.contains("Abort") || s.contains("onnx")
							|| s.contains("Ort") || s.contains("nnapi") || s.contains("NNAPI") || s.contains("xnn") || s.contains("signal")
							|| s.contains("SIG") || s.contains("::") || s.contains("Error") || s.contains("error");
					if (useful && !s.equals(last)) {
						b.append("  ").append(s.length() > 160 ? s.substring(0, 160) : s).append("\n");
						last = s;
						lines++;
					}
				}
				cur.setLength(0);
			}
			return b.toString();
		} catch (Throwable t) {
			return "  落ちた記録を読めません: " + t;
		}
	}

	/** このアプリ（同じユーザーID）の logcat の最後の行。filtered なら着色・ONNX・落ちた関係だけ */
	static String logcat(int lines, boolean filtered) {
		StringBuilder b = new StringBuilder();
		Process p = null;
		try {
			p = new ProcessBuilder("logcat", "-d", "-v", "threadtime", "-t", String.valueOf(lines * (filtered ? 4 : 1))).redirectErrorStream(true).start();
			try (BufferedReader r = new BufferedReader(new InputStreamReader(p.getInputStream(), StandardCharsets.UTF_8))) {
				String line;
				java.util.ArrayDeque<String> keep = new java.util.ArrayDeque<>();
				while ((line = r.readLine()) != null) {
					if (filtered) {
						String l = line.toLowerCase(Locale.ROOT);
						if (!(line.contains(" CCM") || l.contains("onnx") || l.contains("nnapi") || l.contains("xnnpack")
								|| line.contains("AndroidRuntime") || line.contains(" DEBUG") || line.contains(" libc ")
								|| l.contains("tflite") || l.contains("neuralnetworks") || l.contains("crash") || l.contains("fatal"))) {
							continue;
						}
					}
					keep.addLast(line);
					if (keep.size() > lines) keep.removeFirst();
				}
				for (String l : keep) b.append(l).append("\n");
			}
		} catch (Throwable t) {
			b.append("logcat を読めません: ").append(t).append("\n");
		} finally {
			if (p != null) p.destroy();
		}
		return b.toString();
	}

	private static String readText(File f) {
		try {
			return new String(java.nio.file.Files.readAllBytes(f.toPath()), StandardCharsets.UTF_8);
		} catch (Exception e) {
			return "";
		}
	}

	/** 端末の情報（共有するログ・GPU診断の頭） */
	static String deviceInfo(Context app) {
		StringBuilder b = new StringBuilder();
		b.append("[端末]\n");
		b.append("機種: ").append(Build.MANUFACTURER).append(" ").append(Build.MODEL).append(" (").append(Build.DEVICE).append(")\n");
		if (Build.VERSION.SDK_INT >= 31) {
			b.append("SoC: ").append(Build.SOC_MANUFACTURER).append(" ").append(Build.SOC_MODEL).append("\n");
		}
		b.append("ハード: ").append(Build.HARDWARE).append(" / ABI ").append(Arrays.toString(Build.SUPPORTED_ABIS)).append("\n");
		b.append("Android: ").append(Build.VERSION.RELEASE).append(" (API ").append(Build.VERSION.SDK_INT).append(") ").append(Build.FINGERPRINT).append("\n");
		try {
			android.content.pm.PackageInfo info = app.getPackageManager().getPackageInfo(app.getPackageName(), 0);
			b.append("アプリ: ").append(app.getPackageName()).append(" ").append(info.versionName).append(" (").append(info.versionCode).append(")")
					// 試用版は版の番号が同じなので、作った日時で見分ける
					.append(" 作成 ").append(new java.text.SimpleDateFormat("MM-dd HH:mm", java.util.Locale.ROOT).format(new java.util.Date(jp.dip.muracoro.comittonx.BuildConfig.BUILD_DATE))).append("\n");
		} catch (Exception ignored) {
		}
		ActivityManager am = (ActivityManager) app.getSystemService(Context.ACTIVITY_SERVICE);
		if (am != null) {
			ActivityManager.MemoryInfo mi = new ActivityManager.MemoryInfo();
			am.getMemoryInfo(mi);
			b.append("メモリ: 全体 ").append(mi.totalMem / 1048576).append("MB・空き ").append(mi.availMem / 1048576).append("MB\n");
		}
		b.append("CPU: ").append(Runtime.getRuntime().availableProcessors()).append("コア\n\n");

		return b.toString();
	}

	/** 「ログを共有」用のテキスト（重いので裏で作る） */
	public static String buildShareText(Context context, String appLog) {
		Context app = context.getApplicationContext();
		StringBuilder b = new StringBuilder();
		b.append("ComittoNxX-CCMver ログ ").append(now("yyyy-MM-dd HH:mm:ss")).append("\n\n");
		b.append(deviceInfo(app));
		b.append("[設定]\n");
		b.append("実行方式: ").append(CallCcmLibrary.accel(app) == 0 ? "CPU標準" : CallCcmLibrary.accelName(app))
				.append("・スレッド ").append(CallCcmLibrary.threads(app))
				.append("・動き ").append(CallCcmLibrary.motionMode(app))
				.append("・AI着色 ").append(CallCcmLibrary.coloringPref(app) ? "オン" : "オフ")
				.append("・動き ").append(CallCcmLibrary.motionPref(app) ? "オン" : "オフ")
				.append("・保存上限 ").append(CallCcmLibrary.cacheLimitMb(app)).append("MB\n");
		b.append("試しの結果: ").append(CallCcmLibrary.xnnSummary(app)).append("\n");
		File[] trials = CallCcmLibrary.trialDir(app).listFiles();
		if (trials != null) {
			Arrays.sort(trials);
			for (File f : trials) {
				String t = readText(f).trim();
				if (t.length() > 300) t = t.substring(0, 300) + "…";
				b.append("  ").append(f.getName()).append(": ").append(t.replace("\n", " | ")).append("\n");
			}
		}
		b.append("\n");

		b.append("[AI着色・動きのログ（アプリ内）]\n").append(appLog).append("\n");

		b.append("[落ちた記録（試しのプロセス）]\n");
		File[] crashes = crashDir(app).listFiles();
		if (crashes == null || crashes.length == 0) {
			b.append("（なし）\n\n");
		}
		else {
			Arrays.sort(crashes, (x, y) -> Long.compare(y.lastModified(), x.lastModified()));
			for (int i = 0; i < Math.min(6, crashes.length); i++) {
				b.append(readText(crashes[i])).append("\n");
			}
		}
		b.append(exitInfo(app, 8, false));
		b.append("[logcat（このアプリ、着色・ONNX・落ちた関係）]\n").append(logcat(600, true));
		return b.toString();
	}

	/** 共有用ファイルを書いて共有の画面を出す。UIスレッドから呼ぶ（中で裏に回す） */
	public static void share(android.app.Activity activity, String appLog) {
		final Context app = activity.getApplicationContext();
		android.widget.Toast.makeText(activity, CcmModels.t("ログをまとめています…", "Collecting the log…", "正在整理日志…"), android.widget.Toast.LENGTH_SHORT).show();
		new Thread(() -> {
			String text = buildShareText(app, appLog);
			File dir = new File(app.getExternalCacheDir() != null ? app.getExternalCacheDir() : app.getCacheDir(), "ccm-log");
			//noinspection ResultOfMethodCallIgnored
			dir.mkdirs();
			File[] old = dir.listFiles();
			if (old != null) {
				for (File f : old) {
					//noinspection ResultOfMethodCallIgnored
					f.delete();
				}
			}
			File file = new File(dir, "ComittoNxX-CCMver-log-" + now("MMdd-HHmmss") + ".txt");
			CallCcmLibrary.writeText(file, text);
			activity.runOnUiThread(() -> {
				try {
					Uri uri = androidx.core.content.FileProvider.getUriForFile(app, app.getPackageName() + ".provider", file);
					Intent send = new Intent(Intent.ACTION_SEND);
					send.setType("text/plain");
					send.putExtra(Intent.EXTRA_STREAM, uri);
					send.putExtra(Intent.EXTRA_SUBJECT, file.getName());
					send.addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION);
					activity.startActivity(Intent.createChooser(send, CcmModels.t("ログを共有", "Share log", "分享日志")));
				} catch (Throwable t) {
					// ファイルで渡せないときは文字で（長いと切れる）
					Intent send = new Intent(Intent.ACTION_SEND);
					send.setType("text/plain");
					send.putExtra(Intent.EXTRA_TEXT, text.length() > 90000 ? text.substring(0, 90000) : text);
					activity.startActivity(Intent.createChooser(send, CcmModels.t("ログを共有", "Share log", "分享日志")));
				}
			});
		}, "ccm-log-share").start();
	}

	/**
	 * 試しのプロセスが、落ちたのではなくアプリの入れ直し・ユーザーの停止で終わったか（since 以降の一番新しい記録で）。
	 * そのときは途中だった試しを「落ちた」にしない。
	 */
	static boolean trialStoppedFromOutside(Context context, long since) {
		if (android.os.Build.VERSION.SDK_INT < 30) return false;
		try {
			ActivityManager am = (ActivityManager) context.getSystemService(Context.ACTIVITY_SERVICE);
			List<ApplicationExitInfo> list = am.getHistoricalProcessExitReasons(context.getPackageName(), 0, 20);
			// 新しい順に並んでいるので、since のあとの一番古い記録（その試しを終わらせた記録）を探す
			ApplicationExitInfo end = null;
			for (ApplicationExitInfo e : list) {
				if (e.getProcessName() == null || !e.getProcessName().endsWith(":ccmtrial")) continue;
				if (e.getTimestamp() + 2000 < since) break;
				end = e;
			}
			if (end == null) return false;
			int r = end.getReason();
			String d = end.getDescription() == null ? "" : end.getDescription();
			// 10 USER_REQUESTED, 11 USER_STOPPED, 15 PACKAGE_STATE_CHANGE, 16 PACKAGE_UPDATED
			return r == 10 || r == 11 || r == 15 || r == 16 || d.contains("PackageUpdate") || d.contains("force-stop");
		} catch (Throwable ignored) {
		}
		return false;
	}
}
