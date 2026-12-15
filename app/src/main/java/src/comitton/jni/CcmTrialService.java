package src.comitton.jni;

import android.app.Service;
import android.content.Intent;
import android.os.IBinder;
import android.util.Log;

import java.io.File;

/**
 * XNNPACK の試し。アプリ本体とは別のプロセス（:ccmtrial）で、モデルを1つずつ XNNPACK で読み込んで
 * 作り物のページで1回動かす。ONNX Runtime の中で落ちても消えるのはこのプロセスだけで、
 * 本体（CallCcmLibrary.xnnTrialResult）は「試している途中で消えた」ことからそのモデルを CPU標準 にする。
 */
public class CcmTrialService extends Service {
	static final String EXTRA_DIR = "dir";
	static final String EXTRA_WHICH = "which";
	static final String EXTRA_THREADS = "threads";
	/** GPU診断: which は "方式:モデル"。結果は files/ccm-diag/ に（CcmDiag） */
	static final String EXTRA_DIAG = "diag";
	private static final String TAG = "CCM";
	private Thread mThread;

	@Override
	public int onStartCommand(Intent intent, int flags, int startId) {
		if (intent == null || mThread != null) {
			return START_NOT_STICKY;
		}
		final String dirPath = intent.getStringExtra(EXTRA_DIR);
		final String[] which = intent.getStringArrayExtra(EXTRA_WHICH);
		final int threads = intent.getIntExtra(EXTRA_THREADS, 4);
		final boolean diag = intent.getBooleanExtra(EXTRA_DIAG, false);
		mThread = new Thread(() -> {
			try {
				if (diag) runDiag(dirPath, which, threads);
				else run(dirPath, which, threads);
			} finally {
				stopSelf();
				// 読み込んだモデルのメモリをすぐ返す
				android.os.Process.killProcess(android.os.Process.myPid());
			}
		}, "ccm-xnn-trial");
		mThread.start();
		return START_NOT_STICKY;
	}

	private void run(String dirPath, String[] which, int threads) {
		if (dirPath == null || which == null || !CallCcmLibrary.load()) {
			return;
		}
		File modelDir = new File(dirPath);
		CallCcmLibrary.setLiteRtCache(this);
		File out = CallCcmLibrary.trialDir(this);
		if (!out.exists() && !out.mkdirs()) {
			return;
		}
		for (String w : which) {
			String key = CallCcmLibrary.trialKey(this, modelDir, w);
			if (key == null) continue;
			File done = new File(out, key);
			if (done.isFile()) continue;
			File trying = new File(out, key + ".try");
			CallCcmLibrary.writeText(trying, "trying " + w + " threads=" + threads + "\n");
			long start = android.os.SystemClock.uptimeMillis();
			String answer;
			try {
				// 落ちたときに 手順・シグナル・落ちた場所 がこの .try ファイルに残る（本体が拾ってログへ）
				CallCcmLibrary.nativeTrialBegin(trying.getAbsolutePath());
				answer = CallCcmLibrary.nativeXnnTrial(dirPath, CallCcmLibrary.trialArg(this, w), threads, 1152, 768);
				CallCcmLibrary.nativeTrialEnd();
			} catch (Throwable e) {
				answer = "error: " + e;
			}
			if (answer == null || answer.isEmpty()) answer = "error: no answer";
			CallCcmLibrary.writeText(done, answer);
			trying.delete();
			Log.i(TAG, "XNNPACKの試し " + w + ": " + answer + "（" + (android.os.SystemClock.uptimeMillis() - start) + "ms）");
		}
	}

	/** GPU診断: 1項目ずつ読み込み時間と3回分の時間を測る。落ちたら .try が残る（CcmDiag が拾う） */
	private void runDiag(String dirPath, String[] which, int threads) {
		if (dirPath == null || which == null || !CallCcmLibrary.load()) {
			return;
		}
		CallCcmLibrary.setLiteRtCache(this);
		File out = CcmDiag.dir(this);
		if (!out.exists() && !out.mkdirs()) {
			return;
		}
		for (String w : which) {
			String key = CcmDiag.fileName(w);
			File done = new File(out, key);
			if (done.isFile()) continue;
			File trying = new File(out, key + ".try");
			CallCcmLibrary.writeText(trying, "diag " + w + " threads=" + threads + "\n");
			long start = android.os.SystemClock.uptimeMillis();
			String answer;
			try {
				CallCcmLibrary.nativeTrialBegin(trying.getAbsolutePath());
				String[] p = w.split(":", 3);
				if (p.length == 3 && p[1].equals("dg")) {
					answer = diagModel(p[2], p[0].equals("gpu"), threads, trying);
				} else if (p.length == 3 && p[1].equals("v6")) {
					answer = CallCcmLibrary.nativeXnnTrial(dirPath, "gpuacc:v6:" + p[2], threads, 1152, 768);
				} else if (p.length == 3 && p[1].equals("acc")) {
					answer = CallCcmLibrary.nativeXnnTrial(dirPath, "gpuacc:" + p[2], threads, 1152, 768);
				} else if (p.length == 3 && p[1].equals("pmc")) {
					String f = CallCcmLibrary.gpuFile(p[2]);
					answer = f == null ? "error: no model" : CcmLiteRt.diag(new File(dirPath, f).getPath(), true, threads, true);
				} else if (p.length == 3 && p[1].equals("pm")) {
					String f = CallCcmLibrary.gpuFile(p[2]);
					CallCcmLibrary.writeText(trying, "diag " + w + " " + f + " を開いて組み込む\n");
					answer = f == null ? "error: no model" : CcmLiteRt.diag(new File(dirPath, f).getPath(), p[0].equals("gpu"), threads);
				} else {
					answer = CallCcmLibrary.nativeXnnTrial(dirPath, "diag:" + w, threads, 1152, 768);
				}
				CallCcmLibrary.nativeTrialEnd();
			} catch (Throwable e) {
				answer = "error: " + e;
			}
			if (answer == null || answer.isEmpty()) answer = "error: no answer";
			long ms = android.os.SystemClock.uptimeMillis() - start;
			CallCcmLibrary.writeText(done, answer + "（全体" + ms + "ms）");
			trying.delete();
			Log.i(TAG, "GPU診断 " + w + ": " + answer + "（" + ms + "ms）");
		}
	}

	/**
	 * 診断用モデル（assets/ccm-diag/NAME.tfdiag、重みは置き換え済みで速さと GPU に載るかだけを見る）を
	 * その場で取り出して LiteRT で測り、終わったら消す（大きいので1つずつ）
	 */
	private String diagModel(String name, boolean gpu, int threads, File trying) {
		File tmp = new File(getCacheDir(), "ccm-diag-model.tflite");
		//noinspection ResultOfMethodCallIgnored
		tmp.delete();
		try {
			CallCcmLibrary.writeText(trying, "diag dg:" + name + " 取り出し\n");
			try (java.io.InputStream in = getAssets().open("ccm-diag/" + name + ".tfdiag");
				 java.io.OutputStream out = new java.io.FileOutputStream(tmp)) {
				byte[] buf = new byte[1 << 20];
				int n;
				while ((n = in.read(buf)) > 0) out.write(buf, 0, n);
			} catch (java.io.IOException e) {
				long free = getCacheDir().getUsableSpace() / (1024 * 1024);
				return "error: 取り出せない（空き" + free + "MB）: " + e.getMessage();
			}
			CallCcmLibrary.writeText(trying, "diag dg:" + name + " " + (gpu ? "GPU" : "CPU") + " 読み込み・実行 " + (tmp.length() / (1024 * 1024)) + "MB\n");
			return CcmLiteRt.diag(tmp.getAbsolutePath(), gpu, threads);
		} finally {
			//noinspection ResultOfMethodCallIgnored
			tmp.delete();
		}
	}

	@Override
	public IBinder onBind(Intent intent) {
		// 本体がつなぐのは、試しのプロセスを本体と同じ優先度（前面）で動かしてもらうためだけ
		return new android.os.Binder();
	}
}
