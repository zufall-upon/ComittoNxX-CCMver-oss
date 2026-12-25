package src.comitton.dialog;

import android.app.Activity;
import android.app.AlertDialog;
import android.os.Handler;
import android.os.Looper;
import android.widget.LinearLayout;
import android.widget.ProgressBar;
import android.widget.TextView;
import android.widget.Toast;

import java.io.File;
import java.io.FileOutputStream;
import java.io.InputStream;
import java.io.OutputStream;

import src.comitton.jni.CallCcmLibrary;

/**
 * v0.4.1: 自分の V6 を選んだら、端末で GPU 用のファイル（名前-gpu.tfl）を作る。
 * APK には重みを抜いた雛形（assets/ccm/v6-gpu.tp2）だけが入っていて、本人の v6_generator.onnx の重みを埋める。
 * できたら GPU の試し（CPU と答え合わせ）で使うか決める。できなければ今まで通り CPU で動く。
 */
public final class CcmV6Gpu {
	static final String ASSET = "ccm/v6-gpu.tp2";
	private static volatile boolean sRunning = false;

	private CcmV6Gpu() {
	}

	private static String t(String ja, String en, String zh) {
		return CcmMotionDialog.t(ja, en, zh);
	}

	/** 雛形から作るファイルの大きさ（雛形の頭に書いてある）。読めなければ -1 */
	static long templateOutSize(Activity a) {
		try (InputStream in = a.getAssets().open(ASSET)) {
			byte[] h = new byte[20];
			int n = 0;
			while (n < h.length) {
				int r = in.read(h, n, h.length - n);
				if (r <= 0) return -1;
				n += r;
			}
			if (!new String(h, 0, 8, "US-ASCII").equals("CCMV6TP2")) return -1;
			long v = 0;
			for (int i = 7; i >= 0; i--) v = (v << 8) | (h[12 + i] & 0xff);
			return v;
		} catch (Exception e) {
			return -1;
		}
	}

	/** GPU 用のファイルを作る必要があるか（無い・前の作り方のもの） */
	static boolean needed(Activity a, File model) {
		long size = templateOutSize(a);
		if (size <= 0) return false;
		File out = CallCcmLibrary.v6GpuTarget(model);
		return !out.isFile() || out.length() != size;
	}

	/**
	 * V6 を選んだ直後に呼ぶ。要るなら進み具合を出して変換し、終わったら after（null 可）。
	 * 要らなければすぐ after。
	 */
	public static void ensure(Activity a, File model, Runnable after) {
		if (model == null || !needed(a, model) || sRunning) {
			if (after != null) after.run();
			return;
		}
		long size = templateOutSize(a);
		File out = CallCcmLibrary.v6GpuTarget(model);
		File dir = out.getParentFile();
		if (dir != null && dir.getUsableSpace() < size + (64L << 20)) {
			fail(a, t("空き容量が足りません（約", "Not enough free space (about ", "可用空间不足（约")
					+ (size >> 20) + t("MB 要ります）", " MB needed)", " MB）"), after);
			return;
		}
		sRunning = true;
		LinearLayout col = new LinearLayout(a);
		col.setOrientation(LinearLayout.VERTICAL);
		int pad = (int) (20 * a.getResources().getDisplayMetrics().density);
		col.setPadding(pad, pad / 2, pad, 0);
		TextView msg = new TextView(a);
		msg.setText(t("V6 を GPU で動かせる形に変換しています（はじめの1回だけ）。",
				"Converting V6 so it can run on the GPU (only the first time).",
				"正在把 V6 转换为可在 GPU 上运行的形式（仅首次）。"));
		ProgressBar bar = new ProgressBar(a, null, android.R.attr.progressBarStyleHorizontal);
		bar.setMax(1000);
		col.addView(msg);
		col.addView(bar);
		AlertDialog d = new AlertDialog.Builder(a)
				.setCustomTitle(CcmUi.title(a, t("V6 を GPU 用に変換", "Converting V6 for the GPU", "转换 V6 供 GPU 使用")))
				.setView(col)
				.setCancelable(false)
				.create();
		d.show();
		Handler h = new Handler(Looper.getMainLooper());
		Runnable tick = new Runnable() {
			@Override
			public void run() {
				if (!sRunning) return;
				bar.setProgress(CallCcmLibrary.v6Progress());
				h.postDelayed(this, 200);
			}
		};
		h.post(tick);
		new Thread(() -> {
			String r;
			File tpl = new File(a.getCacheDir(), "ccm-v6-gpu.tp2");
			try {
				try (InputStream in = a.getAssets().open(ASSET); OutputStream os = new FileOutputStream(tpl)) {
					byte[] buf = new byte[1 << 16];
					int n;
					while ((n = in.read(buf)) > 0) os.write(buf, 0, n);
				}
				r = CallCcmLibrary.makeV6Gpu(model, tpl, out);
			} catch (Exception e) {
				r = "!" + e.getMessage();
			} finally {
				tpl.delete();
			}
			final String res = r;
			a.runOnUiThread(() -> {
				sRunning = false;
				try {
					d.dismiss();
				} catch (Exception ignored) {
				}
				if (res.startsWith("ok")) {
					// GPU の試し（CPU と答え合わせ）をやり直してから使う
					CallCcmLibrary.applyUserModel(a);
					CallCcmLibrary.restartTrials(a);
					Toast.makeText(a, t("GPU 用に変換しました。試して答えが合えば GPU で動きます",
							"Converted for the GPU. It runs on the GPU if the trial matches",
							"已转换为 GPU 用。试运行结果一致即用 GPU"), Toast.LENGTH_LONG).show();
					if (after != null) after.run();
				} else {
					fail(a, res.substring(1), after);
				}
			});
		}, "ccm-v6-gpu").start();
	}

	private static void fail(Activity a, String why, Runnable after) {
		CallCcmLibrary.log(CallCcmLibrary.LOG_WARN, t("V6 の GPU 用変換: ", "Converting V6 for the GPU: ", "V6 转换为 GPU 用: ") + why);
		try {
			CcmUi.show(new AlertDialog.Builder(a)
					.setMessage(t("GPU 用に変換できなかったので、CPU で動かします。\n", "Could not convert for the GPU, so it runs on the CPU.\n", "无法转换为 GPU 用，将在 CPU 上运行。\n") + why)
					.setPositiveButton(t("閉じる", "Close", "关闭"), null)
					.setOnDismissListener(x -> {
						if (after != null) after.run();
					}));
		} catch (Exception e) {
			if (after != null) after.run();
		}
	}
}
