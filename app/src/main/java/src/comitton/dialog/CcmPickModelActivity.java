package src.comitton.dialog;

import android.app.Activity;
import android.app.AlertDialog;
import android.content.Intent;
import android.database.Cursor;
import android.net.Uri;
import android.os.Bundle;
import android.provider.OpenableColumns;
import android.widget.Toast;

import java.io.File;
import java.io.FileOutputStream;
import java.io.InputStream;
import java.io.OutputStream;

import src.comitton.jni.CallCcmLibrary;
import src.comitton.jni.CcmModels;

/**
 * v0.4.1: 自分の着色モデル（.onnx）をファイル選択で取り込む（アプリ内 files/ccm-user/ へコピー）。
 * 取り込んだら形を確かめ、使えるならそのまま使う設定にする。画面は持たない（透明）。
 */
public class CcmPickModelActivity extends Activity {
	private static final int REQ = 1;

	private static String t(String ja, String en, String zh) {
		return CcmMotionDialog.t(ja, en, zh);
	}

	@Override
	protected void onCreate(Bundle savedInstanceState) {
		super.onCreate(savedInstanceState);
		if (savedInstanceState != null) return;
		Intent i = new Intent(Intent.ACTION_OPEN_DOCUMENT);
		i.addCategory(Intent.CATEGORY_OPENABLE);
		i.setType("*/*");
		try {
			startActivityForResult(i, REQ);
		} catch (Exception e) {
			Toast.makeText(this, t("ファイルを選ぶ画面を開けません", "Cannot open the file picker", "无法打开文件选择器"), Toast.LENGTH_LONG).show();
			finish();
		}
	}

	@Override
	protected void onActivityResult(int requestCode, int resultCode, Intent data) {
		super.onActivityResult(requestCode, resultCode, data);
		if (requestCode != REQ || resultCode != RESULT_OK || data == null || data.getData() == null) {
			finish();
			return;
		}
		final Uri uri = data.getData();
		String name = displayName(uri);
		if (name == null || name.isEmpty()) name = "user-model.onnx";
		name = name.replaceAll("[\\\\/:*?\"<>|]", "_");
		final boolean gpuFile = name.toLowerCase(java.util.Locale.ROOT).endsWith("-gpu.tfl");
		if (!gpuFile && !name.toLowerCase(java.util.Locale.ROOT).endsWith(".onnx")) {
			message(t("ONNX形式（.onnx）のファイルを選んでください", "Please choose an ONNX (.onnx) file", "请选择 ONNX（.onnx）文件"));
			return;
		}
		final File dir = CcmModels.userDir(this);
		final File out = new File(dir, name);
		Toast.makeText(this, t("取り込み中…", "Importing…", "正在导入…"), Toast.LENGTH_SHORT).show();
		final String[] kind = {""};
		new Thread(() -> {
			String err = null;
			File tmp = new File(dir, out.getName() + ".tmp");
			try {
				if (!dir.isDirectory() && !dir.mkdirs()) throw new java.io.IOException("cannot create " + dir);
				try (InputStream in = getContentResolver().openInputStream(uri); OutputStream os = new FileOutputStream(tmp)) {
					if (in == null) throw new java.io.IOException("cannot open");
					byte[] buf = new byte[1 << 20];
					int n;
					while ((n = in.read(buf)) > 0) os.write(buf, 0, n);
				}
				// V6 の GPU 版（名前-gpu.tfl）はそのまま置く。使えるかは GPU の試しで CPU と答え合わせして決める
				String r = gpuFile ? "gpu" : CallCcmLibrary.probeModel(tmp);
				kind[0] = r;
				if (r.startsWith("!")) {
					err = t("このモデルは使えません: ", "This model cannot be used: ", "无法使用此模型：") + r.substring(1);
				} else {
					if (out.exists()) out.delete();
					if (!tmp.renameTo(out)) throw new java.io.IOException("cannot rename");
				}
			} catch (Exception e) {
				err = t("取り込めませんでした: ", "Import failed: ", "导入失败：") + e.getMessage();
			} finally {
				tmp.delete();
			}
			final String error = err;
			runOnUiThread(() -> {
				if (error != null) {
					message(error);
					return;
				}
				if (gpuFile) {
					CallCcmLibrary.applyUserModel(this);
					Toast.makeText(this, t("V6のGPU版を置きました。試して答えが合えばGPUで動きます: ", "Placed the GPU version of V6. It runs on the GPU if the trial matches: ", "已放置 V6 的 GPU 版，试运行结果一致即用 GPU：") + out.getName(), Toast.LENGTH_LONG).show();
					finish();
					return;
				}
				CcmModels.setUserModel(this, out);
				Toast.makeText(this, t("着色モデル: ", "Coloring model: ", "上色模型：") + out.getName(), Toast.LENGTH_LONG).show();
				// V6 は端末で GPU 用に変換してから閉じる（できなければ CPU のまま）
				if ("v6".equals(kind[0])) CcmV6Gpu.ensure(this, out, this::finish);
				else finish();
			});
		}, "ccm-import-model").start();
	}

	private void message(String msg) {
		new AlertDialog.Builder(this, android.R.style.Theme_Material_Light_Dialog_Alert)
				.setMessage(msg)
				.setPositiveButton(t("閉じる", "Close", "关闭"), null)
				.setOnDismissListener(d -> finish())
				.show();
	}

	private String displayName(Uri uri) {
		try (Cursor c = getContentResolver().query(uri, new String[]{OpenableColumns.DISPLAY_NAME}, null, null, null)) {
			if (c != null && c.moveToFirst()) return c.getString(0);
		} catch (Exception ignored) {
		}
		return uri.getLastPathSegment();
	}
}
