package src.comitton.jni;

import android.content.Context;
import android.content.Intent;
import android.content.pm.PackageInfo;
import android.net.Uri;

import androidx.core.content.FileProvider;
import androidx.core.content.pm.PackageInfoCompat;

import org.json.JSONArray;
import org.json.JSONException;
import org.json.JSONObject;

import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.net.HttpURLConnection;
import java.net.URL;
import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

import jp.dip.muracoro.comittonx.BuildConfig;

/**
 * ComiColorMate: アプリ内の更新。CCMver の GitHub のリリースから新しい版を確かめ、APK を落として Android のインストール画面を開く。
 * - 落とすのも入れるのも、利用者が押したときだけ。入れるかどうかの最後の確認は Android の画面で行う。
 * - 落とした APK は、GitHub が示す大きさと SHA-256、パッケージ名、版の番号を確かめてから渡す。
 *   署名が今のアプリと違う APK は、Android がインストールを断る。
 */
public final class CcmUpdate {
	private static final String API = "https://api.github.com/repos/zufall-upon/ComittoNxX-CCMver-oss/releases/latest";
	private static final String DOWNLOADS = "https://github.com/zufall-upon/ComittoNxX-CCMver-oss/releases/download/";
	public static final String PAGE = "https://github.com/zufall-upon/ComittoNxX-CCMver-oss/releases/latest";

	private static final Pattern VERSION = Pattern.compile("(?:^v?|-ccm)(\\d{1,6})\\.(\\d{1,6})(?:\\.(\\d{1,6}))?(?:fix(\\d{1,6}))?$");
	private static final Pattern APK_NAME = Pattern.compile("ComittoNxX-CCMver-v[0-9A-Za-z.]+-arm64\\.apk");
	private static final Pattern DIGEST = Pattern.compile("sha256:([0-9a-fA-F]{64})");

	/** 1つのリリース。apkUrl が null なら、アプリの中では入れられない（ページを開いてもらう）。 */
	public static final class Release {
		public String tag;
		public String apkName;
		public String apkUrl;
		public String sha256;
		public long size;
	}

	public interface Listener {
		void onProgress(long done, long total);

		/** 裏のスレッドから呼ぶ。apk が null なら失敗で、error に理由（やめたときは両方 null）。 */
		void onFinished(File apk, String error);
	}

	private static volatile boolean sCancel;
	private static volatile boolean sRunning;

	private CcmUpdate() {
	}

	private static String t(String ja, String en, String zh) {
		return CcmModels.t(ja, en, zh);
	}

	// ------------------------------------------------------------ 版の比べ方

	/** 「v0.4.1fix2」や「2.4.10.CW-ccm0.6.0」から CCMver の版（4つの数）を取り出す。分からなければ null。 */
	static int[] parse(String version) {
		if (version == null) return null;
		Matcher m = VERSION.matcher(version.trim());
		if (!m.find()) return null;
		int[] v = new int[4];
		for (int i = 0; i < 4; i++) v[i] = m.group(i + 1) == null ? 0 : Integer.parseInt(m.group(i + 1));
		return v;
	}

	/** version は own より新しいか。どちらかが読めなければ false（まちがった案内を出さない）。 */
	static boolean newer(String version, String own) {
		int[] a = parse(version), b = parse(own);
		if (a == null || b == null) return false;
		for (int i = 0; i < 4; i++) {
			if (a[i] != b[i]) return a[i] > b[i];
		}
		return false;
	}

	public static boolean isNew(Release r) {
		return r != null && newer(r.tag, BuildConfig.VERSION_NAME);
	}

	/** いまの CCMver の版（「v0.6.0」の形）。 */
	public static String ownVersion() {
		int at = BuildConfig.VERSION_NAME.lastIndexOf("-ccm");
		return at < 0 ? BuildConfig.VERSION_NAME : "v" + BuildConfig.VERSION_NAME.substring(at + 4);
	}

	// ------------------------------------------------------------ 確かめる

	/** 最新のリリースを読む。UI スレッドから呼ばない。 */
	public static Release latest() throws IOException {
		HttpURLConnection c = open(API);
		c.setRequestProperty("Accept", "application/vnd.github+json");
		try {
			int code = c.getResponseCode();
			if (code != HttpURLConnection.HTTP_OK) throw new IOException("HTTP " + code);
			ByteArrayOutputStream b = new ByteArrayOutputStream();
			byte[] buf = new byte[1 << 14];
			try (InputStream in = c.getInputStream()) {
				int n;
				while ((n = in.read(buf)) > 0) {
					b.write(buf, 0, n);
					if (b.size() > (4 << 20)) throw new IOException("too long");
				}
			}
			return read(new String(b.toByteArray(), StandardCharsets.UTF_8));
		} finally {
			c.disconnect();
		}
	}

	static Release read(String json) throws IOException {
		try {
			JSONObject o = new JSONObject(json);
			Release r = new Release();
			r.tag = o.getString("tag_name");
			JSONArray assets = o.optJSONArray("assets");
			for (int i = 0; assets != null && i < assets.length(); i++) {
				JSONObject a = assets.getJSONObject(i);
				String name = a.optString("name");
				String url = a.optString("browser_download_url");
				Matcher digest = DIGEST.matcher(a.optString("digest"));
				long size = a.optLong("size");
				if (!APK_NAME.matcher(name).matches() || !url.startsWith(DOWNLOADS) || !digest.matches() || size <= 0) continue;
				r.apkName = name;
				r.apkUrl = url;
				r.sha256 = digest.group(1);
				r.size = size;
				break;
			}
			return r;
		} catch (JSONException e) {
			throw new IOException(e);
		}
	}

	private static HttpURLConnection open(String url) throws IOException {
		HttpURLConnection c = (HttpURLConnection) new URL(url).openConnection();
		c.setConnectTimeout(20000);
		c.setReadTimeout(30000);
		c.setRequestProperty("User-Agent", "ComittoNxX-CCMver");
		return c;
	}

	// ------------------------------------------------------------ 落とす

	private static File dir(Context context) {
		return new File(context.getApplicationContext().getCacheDir(), "ccm-update");
	}

	/** 落とした APK を消す（更新が済んだあとや、新しい版が無いとき）。落としている間は何もしない。 */
	public static void cleanup(Context context) {
		if (sRunning) return;
		File[] files = dir(context).listFiles();
		if (files == null) return;
		for (File f : files) f.delete();
	}

	public static void cancel() {
		sCancel = true;
	}

	/** 裏で落として確かめる。もう動いていれば false。 */
	public static synchronized boolean start(Context context, Release r, Listener listener) {
		if (sRunning) return false;
		sRunning = true;
		sCancel = false;
		final Context app = context.getApplicationContext();
		new Thread(() -> {
			File apk = null;
			String error = null;
			try {
				apk = fetch(app, r, listener);
			} catch (Exception e) {
				error = sCancel ? null : e.getMessage() == null ? e.toString() : e.getMessage();
			}
			sRunning = false;
			listener.onFinished(apk, error);
		}, "ccm-update").start();
		return true;
	}

	private static File fetch(Context app, Release r, Listener listener) throws IOException {
		File d = dir(app);
		File apk = new File(d, r.apkName);
		// 前に落として、入れるのをやめた分が残っていれば使う
		if (!(apk.isFile() && apk.length() == r.size && r.sha256.equalsIgnoreCase(sha256(apk)))) {
			File[] old = d.listFiles();
			if (old != null) for (File f : old) f.delete();
			if (!d.isDirectory() && !d.mkdirs()) throw new IOException("cannot make " + d.getName());
			File part = new File(d, r.apkName + ".part");
			download(r, part, listener);
			if (!r.sha256.equalsIgnoreCase(sha256(part))) {
				part.delete();
				throw new IOException(t("ダウンロードしたファイルが壊れています", "The downloaded file is corrupted", "下载的文件已损坏"));
			}
			if (!part.renameTo(apk)) throw new IOException("cannot rename " + part.getName());
		}
		PackageInfo p = app.getPackageManager().getPackageArchiveInfo(apk.getPath(), 0);
		if (p == null || !app.getPackageName().equals(p.packageName)) {
			apk.delete();
			throw new IOException(t("このアプリの APK ではありません", "This is not an APK of this app", "这不是本应用的 APK"));
		}
		if (PackageInfoCompat.getLongVersionCode(p) <= BuildConfig.VERSION_CODE) {
			apk.delete();
			throw new IOException(t("いまの版より新しくありません", "It is not newer than this version", "并不比当前版本新"));
		}
		return apk;
	}

	private static void download(Release r, File part, Listener listener) throws IOException {
		HttpURLConnection c = open(r.apkUrl);
		try {
			int code = c.getResponseCode();
			if (code != HttpURLConnection.HTTP_OK) throw new IOException("HTTP " + code);
			byte[] buf = new byte[1 << 16];
			long got = 0, last = 0;
			try (InputStream in = c.getInputStream(); OutputStream os = new FileOutputStream(part)) {
				int n;
				while ((n = in.read(buf)) > 0) {
					if (sCancel) throw new IOException("cancel");
					got += n;
					if (got > r.size) break;
					os.write(buf, 0, n);
					long now = System.currentTimeMillis();
					if (now - last > 250) {
						last = now;
						listener.onProgress(got, r.size);
					}
				}
			}
			if (got != r.size) throw new IOException(t("途中で切れました", "The download was cut off", "下载中断"));
			listener.onProgress(got, r.size);
		} finally {
			c.disconnect();
		}
	}

	private static String sha256(File f) throws IOException {
		try {
			MessageDigest md = MessageDigest.getInstance("SHA-256");
			byte[] buf = new byte[1 << 16];
			try (InputStream in = new FileInputStream(f)) {
				int n;
				while ((n = in.read(buf)) > 0) {
					if (sCancel) throw new IOException("cancel");
					md.update(buf, 0, n);
				}
			}
			StringBuilder b = new StringBuilder();
			for (byte x : md.digest()) b.append(String.format("%02x", x));
			return b.toString();
		} catch (NoSuchAlgorithmException e) {
			throw new IOException(e);
		}
	}

	// ------------------------------------------------------------ 入れる

	/** Android のインストール画面を開くための Intent。別のタスクにする（更新でこのアプリが閉じても、画面が残るように）。 */
	public static Intent installIntent(Context context, File apk) {
		Uri uri = FileProvider.getUriForFile(context, context.getPackageName() + ".provider", apk);
		return new Intent(Intent.ACTION_VIEW)
				.setDataAndType(uri, "application/vnd.android.package-archive")
				.addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION | Intent.FLAG_ACTIVITY_NEW_TASK);
	}
}