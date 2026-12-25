package src.comitton.jni;

import android.content.Context;
import android.content.SharedPreferences;
import android.net.ConnectivityManager;

import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.net.HttpURLConnection;
import java.net.URL;
import java.security.MessageDigest;
import java.util.ArrayList;
import java.util.List;

/**
 * v0.4.1: AIモデルは APK に入れず、初めて使うときにダウンロードする（APK を小さくするため）。
 *
 * - 置き場所はアプリ内の files/ccm/（v0.4.0 で展開したモデルがあればそのまま使う）。
 * - 着色・動き・動き1280（比べる用）の3つに分けて、選んだものだけ落とす。
 * - 途中で切れても続きから（.part に Range で追記）。落とし終わったら SHA-256 を確かめてから置く。
 * - 置き場所は MODEL_BASE_URL。公開側の置き場所が変わったらここを変える。
 * - v0.4.1fix1: 置き場所をモデル専用の公開リポ ComittoNxX-CCMver-models に移した（ライセンス表記をそこにまとめるため）。
 */
public final class CcmModels {
	private CcmModels() {
	}

	/** モデルの置き場所（GitHub Release の添付ファイル。ファイル名を後ろに付けて落とす）。 */
	public static final String MODEL_BASE_URL = "https://github.com/zufall-upon/ComittoNxX-CCMver-models/releases/download/models-1/";

	public static final int PACK_COLOR = 0;
	public static final int PACK_MOTION = 1;
	public static final int PACK_MOTION1280 = 2;
	public static final int PACK_COUNT = 3;

	/** 名前, 大きさ, SHA-256, 組。extra = GPU で速くするだけの追加分（無くても動きの段階は下げない） */
	static final class Item {
		final String name;
		final long size;
		final String sha256;
		final int pack;
		final boolean extra;

		Item(String name, long size, String sha256, int pack) {
			this(name, size, sha256, pack, false);
		}

		Item(String name, long size, String sha256, int pack, boolean extra) {
			this.name = name;
			this.size = size;
			this.sha256 = sha256;
			this.pack = pack;
			this.extra = extra;
		}
	}

	static final Item[] ITEMS = {
		new Item("colorunet-int8-sm.onnx", 53661524L, "267be1830cb3eff5eeb9b6cf527484201d2c88b5be56c34a3b19fef729cb6462", PACK_COLOR),
		new Item("colorunet-gpu.tfl", 72023152L, "61a33707b025c2ecd5d7fc4b3192809182c72a8bca19a82f1c1086fb1f061dca", PACK_COLOR),
		new Item("ref-encoder-f16w.onnx", 56187749L, "16ff19649a7cbe0263459b7642d3b521c49db11d91c2a8f2ad4b4f28e9b343d2", PACK_COLOR),
		new Item("rtdetr-640-enc.tfl", 111097352L, "023c2d7f1751a924d5a0293bfc701a0e12434227be32efc06a89a2d7cce3385f", PACK_MOTION),
		new Item("rtdetr-640-dec.onnx", 17626141L, "0f1189a1130958f2144ef1f3131044535e560f2469f015f1ff391d50da22fa50", PACK_MOTION),
		new Item("rtdetr-640-int8.onnx", 90643935L, "213c2f48deee0674907179aeaa7b22c6052af9c36ee11b39b2d7a69ff978466e", PACK_MOTION),
		// v0.4.1: 表情は wd-convnext（GPU で動かせる LiteRT 版）。前の wd-tagger-int8.onnx は消す（OBSOLETE）
		new Item("wd-convnext.tfl", 208992640L, "379e6d230e73291263c691a005ab432f6fcbbaa50febef3272990c702850c659", PACK_MOTION),
		new Item("koharu-layout-768-int8.onnx", 44932790L, "14eb5f614509db9954e2ec93ec03040658fb5361fd2bbd42269e7c07b40f07c6", PACK_MOTION),
		// v0.4.1: 擬音の GPU 版（前半 LiteRT・後半 ONNX）。GPU の試しが通った端末だけ使う。無くても擬音は CPU で動く
		new Item("koharu-768-enc.tfl", 52520116L, "fdf2f8badcefbe45d5aae55b020714238543f8cfb78af072ad0a717e2bcdc0bc", PACK_MOTION, true),
		new Item("koharu-768-dec.onnx", 19179482L, "1604e32d942fdbb603d443dce9d2027bc95c267949b3bab83d42b78f63837177", PACK_MOTION, true),
		new Item("rtdetr-1280-int8.onnx", 92991332L, "0a81c5042a0e5653de8a48eed9f454ce044145248a02505a53567ed4c9833cd1", PACK_MOTION1280),
	};

	/** 前の版で落としていて、もう使わないファイル（落とすときに消して場所を空ける）。 */
	static final String[] OBSOLETE = {"wd-tagger-int8.onnx", "wd-tagger-int8.onnx.part"};

	static void removeObsolete(File d) {
		for (String name : OBSOLETE) {
			File f = new File(d, name);
			if (f.isFile() && f.delete()) CallCcmLibrary.log(CallCcmLibrary.LOG_INFO, "使わなくなったモデルを消した: " + name);
		}
	}

	/** 落とすファイルの名前か（APK同梱の小さいファイルを展開するとき、これは消さない）。 */
	static boolean isDownloaded(String name) {
		for (Item it : ITEMS) {
			if (it.name.equals(name) || (it.name + ".part").equals(name)) return true;
		}
		return false;
	}

	public static String packName(int pack) {
		switch (pack) {
			case PACK_COLOR:
				return t("AI着色", "AI coloring", "AI上色");
			case PACK_MOTION:
				return t("動き", "Motion", "动作");
			default:
				return t("動き・1280（比べる用）", "Motion 1280 (for comparison)", "动作·1280（对比用）");
		}
	}

	static String t(String ja, String en, String zh) {
		String lang = java.util.Locale.getDefault().getLanguage();
		if ("ja".equals(lang)) return ja;
		if ("zh".equals(lang)) return zh;
		return en;
	}

	/** モデルを置くフォルダ（Android/data/…/files/ccm を使っているときはそこ）。 */
	public static File dir(Context context) {
		File d = CallCcmLibrary.modelDir();
		return d != null ? d : new File(context.getApplicationContext().getFilesDir(), "ccm");
	}

	public static long packBytes(int pack) {
		long n = 0;
		for (Item it : ITEMS) {
			if (it.pack == pack) n += it.size;
		}
		return n;
	}

	/** その組の必要なファイルが全部そろっているか（大きさで見る。中身は落としたときに確かめた。GPU の追加分は見ない）。 */
	public static boolean installed(Context context, int pack) {
		File d = dir(context);
		for (Item it : ITEMS) {
			if (it.pack != pack || it.extra) continue;
			File f = new File(d, it.name);
			if (!f.isFile() || f.length() != it.size) return false;
		}
		return true;
	}

	/** そのまとまりで足りないファイル（名前）。 */
	public static java.util.List<String> missing(Context context, int pack) {
		File d = dir(context);
		java.util.List<String> out = new java.util.ArrayList<>();
		for (Item it : ITEMS) {
			if (it.pack != pack) continue;
			File f = new File(d, it.name);
			if (!f.isFile() || f.length() != it.size) out.add(it.name);
		}
		return out;
	}

	/** 前に落としてあるが、新しい版で増えた必要なファイルがまだのとき（一部だけある。GPU の追加分は数えない）。 */
	public static boolean partial(Context context, int pack) {
		File d = dir(context);
		int all = 0, miss = 0;
		for (Item it : ITEMS) {
			if (it.pack != pack || it.extra) continue;
			all++;
			File f = new File(d, it.name);
			if (!f.isFile() || f.length() != it.size) miss++;
		}
		return miss > 0 && miss < all;
	}

	/** 必要なファイルはそろっていて、GPU で速くする追加分だけがまだのとき。 */
	public static boolean extrasMissing(Context context, int pack) {
		if (!installed(context, pack)) return false;
		File d = dir(context);
		for (Item it : ITEMS) {
			if (it.pack != pack || !it.extra) continue;
			File f = new File(d, it.name);
			if (!f.isFile() || f.length() != it.size) return true;
		}
		return false;
	}

	private static final String KEY_ADD_ASKED = "models_add_asked";

	/** 足りない追加分について、もう案内したか（足りないファイルの組が変われば、また1回だけ案内する）。 */
	public static boolean addAsked(Context context, int pack) {
		return String.valueOf(missing(context, pack)).equals(CallCcmLibrary.prefs(context).getString(KEY_ADD_ASKED + pack, ""));
	}

	public static void setAddAsked(Context context, int pack) {
		CallCcmLibrary.prefs(context).edit().putString(KEY_ADD_ASKED + pack, String.valueOf(missing(context, pack))).apply();
	}

	/** まだ落としていないバイト数（途中まで落とした分は引く）。 */
	public static long remainingBytes(Context context, int pack) {
		File d = dir(context);
		long n = 0;
		for (Item it : ITEMS) {
			if (it.pack != pack) continue;
			File f = new File(d, it.name);
			if (f.isFile() && f.length() == it.size) continue;
			File part = new File(d, it.name + ".part");
			n += it.size - (part.isFile() ? Math.min(part.length(), it.size) : 0);
		}
		return n;
	}

	public static String mb(long bytes) {
		return Math.round(bytes / 1000000.0) + "MB";
	}

	/** その組を消す（落とし直せる）。 */
	public static void delete(Context context, int pack) {
		File d = dir(context);
		for (Item it : ITEMS) {
			if (it.pack != pack) continue;
			new File(d, it.name).delete();
			new File(d, it.name + ".part").delete();
		}
		CallCcmLibrary.log(CallCcmLibrary.LOG_INFO, "モデルを消した: " + packName(pack));
		CallCcmLibrary.onModelsChanged(context);
	}

	/** 従量制（モバイル回線など）か。 */
	public static boolean metered(Context context) {
		try {
			ConnectivityManager cm = (ConnectivityManager) context.getSystemService(Context.CONNECTIVITY_SERVICE);
			return cm != null && cm.isActiveNetworkMetered();
		} catch (Throwable e) {
			return false;
		}
	}

	// ------------------------------------------------------------ 「あとで」にしたか

	private static final String KEY_ASKED = "models_asked_v041";

	/** 初めての案内を出したか（出すのは1回だけ。あとはメニューから）。 */
	public static boolean asked(Context context) {
		return CallCcmLibrary.prefs(context).getBoolean(KEY_ASKED, false);
	}

	public static void setAsked(Context context) {
		CallCcmLibrary.prefs(context).edit().putBoolean(KEY_ASKED, true).apply();
	}

	// ------------------------------------------------------------ ダウンロード（1つずつ、裏のスレッドで）

	public interface Listener {
		/** 進み具合（UIスレッドとは限らない）。 */
		void onProgress(long done, long total, String name);

		/** 終わった。error が null なら成功、"cancel" ならやめた。 */
		void onFinished(String error);
	}

	private static volatile Thread sThread;
	private static volatile boolean sCancel;
	private static volatile Listener sListener;
	private static volatile long sDone, sTotal;
	private static volatile String sName = "";

	public static boolean running() {
		Thread t = sThread;
		return t != null && t.isAlive();
	}

	/** 画面を開き直したときに、進み具合の知らせ先を付け替える。 */
	public static void setListener(Listener l) {
		sListener = l;
		if (l != null && running()) l.onProgress(sDone, sTotal, sName);
	}

	public static void cancel() {
		sCancel = true;
	}

	/** packs[i] が true の組を落とす。すでに落としている最中なら何もしない。 */
	public static synchronized void start(Context context, boolean[] packs, Listener listener) {
		sListener = listener;
		if (running()) return;
		final Context app = context.getApplicationContext();
		final List<Item> todo = new ArrayList<>();
		final File d = dir(app);
		long total = 0;
		for (Item it : ITEMS) {
			if (!packs[it.pack]) continue;
			File f = new File(d, it.name);
			if (f.isFile() && f.length() == it.size) continue;
			todo.add(it);
			total += it.size;
		}
		sCancel = false;
		sDone = 0;
		sTotal = total;
		sName = "";
		final long fTotal = total;
		sThread = new Thread(() -> {
			String err = null;
			long done = 0;
			try {
				if (!d.isDirectory() && !d.mkdirs()) throw new IOException("cannot create " + d);
				removeObsolete(d);
				CallCcmLibrary.log(CallCcmLibrary.LOG_INFO, "モデルのダウンロード開始: " + todo.size() + "ファイル " + mb(fTotal));
				for (Item it : todo) {
					fetch(it, d, done);
					done += it.size;
				}
				CallCcmLibrary.log(CallCcmLibrary.LOG_INFO, "モデルのダウンロード完了");
			} catch (CancelException e) {
				err = "cancel";
				CallCcmLibrary.log(CallCcmLibrary.LOG_INFO, "モデルのダウンロードをやめた（続きから再開できます）");
			} catch (Throwable e) {
				err = e.getMessage() == null ? e.toString() : e.getMessage();
				CallCcmLibrary.log(CallCcmLibrary.LOG_WARN, t("モデルのダウンロード失敗: ", "Model download failed: ", "模型下载失败: ") + err);
			}
			CallCcmLibrary.onModelsChanged(app);
			Listener l = sListener;
			if (l != null) l.onFinished(err);
		}, "ccm-model-download");
		sThread.start();
	}

	private static class CancelException extends IOException {
	}

	private static void progress(long done, String name) {
		sDone = done;
		sName = name;
		Listener l = sListener;
		if (l != null) l.onProgress(done, sTotal, name);
	}

	/** 1ファイル。続きから落とし、SHA-256 が合えば .part を本来の名前にする。 */
	private static void fetch(Item it, File d, long base) throws IOException {
		File part = new File(d, it.name + ".part");
		File out = new File(d, it.name);
		if (part.isFile() && part.length() > it.size) part.delete();
		for (int attempt = 0; ; attempt++) {
			try {
				download(it, part, base);
				break;
			} catch (CancelException e) {
				throw e;
			} catch (IOException e) {
				// 回線が一瞬切れたときなど。3回まで続きから
				if (attempt >= 3) throw e;
				CallCcmLibrary.log(CallCcmLibrary.LOG_WARN, t("ダウンロードやり直し（", "Downloading again (", "重新下载（") + it.name + t("）: ", "): ", "）: ") + e.getMessage());
				try {
					Thread.sleep(2000L * (attempt + 1));
				} catch (InterruptedException ie) {
					throw new CancelException();
				}
			}
		}
		progress(base + it.size, it.name);
		String sha = sha256(part);
		if (!sha.equalsIgnoreCase(it.sha256)) {
			part.delete();
			throw new IOException(it.name + t(" の中身が壊れています（もう一度ダウンロードしてください）", " is corrupted (please download again)", " 已损坏（请重新下载）"));
		}
		if (out.exists()) out.delete();
		if (!part.renameTo(out)) throw new IOException("cannot rename " + part);
	}

	private static void download(Item it, File part, long base) throws IOException {
		long have = part.isFile() ? part.length() : 0;
		if (have >= it.size) return;
		URL url = new URL(MODEL_BASE_URL + it.name);
		HttpURLConnection c = null;
		for (int hop = 0; hop < 6; hop++) {
			c = (HttpURLConnection) url.openConnection();
			c.setConnectTimeout(20000);
			c.setReadTimeout(30000);
			c.setInstanceFollowRedirects(false);
			c.setRequestProperty("User-Agent", "ComittoNxX-CCMver");
			if (have > 0) c.setRequestProperty("Range", "bytes=" + have + "-");
			int code = c.getResponseCode();
			if (code >= 300 && code < 400) {
				String loc = c.getHeaderField("Location");
				c.disconnect();
				if (loc == null) throw new IOException("HTTP " + code);
				url = new URL(url, loc);
				if (!"https".equals(url.getProtocol())) throw new IOException("https ではない転送先");
				continue;
			}
			break;
		}
		int code = c.getResponseCode();
		boolean append;
		if (code == HttpURLConnection.HTTP_PARTIAL && have > 0) {
			append = true;
		} else if (code == HttpURLConnection.HTTP_OK) {
			append = false;
			have = 0;
		} else if (code == 416 && have > 0) {
			// 範囲外: 落とし直す
			c.disconnect();
			part.delete();
			throw new IOException("HTTP 416");
		} else {
			c.disconnect();
			throw new IOException(code == 404
					? t("モデルがまだ置かれていません（HTTP 404）", "The model is not available yet (HTTP 404)", "模型尚未上传（HTTP 404）")
					: "HTTP " + code);
		}
		byte[] buf = new byte[1 << 16];
		long last = 0;
		try (InputStream in = c.getInputStream(); OutputStream os = new FileOutputStream(part, append)) {
			int n;
			long got = have;
			while ((n = in.read(buf)) > 0) {
				if (sCancel) throw new CancelException();
				os.write(buf, 0, n);
				got += n;
				if (got > it.size) throw new IOException(it.name + ": 大きさが違います");
				long now = System.currentTimeMillis();
				if (now - last > 250) {
					last = now;
					progress(base + got, it.name);
				}
			}
			if (got < it.size) throw new IOException(it.name + ": 途中で切れました");
		} finally {
			c.disconnect();
		}
	}

	static String sha256(File f) throws IOException {
		try {
			MessageDigest md = MessageDigest.getInstance("SHA-256");
			byte[] buf = new byte[1 << 20];
			try (InputStream in = new FileInputStream(f)) {
				int n;
				while ((n = in.read(buf)) > 0) {
					if (sCancel) throw new CancelException();
					md.update(buf, 0, n);
				}
			}
			StringBuilder b = new StringBuilder();
			for (byte x : md.digest()) b.append(String.format("%02x", x));
			return b.toString();
		} catch (java.security.NoSuchAlgorithmException e) {
			throw new IOException(e);
		}
	}

	// ------------------------------------------------------------ 自分で用意した着色モデル（配布しない・利用者の責任）

	public static final String KEY_USER_MODEL = "userColorModel";	// 使う自分のモデルの場所（空なら標準）

	/** 「ファイルを選ぶ」で取り込んだモデルの置き場所（アプリ内）。 */
	public static File userDir(Context context) {
		return new File(context.getApplicationContext().getFilesDir(), "ccm-user");
	}

	/** パソコン等から直接置ける場所: Android/data/&lt;アプリ&gt;/files/ccm-user/ */
	public static File userExtDir(Context context) {
		File ext = context.getApplicationContext().getExternalFilesDir(null);
		return ext == null ? null : new File(ext, "ccm-user");
	}

	/** 使う設定の自分のモデル（無ければ null = 標準）。 */
	public static File userModel(Context context) {
		String path = userModelPath(context);
		if (path.isEmpty()) return null;
		File f = new File(path);
		return f.isFile() ? f : null;
	}

	public static String userModelPath(Context context) {
		return CallCcmLibrary.prefs(context).getString(KEY_USER_MODEL, "");
	}

	/** 置いた自分のモデルの一覧（両方の置き場所の .onnx）。 */
	public static List<File> userModels(Context context) {
		List<File> list = new ArrayList<>();
		File ext = userExtDir(context);
		if (ext != null && !ext.isDirectory()) ext.mkdirs();
		for (File d : new File[]{userDir(context), ext}) {
			if (d == null) continue;
			File[] fs = d.listFiles(f -> f.isFile() && f.getName().toLowerCase(java.util.Locale.ROOT).endsWith(".onnx"));
			if (fs == null) continue;
			java.util.Arrays.sort(fs, (a, b) -> a.getName().compareToIgnoreCase(b.getName()));
			list.addAll(java.util.Arrays.asList(fs));
		}
		return list;
	}

	/** null で標準へ戻す。 */
	public static void setUserModel(Context context, File model) {
		CallCcmLibrary.prefs(context).edit().putString(KEY_USER_MODEL, model == null ? "" : model.getAbsolutePath()).apply();
		CallCcmLibrary.log(CallCcmLibrary.LOG_INFO, "着色モデルの設定: " + (model == null ? "標準" : model.getName()));
		CallCcmLibrary.applyUserModel(context);
		CallCcmLibrary.restartTrialsIfRunning(context);
	}
}
