package src.comitton.fileview;

import android.content.Context;
import android.content.SharedPreferences;

import java.util.ArrayList;
import java.util.HashSet;
import java.util.Set;

import src.comitton.jni.CallCcmLibrary;

/**
 * ComiColorMate: フォルダの本をまるごと先読み（着色＋動き）する順番と、済んだ本の印。
 * 1冊ずつビューアで開き、全ページを先回りして塗り終えたら次の本へ進む（しおり・履歴は変えない）。
 * 済みの印は「サーバ番号|フォルダ|ファイル名」で保存し、ファイル一覧のボタンのゲージに使う。
 */
public final class CcmBatch {
	private static final String KEY_DONE = "batchDone";

	private static boolean sActive;
	private static String sFolder;
	private static ArrayList<String> sNames = new ArrayList<>();
	private static int sIndex = -1;

	private CcmBatch() {
	}

	public static String folderKey(int server, String path) {
		return server + "|" + (path == null ? "" : path);
	}

	private static Set<String> doneSet(Context c) {
		return new HashSet<>(CallCcmLibrary.prefs(c).getStringSet(KEY_DONE, new HashSet<>()));
	}

	public static boolean isDone(Context c, String folder, String name) {
		return doneSet(c).contains(folder + "|" + name);
	}

	public static int countDone(Context c, String folder, ArrayList<String> names) {
		Set<String> set = doneSet(c);
		int n = 0;
		for (String name : names) {
			if (set.contains(folder + "|" + name)) n++;
		}
		return n;
	}

	public static void clearDone(Context c, String folder, ArrayList<String> names) {
		Set<String> set = doneSet(c);
		for (String name : names) {
			set.remove(folder + "|" + name);
		}
		CallCcmLibrary.prefs(c).edit().putStringSet(KEY_DONE, set).apply();
	}

	private static void markDone(Context c, String folder, String name) {
		Set<String> set = doneSet(c);
		set.add(folder + "|" + name);
		// 古い印が増えすぎないように（数千冊まで）
		if (set.size() > 5000) {
			set.clear();
			set.add(folder + "|" + name);
		}
		CallCcmLibrary.prefs(c).edit().putStringSet(KEY_DONE, set).apply();
	}

	public static synchronized void start(String folder, ArrayList<String> names) {
		sActive = true;
		sFolder = folder;
		sNames = new ArrayList<>(names);
		sIndex = -1;
	}

	public static synchronized boolean active() {
		return sActive;
	}

	public static synchronized boolean activeIn(String folder) {
		return sActive && folder.equals(sFolder);
	}

	public static synchronized void stop() {
		sActive = false;
		sIndex = -1;
	}

	/** 今開いている本が済んだ印をつける */
	public static synchronized void finishCurrent(Context c) {
		if (sActive && sIndex >= 0 && sIndex < sNames.size()) {
			markDone(c, sFolder, sNames.get(sIndex));
		}
	}

	/** 次のまだ済んでいない本（無ければ null で終わり） */
	public static synchronized String next(Context c) {
		if (!sActive) {
			return null;
		}
		Set<String> set = doneSet(c);
		for (int i = sIndex + 1; i < sNames.size(); i++) {
			if (!set.contains(sFolder + "|" + sNames.get(i))) {
				sIndex = i;
				return sNames.get(i);
			}
		}
		sActive = false;
		return null;
	}

	/** 画面表示用「k/N」 */
	public static synchronized String position() {
		return (sIndex + 1) + "/" + sNames.size();
	}
}
