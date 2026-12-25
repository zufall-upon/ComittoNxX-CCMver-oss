package src.comitton.dialog;

import android.app.Activity;
import android.app.AlertDialog;
import android.content.Intent;
import android.net.Uri;
import android.view.View;
import android.widget.Button;
import android.widget.CheckBox;
import android.widget.LinearLayout;
import android.widget.ProgressBar;
import android.widget.TextView;
import android.widget.Toast;

import androidx.lifecycle.Lifecycle;
import androidx.lifecycle.LifecycleEventObserver;
import androidx.lifecycle.LifecycleOwner;
import androidx.preference.PreferenceManager;

import java.io.File;

import src.comitton.common.DEF;
import src.comitton.jni.CcmModels;
import src.comitton.jni.CcmUpdate;

/** ComiColorMate: 新しい版の案内。押したら APK を落として、Android のインストール画面を開く。 */
public final class CcmUpdateDialog {
	private static boolean sShowing;

	private CcmUpdateDialog() {
	}

	private static String t(String ja, String en, String zh) {
		return CcmMotionDialog.t(ja, en, zh);
	}

	private static TextView text(Activity a, String s, boolean primary) {
		TextView v = CcmUi.dark(new TextView(a), primary);
		v.setText(s);
		v.setTextSize(primary ? 15 : 13);
		int pad = (int) (4 * a.getResources().getDisplayMetrics().density);
		v.setPadding(0, pad, 0, pad);
		return v;
	}

	private static void openPage(Activity a) {
		try {
			a.startActivity(new Intent(Intent.ACTION_VIEW, Uri.parse(CcmUpdate.PAGE)));
		} catch (Exception e) {
			Toast.makeText(a, CcmUpdate.PAGE, Toast.LENGTH_LONG).show();
		}
	}

	/** auto は起動時の自動の確認から出すとき（「起動時に確かめない」を選べるようにする）。 */
	public static void show(Activity a, CcmUpdate.Release r, boolean auto) {
		if (sShowing || a.isFinishing() || a.isDestroyed()) return;
		final boolean inApp = r.apkUrl != null;
		float dp = a.getResources().getDisplayMetrics().density;
		LinearLayout col = new LinearLayout(a);
		col.setOrientation(LinearLayout.VERTICAL);
		col.setPadding((int) (20 * dp), (int) (4 * dp), (int) (20 * dp), (int) (4 * dp));
		col.addView(text(a, r.tag + t(" が出ています（いまは ", " is available (this is ", " 已发布（当前为 ") + CcmUpdate.ownVersion() + t("）。", ").", "）。"), true));
		if (inApp) {
			String size = CcmModels.mb(r.size);
			col.addView(text(a, t("「更新する」を押すと、" + size + " をダウンロードして、Android のインストール画面を開きます。設定と AIモデルは残ります。"
							+ "\n初めてのときは、このアプリからのインストールを許可する画面が出ます。Android の「高度な保護機能」がオンだと、入れられません。",
					"\"Update\" downloads " + size + " and opens Android's install screen. Settings and AI models are kept."
							+ "\nThe first time, Android asks you to allow installs from this app. Android blocks it while Advanced Protection is on.",
					"点“更新”会下载 " + size + "，然后打开 Android 的安装界面。设置和 AI 模型会保留。"
							+ "\n首次使用时，Android 会要求允许从本应用安装。开启 Android 的“高级保护”时无法安装。"), false));
			if (CcmModels.metered(a)) {
				col.addView(text(a, t("いまは従量制の回線（モバイル通信など）です。", "You are on a metered connection (such as mobile data).", "当前为按流量计费的网络（如移动数据）。"), false));
			}
		} else {
			col.addView(text(a, t("この版は、リリースのページからダウンロードしてください。", "Please download this version from the release page.", "请从发布页面下载此版本。"), false));
		}
		CheckBox off = null;
		if (auto) {
			off = CcmUi.dark(new CheckBox(a), true);
			off.setText(t("起動時に確かめない（設定の「リリースを確認する」で戻せます）", "Do not check at startup (\"Check the release\" in the settings turns it back on)", "启动时不检查（可在设置的“Check the release”中恢复）"));
			off.setOnCheckedChangeListener((v, on) -> PreferenceManager.getDefaultSharedPreferences(a).edit().putBoolean(DEF.KEY_CHECK_RELEASE, !on).apply());
			col.addView(off);
		}
		final ProgressBar bar = new ProgressBar(a, null, android.R.attr.progressBarStyleHorizontal);
		bar.setMax(1000);
		bar.setVisibility(View.GONE);
		final TextView prog = text(a, "", false);
		prog.setVisibility(View.GONE);
		col.addView(bar);
		col.addView(prog);

		final AlertDialog d = new AlertDialog.Builder(a)
				.setCustomTitle(CcmUi.title(a, t("新しい版があります", "Update available", "有新版本")))
				.setView(col)
				.setPositiveButton(inApp ? t("更新する", "Update", "更新") : t("ページを開く", "Open the page", "打开页面"), null)
				.setNegativeButton(t("あとで", "Later", "稍后"), null)
				.setNeutralButton(inApp ? t("変わったところ", "What's new", "更新内容") : null, null)
				.create();
		d.setCanceledOnTouchOutside(false);
		// 画面が作り直されるとき（ダークモードの切替など）や閉じるときは、案内も閉じる
		final Lifecycle life = a instanceof LifecycleOwner ? ((LifecycleOwner) a).getLifecycle() : null;
		final LifecycleEventObserver closer = (owner, event) -> {
			if (event == Lifecycle.Event.ON_DESTROY) d.dismiss();
		};
		// 閉じたらダウンロードもやめる
		d.setOnDismissListener(x -> {
			if (life != null) life.removeObserver(closer);
			sShowing = false;
			CcmUpdate.cancel();
		});
		final boolean[] loading = {false};
		final CcmUpdate.Listener listener = new CcmUpdate.Listener() {
			@Override
			public void onProgress(long done, long total) {
				a.runOnUiThread(() -> {
					bar.setProgress((int) (done * 1000 / total));
					prog.setText(CcmModels.mb(done) + " / " + CcmModels.mb(total));
				});
			}

			@Override
			public void onFinished(File apk, String error) {
				a.runOnUiThread(() -> {
					loading[0] = false;
					if (a.isFinishing() || a.isDestroyed() || !d.isShowing()) return;
					if (apk != null) {
						try {
							a.startActivity(CcmUpdate.installIntent(a, apk));
							d.dismiss();
							return;
						} catch (Exception e) {
							prog.setText(t("インストール画面を開けませんでした: ", "Could not open the install screen: ", "无法打开安装界面：") + e.getMessage());
						}
					} else {
						bar.setVisibility(View.GONE);
						prog.setText(error == null ? t("やめました", "Stopped", "已停止")
								: t("更新できませんでした: ", "Update failed: ", "更新失败：") + error);
					}
					Button pos = d.getButton(AlertDialog.BUTTON_POSITIVE);
					pos.setText(t("更新する", "Update", "更新"));
					pos.setEnabled(true);
				});
			}
		};
		d.setOnShowListener(x -> {
			d.getButton(AlertDialog.BUTTON_NEUTRAL).setOnClickListener(v -> openPage(a));
			Button pos = d.getButton(AlertDialog.BUTTON_POSITIVE);
			pos.setOnClickListener(v -> {
				if (!inApp) {
					openPage(a);
					d.dismiss();
					return;
				}
				if (loading[0]) {
					CcmUpdate.cancel();
					pos.setEnabled(false);
					return;
				}
				if (!CcmUpdate.start(a, r, listener)) {
					// 前のダウンロードが止まるのを待っているところ
					Toast.makeText(a, t("少し待ってから、もう一度押してください", "Please wait a moment and try again", "请稍候再试"), Toast.LENGTH_SHORT).show();
					return;
				}
				loading[0] = true;
				pos.setText(t("やめる", "Stop", "停止"));
				bar.setProgress(0);
				bar.setVisibility(View.VISIBLE);
				prog.setVisibility(View.VISIBLE);
				prog.setText(t("始めています…", "Starting…", "正在开始…"));
			});
		});
		d.show();
		sShowing = true;
		if (life != null) life.addObserver(closer);
	}
}