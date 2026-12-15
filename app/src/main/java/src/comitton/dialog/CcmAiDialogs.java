package src.comitton.dialog;

import android.app.Activity;
import android.app.AlertDialog;
import android.content.Intent;
import android.view.View;
import android.widget.Button;
import android.widget.CheckBox;
import android.widget.LinearLayout;
import android.widget.ProgressBar;
import android.widget.ScrollView;
import android.widget.TextView;
import android.widget.Toast;

import java.io.File;
import java.util.List;

import src.comitton.jni.CallCcmLibrary;
import src.comitton.jni.CcmModels;

/**
 * v0.4.1: AI着色・動きの入口（見つけやすく）、モデルのダウンロード、自分の着色モデルの選択。
 * 日本語・英語・中国語（簡体字）。
 */
public final class CcmAiDialogs {
	private CcmAiDialogs() {
	}

	private static String t(String ja, String en, String zh) {
		return CcmMotionDialog.t(ja, en, zh);
	}

	private static int dp(Activity a, int v) {
		return (int) (v * a.getResources().getDisplayMetrics().density);
	}

	private static TextView text(Activity a, String s, boolean primary) {
		TextView v = new TextView(a);
		v.setText(s);
		v.setTextSize(primary ? 15 : 13);
		CcmUi.dark(v, primary);
		v.setPadding(0, dp(a, 4), 0, dp(a, 4));
		return v;
	}

	private static LinearLayout column(Activity a) {
		LinearLayout l = new LinearLayout(a);
		l.setOrientation(LinearLayout.VERTICAL);
		int pad = dp(a, 20);
		l.setPadding(pad, dp(a, 4), pad, dp(a, 4));
		return l;
	}

	private static ScrollView scroll(Activity a, View v) {
		ScrollView s = new ScrollView(a);
		s.addView(v);
		return s;
	}

	// ------------------------------------------------------------ 入口（ファイル一覧のメニュー）

	/**
	 * AI着色・動きのまとめ画面: 着色と動きのオン・オフ、モデルのダウンロード、着色モデルの選択。
	 * onChanged はオン・オフを変えたとき（ビューアなら表示の切替に使う。null 可）。
	 */
	public static void showPanel(Activity a, boolean coloring, boolean motion, OnToggle onChanged) {
		LinearLayout col = column(a);
		CheckBox cColor = CcmUi.dark(new CheckBox(a), true);
		cColor.setText(t("AI着色（白黒のページに色を付ける）", "AI coloring (colors black-and-white pages)", "AI上色（为黑白页面上色）"));
		cColor.setChecked(coloring);
		CheckBox cMotion = CcmUi.dark(new CheckBox(a), true);
		cMotion.setText(t("動き（人物を少し動かす）", "Motion (moves the characters a little)", "动作（让人物轻微动起来）"));
		cMotion.setChecked(motion);
		col.addView(cColor);
		col.addView(cMotion);
		col.addView(text(a, t("どちらか片方だけでも使えます。ビューアのメニュー（AIのタブ）でも切り替えられます。",
				"You can use either one alone. The viewer menu (AI tab) has the same switches.",
				"可以只用其中一个。阅读器菜单（AI 标签）中也能切换。"), false));
		TextView state = text(a, "", false);
		col.addView(state);
		Runnable refresh = () -> state.setText(modelSummary(a));
		refresh.run();

		Button bDl = new Button(a);
		bDl.setText(t("AIモデルのダウンロード…", "Download AI models…", "下载 AI 模型…"));
		Button bUser = new Button(a);
		bUser.setText(t("着色モデルの選択（自分のモデル）…", "Choose coloring model (your own)…", "选择上色模型（自己的模型）…"));
		Button bLic = new Button(a);
		bLic.setText(t("AIモデルのライセンス", "AI model licenses", "AI 模型许可"));
		col.addView(bDl);
		col.addView(bUser);
		col.addView(bLic);

		AlertDialog d = new AlertDialog.Builder(a)
				.setCustomTitle(CcmUi.title(a, t("AI着色・動き", "AI coloring and motion", "AI上色与动作")))
				.setView(scroll(a, col))
				.setPositiveButton(t("閉じる", "Close", "关闭"), null)
				.create();
		CompoundListener l = () -> {
			boolean c = cColor.isChecked(), m = cMotion.isChecked();
			if (onChanged != null) onChanged.toggle(c, m);
			else CallCcmLibrary.setCcmOn(a, c, m);
			refresh.run();
		};
		cColor.setOnCheckedChangeListener((b, v) -> l.changed());
		cMotion.setOnCheckedChangeListener((b, v) -> l.changed());
		bDl.setOnClickListener(v -> showDownload(a, refresh));
		bUser.setOnClickListener(v -> showUserModel(a, refresh));
		bLic.setOnClickListener(v -> CcmLicenseDialog.show(a));
		d.show();
	}

	public interface OnToggle {
		void toggle(boolean coloring, boolean motion);
	}

	private interface CompoundListener {
		void changed();
	}

	/** モデルの状態の短い説明（2行）。 */
	public static String modelSummary(Activity a) {
		File user = CcmModels.userModel(a);
		String color = user != null
				? t("着色モデル: 自分のモデル ", "Coloring model: your own ", "上色模型：自己的模型 ") + user.getName()
				: CcmModels.installed(a, CcmModels.PACK_COLOR)
				? t("着色モデル: 標準（入れてあります）", "Coloring model: standard (installed)", "上色模型：标准（已安装）")
				: t("着色モデル: まだありません（ダウンロードしてください）", "Coloring model: not installed yet (please download)", "上色模型：尚未安装（请下载）");
		String motion = CcmModels.installed(a, CcmModels.PACK_MOTION)
				? t("動きのモデル: 入れてあります", "Motion models: installed", "动作模型：已安装")
				: CcmModels.partial(a, CcmModels.PACK_MOTION)
				? t("動きのモデル: 新しい版の追加分（" + CcmModels.mb(CcmModels.remainingBytes(a, CcmModels.PACK_MOTION)) + "）がまだです。入れるまでは顔だけ動く簡易版で動きます",
						"Motion models: an update (" + CcmModels.mb(CcmModels.remainingBytes(a, CcmModels.PACK_MOTION)) + ") is not downloaded yet; until then a simple face-only motion is used",
						"动作模型：新版本的追加部分（" + CcmModels.mb(CcmModels.remainingBytes(a, CcmModels.PACK_MOTION)) + "）尚未下载，在此之前使用仅脸部的简易动作")
				: t("動きのモデル: まだありません（顔だけ動く簡易版で動きます）", "Motion models: not installed (a simple face-only motion is used)", "动作模型：尚未安装（使用仅脸部的简易动作）");
		return color + "\n" + motion;
	}

	// ------------------------------------------------------------ モデルのダウンロード

	/**
	 * どのモデルを落とすか選んで落とす。after は閉じたとき（null 可）。
	 * 初めての案内にも使う（CcmModels.setAsked はここで呼ぶ）。
	 */
	public static void showDownload(Activity a, Runnable after) {
		CcmModels.setAsked(a);
		LinearLayout col = column(a);
		col.addView(text(a, t("APKを小さくするため、AIのモデルは後からダウンロードします。使う分だけ選んでください（あとでメニューの「AI着色・動き」からも入れられます）。",
				"To keep the app small, AI models are downloaded separately. Choose only what you use (you can also get them later from the \"AI coloring and motion\" menu).",
				"为减小安装包，AI 模型需另外下载。请只选择要用的（之后也可以在“AI上色与动作”菜单中下载）。"), true));
		CheckBox[] boxes = new CheckBox[CcmModels.PACK_COUNT];
		Button[] dels = new Button[CcmModels.PACK_COUNT];
		boolean motionWanted = CallCcmLibrary.motionPref(a);
		for (int p = 0; p < CcmModels.PACK_COUNT; p++) {
			final int pack = p;
			LinearLayout row = new LinearLayout(a);
			row.setOrientation(LinearLayout.HORIZONTAL);
			CheckBox cb = CcmUi.dark(new CheckBox(a), true);
			boxes[p] = cb;
			LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1);
			row.addView(cb, lp);
			Button del = new Button(a);
			del.setText(t("消す", "Delete", "删除"));
			dels[p] = del;
			row.addView(del);
			col.addView(row);
			if (p == CcmModels.PACK_MOTION) {
				col.addView(text(a, t("動きのモデルが無くても、顔だけ動く簡易版で動きます。",
						"Without the motion models, a simple face-only motion is used.",
						"没有动作模型时，使用仅脸部的简易动作。"), false));
			}
			if (p == CcmModels.PACK_MOTION1280) {
				col.addView(text(a, t("動きの設定で「段階2・1280」を選ぶときだけ必要です。",
						"Needed only when you choose \"Stage 2 · 1280\" in motion settings.",
						"仅在动作设置中选择“阶段2·1280”时需要。"), false));
			}
			del.setOnClickListener(v -> CcmUi.show(new AlertDialog.Builder(a)
					.setMessage(CcmModels.packName(pack) + t(" のモデルを消しますか？（また落とせます）", " models will be deleted (you can download them again).", " 模型将被删除（之后可再次下载）。"))
					.setPositiveButton(t("消す", "Delete", "删除"), (dd, w) -> {
						CcmModels.delete(a, pack);
						updateRows(a, boxes, dels, motionWanted, false);
					})
					.setNegativeButton(t("やめる", "Cancel", "取消"), null)));
		}
		updateRows(a, boxes, dels, motionWanted, true);
		if (CcmModels.metered(a)) {
			TextView w = text(a, t("いまはモバイル回線のようです。Wi-Fiでのダウンロードをおすすめします。",
					"You seem to be on mobile data. Downloading over Wi-Fi is recommended.",
					"当前似乎是移动网络。建议使用 Wi-Fi 下载。"), true);
			w.setTextColor(0xFFB00020);
			col.addView(w);
		}
		col.addView(text(a, t("ダウンロード元: GitHub（ComiColorMate の公開ページ）。ライセンスはメニューの「AIモデルのライセンス」に。",
				"Source: GitHub (ComiColorMate public page). Licenses are under \"AI model licenses\".",
				"下载来源：GitHub（ComiColorMate 公开页面）。许可见“AI 模型许可”。"), false));
		ProgressBar bar = new ProgressBar(a, null, android.R.attr.progressBarStyleHorizontal);
		bar.setMax(1000);
		bar.setVisibility(View.GONE);
		col.addView(bar);
		TextView prog = text(a, "", false);
		prog.setVisibility(View.GONE);
		col.addView(prog);

		AlertDialog d = new AlertDialog.Builder(a)
				.setCustomTitle(CcmUi.title(a, t("AIモデルのダウンロード", "Download AI models", "下载 AI 模型")))
				.setView(scroll(a, col))
				.setPositiveButton(t("ダウンロード", "Download", "下载"), null)
				.setNegativeButton(t("あとで", "Later", "稍后"), null)
				.create();
		d.setOnDismissListener(x -> {
			CcmModels.setListener(null);
			if (after != null) after.run();
		});
		CcmModels.Listener listener = new CcmModels.Listener() {
			@Override
			public void onProgress(long done, long total, String name) {
				a.runOnUiThread(() -> {
					bar.setVisibility(View.VISIBLE);
					prog.setVisibility(View.VISIBLE);
					bar.setProgress(total <= 0 ? 0 : (int) (done * 1000 / total));
					prog.setText(CcmModels.mb(done) + " / " + CcmModels.mb(total) + "  " + name
							+ "\n" + t("画面を閉じても続きます。途中で止まっても次は続きから。", "Continues if you close this. Resumes where it stopped.", "关闭此窗口也会继续。中断后可从断点继续。"));
				});
			}

			@Override
			public void onFinished(String error) {
				a.runOnUiThread(() -> {
					if (a.isFinishing()) return;
					if (error == null) {
						Toast.makeText(a, t("AIモデルを入れました", "AI models installed", "AI 模型已安装"), Toast.LENGTH_LONG).show();
						if (d.isShowing()) d.dismiss();
						return;
					}
					if (!"cancel".equals(error)) {
						prog.setText(t("ダウンロードできませんでした: ", "Download failed: ", "下载失败：") + error);
					}
					else {
						prog.setText(t("やめました（次は続きから）", "Stopped (resumes next time)", "已停止（下次从断点继续）"));
					}
					Button pos = d.getButton(AlertDialog.BUTTON_POSITIVE);
					if (pos != null) {
						pos.setText(t("ダウンロード", "Download", "下载"));
						pos.setEnabled(true);
					}
					updateRows(a, boxes, dels, motionWanted, false);
				});
			}
		};
		d.setOnShowListener(x -> {
			Button pos = d.getButton(AlertDialog.BUTTON_POSITIVE);
			if (CcmModels.running()) {
				pos.setText(t("やめる", "Stop", "停止"));
				CcmModels.setListener(listener);
			}
			pos.setOnClickListener(v -> {
				if (CcmModels.running()) {
					CcmModels.cancel();
					pos.setEnabled(false);
					return;
				}
				boolean[] packs = new boolean[CcmModels.PACK_COUNT];
				boolean any = false;
				for (int p = 0; p < packs.length; p++) {
					packs[p] = boxes[p].isChecked() && boxes[p].isEnabled();
					any |= packs[p];
				}
				if (!any) {
					Toast.makeText(a, t("入れるモデルを選んでください", "Choose the models to download", "请选择要下载的模型"), Toast.LENGTH_SHORT).show();
					return;
				}
				pos.setText(t("やめる", "Stop", "停止"));
				for (CheckBox cb : boxes) cb.setEnabled(false);
				for (Button b : dels) b.setEnabled(false);
				prog.setVisibility(View.VISIBLE);
				prog.setText(t("始めています…", "Starting…", "正在开始…"));
				CcmModels.start(a, packs, listener);
			});
		});
		d.show();
	}

	private static void updateRows(Activity a, CheckBox[] boxes, Button[] dels, boolean motionWanted, boolean first) {
		for (int p = 0; p < boxes.length; p++) {
			boolean have = CcmModels.installed(a, p);
			long left = CcmModels.remainingBytes(a, p);
			// 必要な分はあって、GPU で速くする追加分だけがまだ（落とせるようにしておく）
			boolean extras = have && left > 0;
			String label = CcmModels.packName(p) + "（" + CcmModels.mb(CcmModels.packBytes(p)) + "）";
			if (extras) label += t(" … 入れてあります（GPUで速くする追加分 " + CcmModels.mb(left) + " がまだ）",
					" … installed (GPU speed-up files, " + CcmModels.mb(left) + ", not yet)", " … 已安装（GPU 加速的追加部分 " + CcmModels.mb(left) + " 尚未下载）");
			else if (have) label += t(" … 入れてあります", " … installed", " … 已安装");
			else if (left < CcmModels.packBytes(p)) label += t(" … 途中まで（残り ", " … partly (", " … 部分完成（剩余 ") + CcmModels.mb(left) + t("）", " left)", "）");
			boxes[p].setText(label);
			boxes[p].setEnabled((!have || extras) && !CcmModels.running());
			if (have && !extras) boxes[p].setChecked(true);
			else if (extras) boxes[p].setChecked(first || boxes[p].isChecked());
			else if (first) boxes[p].setChecked(p == CcmModels.PACK_COLOR || (p == CcmModels.PACK_MOTION && motionWanted));
			dels[p].setVisibility(have ? View.VISIBLE : View.GONE);
		}
	}

	// ------------------------------------------------------------ 自分の着色モデル

	/** 着色モデルを選ぶ（標準 / 置いた自分のモデル）。after は閉じたとき（null 可）。 */
	public static void showUserModel(Activity a, Runnable after) {
		List<File> models = CcmModels.userModels(a);
		File current = CcmModels.userModel(a);
		String[] rows = new String[models.size() + 1];
		rows[0] = t("標準（ColorUNet・ダウンロードするモデル）", "Standard (ColorUNet, the downloaded model)", "标准（ColorUNet，下载的模型）");
		int checked = 0;
		for (int i = 0; i < models.size(); i++) {
			File f = models.get(i);
			rows[i + 1] = f.getName() + "（" + CcmModels.mb(f.length()) + "）";
			if (current != null && current.getAbsolutePath().equals(f.getAbsolutePath())) checked = i + 1;
		}
		LinearLayout col = column(a);
		File ext = CcmModels.userExtDir(a);
		col.addView(text(a, t("自分で用意した着色モデル（ONNX）を使えます。アプリには含めず配布もしません。モデルのライセンスと使い方はご自身の責任で確かめてください。"
						+ "\n使える形: Manga Light Colorizer V6（512pxで着色・SAMなし。選ぶとはじめの1回だけ端末でGPU用に変換し（約190MB使います）、試してCPUと答えが合えばGPUで動きます。合わなければCPUで動きます）、標準と同じ形の ColorUNet。"
						+ "\n置き方: 「ファイルを選んで追加」か、パソコンから次のフォルダへ .onnx をコピー（長押しで消せます）: ",
				"You can use a coloring model (ONNX) you prepared yourself. It is not included or distributed with the app; check the model's license and use at your own responsibility."
						+ "\nSupported: Manga Light Colorizer V6 (colors at 512 px, no SAM; when chosen it is converted for the GPU on the device the first time (uses about 190 MB) and runs on the GPU if the trial matches the CPU, otherwise on the CPU), or a ColorUNet of the same shape as the standard one."
						+ "\nHow to add: \"Add a file\", or copy the .onnx from a PC into: ",
				"可以使用自己准备的上色模型（ONNX）。应用不包含也不分发该模型，模型许可与用途请自行确认。"
						+ "\n支持：Manga Light Colorizer V6（512px 上色，无 SAM；选择后首次会在设备上转换为 GPU 用（约占 190 MB），试运行与 CPU 一致即用 GPU，否则用 CPU），或与标准相同结构的 ColorUNet。"
						+ "\n添加方法：“选择文件添加”，或从电脑把 .onnx 复制到：")
				+ (ext == null ? "-" : ext.getAbsolutePath()), false));
		final int[] pick = {checked};
		AlertDialog.Builder b = new AlertDialog.Builder(a)
				.setCustomTitle(CcmUi.title(a, t("着色モデルの選択", "Coloring model", "上色模型")))
				.setSingleChoiceItems(rows, checked, (dd, which) -> pick[0] = which)
				.setPositiveButton(t("使う", "Use", "使用"), (dd, w) -> {
					File sel = pick[0] == 0 ? null : models.get(pick[0] - 1);
					if (sel == null) {
						CcmModels.setUserModel(a, null);
						if (after != null) after.run();
						return;
					}
					checkAndUse(a, sel, after);
				})
				.setNeutralButton(t("ファイルを選んで追加…", "Add a file…", "选择文件添加…"), (dd, w) -> {
					Intent i = new Intent(a, CcmPickModelActivity.class);
					a.startActivity(i);
				})
				.setNegativeButton(t("やめる", "Cancel", "取消"), null);
		// 説明は一覧の上（setView だと一覧の下に出るので、題の下に並べる）
		AlertDialog d = b.create();
		LinearLayout head = column(a);
		head.addView(CcmUi.title(a, t("着色モデルの選択", "Coloring model", "上色模型")));
		head.addView(col);
		d.setCustomTitle(head);
		d.show();
		// 長押しで、取り込んだモデルを消す（パソコンから置いた分も消せる）
		d.getListView().setOnItemLongClickListener((parent, view, pos, id) -> {
			if (pos == 0) return false;
			File f = models.get(pos - 1);
			CcmUi.show(new AlertDialog.Builder(a)
					.setMessage(f.getName() + t(" を消しますか？", " will be deleted.", " 将被删除。"))
					.setPositiveButton(t("消す", "Delete", "删除"), (x, w) -> {
						File cur = CcmModels.userModel(a);
						if (cur != null && cur.getAbsolutePath().equals(f.getAbsolutePath())) CcmModels.setUserModel(a, null);
						f.delete();
						d.dismiss();
						showUserModel(a, after);
					})
					.setNegativeButton(t("やめる", "Cancel", "取消"), null));
			return true;
		});
	}

	/** モデルの形を確かめてから使う（数秒かかる）。 */
	static void checkAndUse(Activity a, File f, Runnable after) {
		Toast.makeText(a, t("モデルを確かめています…", "Checking the model…", "正在检查模型…"), Toast.LENGTH_SHORT).show();
		new Thread(() -> {
			String r = CallCcmLibrary.probeModel(f);
			a.runOnUiThread(() -> {
				if (r.startsWith("!")) {
					CcmUi.show(new AlertDialog.Builder(a)
							.setMessage(t("このモデルは使えません: ", "This model cannot be used: ", "无法使用此模型：") + r.substring(1))
							.setPositiveButton(t("閉じる", "Close", "关闭"), null));
					return;
				}
				CcmModels.setUserModel(a, f);
				boolean v6 = "v6".equals(r);
				String kind = v6 ? "Manga Light Colorizer V6（512px）" : "ColorUNet（CPU）";
				Toast.makeText(a, t("着色モデル: ", "Coloring model: ", "上色模型：") + f.getName() + " / " + kind, Toast.LENGTH_LONG).show();
				// V6 は端末で GPU 用に変換（はじめの1回）。できなければ CPU のまま
				if (v6) CcmV6Gpu.ensure(a, f, after);
				else if (after != null) after.run();
			});
		}, "ccm-probe").start();
	}
}
