package src.comitton.dialog;

import android.app.Activity;
import android.app.AlertDialog;
import android.content.Context;
import android.graphics.Typeface;
import android.view.View;
import android.widget.LinearLayout;
import android.widget.RadioButton;
import android.widget.RadioGroup;
import android.widget.ScrollView;
import android.widget.SeekBar;
import android.widget.TextView;

import java.util.Locale;

import src.comitton.jni.CallCcmLibrary;

/**
 * ComiColorMate: 動きの詳細（Windows版 v0.4.0 の「動き」タブと検出の調整と同じ項目）。
 * 日本語・英語・中国語（簡体字）。端末の言語で切り替わる（それ以外は英語）。
 * 選ぶとすぐ保存して onChanged を呼ぶ（設定を着色コアへ渡すのは呼び出し側）。
 */
public class CcmMotionDialog {
	/** 端末の言語で ja / en / zh を返す。 */
	public static String t(String ja, String en, String zh) {
		String lang = Locale.getDefault().getLanguage();
		if ("ja".equals(lang)) return ja;
		if ("zh".equals(lang)) return zh;
		return en;
	}

	private static final String[] FREQ_KEYS = {"0", "1", "2", "3", "4", "5"};
	private static final int[] SPEEDS = {50, 70, 85, 100, 125, 150, 200};
	private static final String[] EXTRA_KEYS = {"h", "sh", "hp"};
	private static final String[] EXTRA_NAMES = {"head_slide", "shaft_bob", "hip_bob_aggressive"};
	/** 検出の調整: キー, 既定値 */
	private static final String[] TUNE_KEYS = {"fs", "fb", "bs", "hu", "as"};
	private static final int[] TUNE_DEFAULTS = {30, 30, 40, 30, 45};

	private static String[] freqLabels() {
		return new String[]{
				t("1回だけ", "Once", "仅一次"),
				t("控えめ", "Low", "较少"),
				t("ふつう", "Normal", "普通"),
				t("多め", "High", "较多"),
				t("たくさん", "Very high", "很多"),
				t("常に", "Always", "始终"),
		};
	}

	private static String[] sizeLabels() {
		return new String[]{t("控えめ", "Small", "小"), t("ふつう", "Normal", "普通"), t("大きめ", "Large", "大")};
	}

	private static String[] modeLabels() {
		return new String[]{t("自動", "Auto", "自动"), t("オン", "On", "开"), t("オフ", "Off", "关")};
	}

	private static String[] modeSizeLabels() {
		return new String[]{t("小", "small", "小"), t("普", "normal", "中"), t("大", "large", "大")};
	}

	private static String extraDescription(int i) {
		switch (i) {
			case 0:
				return t("頭が手元の物に沿って前後にすべる", "The head slides back and forth along a held object", "头部沿手中的物体前后滑动");
			case 1:
				return t("棒状の物に沿って下半身が動く", "The lower body moves along a stick-like shape", "下半身沿棒状物移动");
			default:
				return t("腰が大きめに上下に揺れる", "The hips bob up and down more strongly", "腰部较大幅度地上下摇动");
		}
	}

	private static String tuneName(int i) {
		switch (i) {
			case 0:
				return t("顔のしきい値", "Face threshold", "脸部阈值");
			case 1:
				return t("体に重なる顔", "Face on a body", "与身体重叠的脸");
			case 2:
				return t("体のしきい値", "Body threshold", "身体阈值");
			case 3:
				return t("頭の範囲（上へ）", "Head area (upward)", "头部范围（向上）");
			default:
				return t("自動の基準", "Auto threshold", "自动阈值");
		}
	}

	private static String tuneDescription(int i) {
		switch (i) {
			case 0:
				return t("この値以上の顔を人物として動かす。下げるほど多く見つかる",
						"Faces at or above this value are moved. Lower finds more",
						"分数不低于此值的脸会动起来。越低找到越多");
			case 1:
				return t("体の枠の中にある顔は、この値まで低くても顔とみなす",
						"A face inside a body box counts as a face down to this value",
						"身体框内的脸，分数低至此值也算作脸");
			case 2:
				return t("顔が見えない体も、この値以上なら人物として動かす",
						"Bodies without a face are moved at or above this value",
						"看不到脸的身体，分数不低于此值也会动起来");
			case 3:
				return t("頭として動かす範囲を顔の上へどれだけ広げるか（顔の高さに対する割合）",
						"How far the moving head area reaches above the face (share of the face height)",
						"作为头部移动的范围向脸上方扩展多少（相对脸高的比例）");
			default:
				return t("「自動」で動かす人物の確からしさ。下げるほど多く動く",
						"How sure a person must be to move in \"Auto\". Lower moves more",
						"“自动”时让人物动起来所需的置信度。越低动得越多");
		}
	}

	private static String onOff(boolean on) {
		return on ? t("オン", "On", "开") : t("オフ", "Off", "关");
	}

	private static int modeIndex(String v) {
		if (v.startsWith("1")) return 1;
		if (v.startsWith("0")) return 2;
		return 0;
	}

	private static int modeSize(String v) {
		if (v.length() >= 2 && v.charAt(1) >= '0' && v.charAt(1) <= '2') return v.charAt(1) - '0';
		return 1;
	}

	private static String speedLabel(int percent) {
		return t(String.format(Locale.US, "%.2f倍", percent / 100f), String.format(Locale.US, "%.2f×", percent / 100f),
				String.format(Locale.US, "%.2f倍", percent / 100f)).replace("0倍", "倍").replace("0×", "×");
	}

	/** 動きの段階（0=オフ 1=段階1 2=段階2・640 3=段階2・1280）の表示名。 */
	public static String[] stageLabels() {
		return new String[]{
				t("オフ", "Off", "关"),
				t("段階1（顔だけ・追加モデルなし）", "Stage 1 (faces only, no extra model)", "阶段1（仅脸部・无额外模型）"),
				t("段階2・640（速い・おすすめ）", "Stage 2 · 640 (fast, recommended)", "阶段2・640（快・推荐）"),
				t("段階2・1280（Windows版と同じ・遅い）", "Stage 2 · 1280 (as on Windows, slow)", "阶段2・1280（与Windows版相同・慢）"),
		};
	}

	/**
	 * 動きの設定（AI着色の設定とは別の画面。Windows版 v0.4.0 の「動き」タブと検出の調整と同じ項目）。
	 * onChanged は設定を変えたとき、saveGif は「GIFに保存」を選んだとき（null なら出さない）。
	 */
	public static void show(Activity a, Runnable onChanged, Runnable saveGif) {
		final int stage = CallCcmLibrary.motionMode(a);
		final int freq = Math.max(0, Math.min(5, CallCcmLibrary.motionOptInt(a, "f")));
		final int size = Math.max(0, Math.min(2, CallCcmLibrary.motionOptInt(a, "s")));
		final int speed = CallCcmLibrary.motionOptInt(a, "sp");
		final boolean expressions = !"0".equals(CallCcmLibrary.motionOpt(a, "x"));
		final boolean sfx = !"0".equals(CallCcmLibrary.motionOpt(a, "sfx"));
		java.util.List<String> list = new java.util.ArrayList<>();
		list.add(t("動き", "Motion", "动作") + ": " + stageLabels()[stage]);
		for (int i = 0; i < 3; i++) {
			String v = CallCcmLibrary.motionOpt(a, EXTRA_KEYS[i]);
			list.add(EXTRA_NAMES[i] + ": " + modeLabels()[modeIndex(v)] + "・" + t("大きさ", "size", "幅度") + modeSizeLabels()[modeSize(v)]);
		}
		list.add(t("表情", "Expressions", "表情") + ": " + onOff(expressions));
		list.add(t("擬音", "Sound effects", "拟声词") + ": " + onOff(sfx));
		list.add(t("頻度", "Frequency", "频率") + ": " + freqLabels()[freq]);
		list.add(t("大きさ（全体）", "Size (overall)", "幅度（整体）") + ": " + sizeLabels()[size]);
		list.add(t("スピード", "Speed", "速度") + ": " + speedLabel(speed));
		list.add(t("検出の調整（▲が既定）", "Detection tuning (▲ = default)", "检测调整（▲为默认）"));
		list.add(t("検出の調整を既定に戻す", "Reset detection tuning", "将检测调整恢复默认"));
		if (saveGif != null) {
			list.add(t("表示中のページをGIFに保存（6秒）", "Save the page on screen as GIF (6 s)", "将当前页面保存为GIF（6秒）"));
		}
		final String[] rows = list.toArray(new String[0]);
		final Runnable again = () -> show(a, onChanged, saveGif);
		new AlertDialog.Builder(a)
				.setCustomTitle(CcmUi.title(a, t("動きの設定", "Motion settings", "动作设置")))
				.setItems(rows, (d, which) -> {
					switch (which) {
						case 0:
							choose(a, rows[0], stageLabels(), stage,
									i -> CallCcmLibrary.prefs(a).edit().putInt(CallCcmLibrary.KEY_MOTION, i).apply(), onChanged, again);
							break;
						case 1:
						case 2:
						case 3:
							extra(a, which - 1, onChanged, again);
							break;
						case 4:
							CallCcmLibrary.setMotionOpt(a, "x", expressions ? "0" : "1");
							onChanged.run();
							again.run();
							break;
						case 5:
							CallCcmLibrary.setMotionOpt(a, "sfx", sfx ? "0" : "1");
							onChanged.run();
							again.run();
							break;
						case 6:
							choose(a, rows[6], freqLabels(), freq, i -> CallCcmLibrary.setMotionOpt(a, "f", FREQ_KEYS[i]), onChanged, again);
							break;
						case 7:
							choose(a, rows[7], sizeLabels(), size, i -> CallCcmLibrary.setMotionOpt(a, "s", String.valueOf(i)), onChanged, again);
							break;
						case 8: {
							String[] labels = new String[SPEEDS.length];
							int sel = 3;
							for (int i = 0; i < SPEEDS.length; i++) {
								labels[i] = speedLabel(SPEEDS[i]);
								if (SPEEDS[i] == speed) sel = i;
							}
							choose(a, rows[8], labels, sel, i -> CallCcmLibrary.setMotionOpt(a, "sp", String.valueOf(SPEEDS[i])), onChanged, again);
							break;
						}
						case 9:
							tuning(a, onChanged, again);
							break;
						case 10:
							for (String k : TUNE_KEYS) CallCcmLibrary.setMotionOpt(a, k, null);
							onChanged.run();
							again.run();
							break;
						case 11:
							if (saveGif != null) saveGif.run();
							break;
					}
				})
				.setNegativeButton(t("閉じる", "Close", "关闭"), null)
				.show();
	}

	private interface Pick {
		void pick(int index);
	}

	private static void choose(Activity a, String title, String[] labels, int selected, Pick pick, Runnable onChanged, Runnable again) {
		new AlertDialog.Builder(a)
				.setCustomTitle(CcmUi.title(a, title))
				.setSingleChoiceItems(labels, selected, (d, i) -> {
					d.dismiss();
					pick.pick(i);
					onChanged.run();
					again.run();
				})
				.setNegativeButton(t("戻る", "Back", "返回"), (d, i) -> again.run())
				.show();
	}

	private static int dp(Activity a, int v) {
		return (int) (v * a.getResources().getDisplayMetrics().density);
	}

	private static TextView text(Context a, String s, boolean bold, int sp) {
		TextView v = new TextView(a);
		v.setText(s);
		v.setTextSize(sp);
		if (bold) v.setTypeface(Typeface.DEFAULT_BOLD);
		return CcmUi.dark(v, bold || sp >= 14);
	}

	/** head_slide / shaft_bob / hip_bob_aggressive: 自動/オン/オフ と 大きさ 小/普/大。 */
	private static void extra(Activity a, int i, Runnable onChanged, Runnable again) {
		// 部品は確認画面のテーマで作る（画面のテーマのままだと文字が背景と同じ色で見えなくなる）
		final AlertDialog.Builder builder = new AlertDialog.Builder(a);
		final Context c = builder.getContext();
		String v = CallCcmLibrary.motionOpt(a, EXTRA_KEYS[i]);
		LinearLayout box = new LinearLayout(c);
		box.setOrientation(LinearLayout.VERTICAL);
		int pad = dp(a, 20);
		box.setPadding(pad, dp(a, 8), pad, 0);
		box.addView(text(c, extraDescription(i), false, 14));
		box.addView(text(c, t("自動: 確かに人物と分かるコマだけ。オン: いつも。オフ: 使わない。",
				"Auto: only panels with a clearly detected person. On: always. Off: never.",
				"自动：仅限确定有人物的分格。开：始终。关：不使用。"), false, 12));
		final RadioGroup modes = new RadioGroup(c);
		modes.setOrientation(RadioGroup.HORIZONTAL);
		String[] ml = modeLabels();
		for (int k = 0; k < 3; k++) {
			RadioButton b = CcmUi.dark(new RadioButton(c), true);
			b.setText(ml[k]);
			b.setId(View.generateViewId());
			modes.addView(b);
			if (k == modeIndex(v)) b.setChecked(true);
		}
		box.addView(modes);
		box.addView(text(c, t("大きさ", "Size", "幅度"), true, 14));
		box.addView(text(c, t("動く幅。小=60%、普=100%、大=150%", "How far it moves. Small 60%, normal 100%, large 150%",
				"动作幅度。小=60%、中=100%、大=150%"), false, 12));
		final RadioGroup sizes = new RadioGroup(c);
		sizes.setOrientation(RadioGroup.HORIZONTAL);
		String[] sl = modeSizeLabels();
		for (int k = 0; k < 3; k++) {
			RadioButton b = CcmUi.dark(new RadioButton(c), true);
			b.setText(sl[k]);
			b.setId(View.generateViewId());
			sizes.addView(b);
			if (k == modeSize(v)) b.setChecked(true);
		}
		box.addView(sizes);
		builder
				.setCustomTitle(CcmUi.title(c, EXTRA_NAMES[i]))
				.setView(box)
				.setPositiveButton("OK", (d, w) -> {
					int m = modes.indexOfChild(modes.findViewById(modes.getCheckedRadioButtonId()));
					int s = sizes.indexOfChild(sizes.findViewById(sizes.getCheckedRadioButtonId()));
					char code = m == 1 ? '1' : m == 2 ? '0' : 'a';
					CallCcmLibrary.setMotionOpt(a, EXTRA_KEYS[i], "" + code + Math.max(0, Math.min(2, s < 0 ? 1 : s)));
					onChanged.run();
					again.run();
				})
				.setNegativeButton(t("戻る", "Back", "返回"), (d, w) -> again.run())
				.show();
	}

	/** 検出の調整: 5つのしきい値（0〜100%）。▲が既定。 */
	private static void tuning(Activity a, Runnable onChanged, Runnable again) {
		// 部品は確認画面のテーマで作る（画面のテーマのままだと文字が背景と同じ色で見えなくなる）
		final AlertDialog.Builder builder = new AlertDialog.Builder(a);
		final Context c = builder.getContext();
		LinearLayout box = new LinearLayout(c);
		box.setOrientation(LinearLayout.VERTICAL);
		int pad = dp(a, 20);
		box.setPadding(pad, dp(a, 8), pad, 0);
		final SeekBar[] bars = new SeekBar[TUNE_KEYS.length];
		for (int i = 0; i < TUNE_KEYS.length; i++) {
			final int idx = i;
			final TextView head = text(c, "", true, 14);
			box.addView(head);
			box.addView(text(c, tuneDescription(i), false, 12));
			SeekBar bar = new SeekBar(c);
			bar.setMax(100);
			bar.setProgress(CallCcmLibrary.motionOptInt(a, TUNE_KEYS[i]));
			final Runnable label = () -> {
				int v = bars[idx].getProgress();
				head.setText(tuneName(idx) + ": " + String.format(Locale.US, "%.2f", v / 100f)
						+ (v == TUNE_DEFAULTS[idx] ? " ▲" : "  (▲" + String.format(Locale.US, "%.2f", TUNE_DEFAULTS[idx] / 100f) + ")"));
			};
			bars[i] = bar;
			bar.setOnSeekBarChangeListener(new SeekBar.OnSeekBarChangeListener() {
				@Override
				public void onProgressChanged(SeekBar s, int p, boolean user) {
					label.run();
				}

				@Override
				public void onStartTrackingTouch(SeekBar s) {
				}

				@Override
				public void onStopTrackingTouch(SeekBar s) {
				}
			});
			label.run();
			bar.setPadding(0, dp(a, 6), 0, dp(a, 14));
			box.addView(bar);
		}
		box.addView(text(c, t("変えると表示中のページから解析し直します（結果は設定ごとに保存）。",
				"Changing these analyses pages again, starting from the one shown (results are kept per setting).",
				"更改后会从当前页开始重新分析（结果按设置分别保存）。"), false, 12));
		ScrollView sv = new ScrollView(c);
		sv.addView(box);
		builder
				.setCustomTitle(CcmUi.title(c, t("検出の調整（▲が既定）", "Detection tuning (▲ = default)", "检测调整（▲为默认）")))
				.setView(sv)
				.setPositiveButton("OK", (d, w) -> {
					for (int i = 0; i < TUNE_KEYS.length; i++) {
						CallCcmLibrary.setMotionOpt(a, TUNE_KEYS[i], String.valueOf(bars[i].getProgress()));
					}
					onChanged.run();
					again.run();
				})
				.setNeutralButton(t("既定に戻す", "Reset", "恢复默认"), (d, w) -> {
					for (String k : TUNE_KEYS) CallCcmLibrary.setMotionOpt(a, k, null);
					onChanged.run();
					again.run();
				})
				.setNegativeButton(t("戻る", "Back", "返回"), (d, w) -> again.run())
				.show();
	}
}
