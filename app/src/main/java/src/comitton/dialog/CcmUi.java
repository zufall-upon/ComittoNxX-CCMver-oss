package src.comitton.dialog;

import android.content.Context;
import android.graphics.Typeface;
import android.widget.CompoundButton;
import android.widget.TextView;

/**
 * AI着色・動きの確認画面の文字色。画面のテーマ（MyAppCompat）は文字色を白に固定しているので、
 * 白い確認画面の上に部品をそのまま作ると文字が見えない。題も部品の文字も黒系に決め打ちする。
 */
public final class CcmUi {
	public static final int PRIMARY = 0xDE000000;
	public static final int SECONDARY = 0x99000000;

	private CcmUi() {
	}

	public static <T extends TextView> T dark(T v, boolean primary) {
		v.setTextColor(primary ? PRIMARY : SECONDARY);
		if (v instanceof CompoundButton) v.setTextColor(PRIMARY);
		return v;
	}

	/** show() の代わり。本文（setMessage）の文字も白になって見えないので、出したあと黒系にする。 */
	public static android.app.AlertDialog show(android.app.AlertDialog.Builder b) {
		android.app.AlertDialog d = b.show();
		TextView tv = d.findViewById(android.R.id.message);
		if (tv != null) dark(tv, true);
		return d;
	}

	/** setTitle の代わり（題の文字も白になって見えないため）。 */
	public static TextView title(Context c, String s) {
		TextView v = new TextView(c);
		v.setText(s);
		v.setTextSize(18);
		v.setTypeface(Typeface.DEFAULT_BOLD);
		v.setTextColor(PRIMARY);
		int pad = (int) (20 * c.getResources().getDisplayMetrics().density);
		v.setPadding(pad, pad, pad, pad / 3);
		return v;
	}
}
