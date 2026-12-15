package src.comitton.dialog;

import android.app.Activity;
import android.app.AlertDialog;
import android.widget.ScrollView;
import android.widget.TextView;

import java.io.ByteArrayOutputStream;
import java.io.InputStream;
import java.nio.charset.StandardCharsets;

/** ComiColorMate: ライセンス表記（assets/ccm_licenses.txt）を出す。 */
public class CcmLicenseDialog {
	public static void show(Activity activity) {
		String text;
		try (InputStream in = activity.getAssets().open("ccm_licenses.txt")) {
			ByteArrayOutputStream out = new ByteArrayOutputStream();
			byte[] buf = new byte[8192];
			int n;
			while ((n = in.read(buf)) > 0) {
				out.write(buf, 0, n);
			}
			text = new String(out.toByteArray(), StandardCharsets.UTF_8);
		} catch (Exception e) {
			text = "ライセンス表記を読み込めませんでした: " + e;
		}
		float density = activity.getResources().getDisplayMetrics().density;
		int pad = (int) (16 * density);
		TextView view = new TextView(activity);
		view.setText(text);
		view.setTextIsSelectable(true);
		view.setTextSize(12);
		CcmUi.dark(view, true);
		view.setPadding(pad, pad / 2, pad, pad / 2);
		ScrollView scroll = new ScrollView(activity);
		scroll.addView(view);
		new AlertDialog.Builder(activity)
				.setCustomTitle(CcmUi.title(activity, "ライセンス表記"))
				.setView(scroll)
				.setPositiveButton("閉じる", null)
				.show();
	}
}
