package src.comitton.dialog;

import android.app.Activity;
import android.app.AlertDialog;

/**
 * ComiColorMate: 保存した着色・動きを消すときに、何を消すか選ぶ（両方・着色だけ・動きだけ）。
 * 「この作品」は選ぶだけ、「全部」は選んだあと1回だけ確かめる。
 */
public final class CcmClear {
	public interface Then {
		void run(boolean color, boolean motion);
	}

	private CcmClear() {
	}

	/**
	 * @param title   ダイアログの見出し（例「この作品の保存を消す」）
	 * @param confirm true なら選んだあとに「本当に消しますか」を1回出す
	 */
	public static void choose(Activity a, String title, boolean confirm, Then then) {
		String[] rows = {
				CcmMotionDialog.t("着色と動きの両方", "Both colors and motion", "上色和动作两者"),
				CcmMotionDialog.t("着色だけ", "Colors only", "仅上色"),
				CcmMotionDialog.t("動きだけ", "Motion only", "仅动作"),
		};
		new AlertDialog.Builder(a)
				.setCustomTitle(CcmUi.title(a, title))
				.setItems(rows, (d, which) -> {
					boolean color = which != 2;
					boolean motion = which != 1;
					if (!confirm) {
						then.run(color, motion);
						return;
					}
					CcmUi.show(new AlertDialog.Builder(a)
							.setCustomTitle(CcmUi.title(a, title))
							.setMessage(CcmMotionDialog.t("すべての本の保存した", "Delete the saved ", "删除所有书中保存的")
									+ rows[which] + CcmMotionDialog.t("を消します。開いたページからまた解析し直します。",
									" of every book? Pages are analysed again when opened.", "吗？打开的页面会重新分析。"))
							.setPositiveButton(CcmMotionDialog.t("消す", "Delete", "删除"), (d2, w2) -> then.run(color, motion))
							.setNegativeButton(CcmMotionDialog.t("やめる", "Cancel", "取消"), null));
				})
				.setNegativeButton(CcmMotionDialog.t("閉じる", "Close", "关闭"), null)
				.show();
	}
}
