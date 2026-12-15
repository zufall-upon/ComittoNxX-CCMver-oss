package src.comitton.dialog;

import android.os.Bundle;
import android.view.LayoutInflater;
import android.view.View;
import android.view.ViewGroup;

import androidx.annotation.NonNull;
import androidx.annotation.Nullable;
import androidx.fragment.app.DialogFragment;
import androidx.fragment.app.Fragment;
import androidx.fragment.app.FragmentActivity;
import androidx.fragment.app.FragmentFactory;

/**
 * ComiColorMate: 画面の回転などで Activity が作り直されるとき、メニュー（TabDialogFragment とその中のページ）の
 * ように引数なしで作れない Fragment があると、元の ComittoNxX は「could not find Fragment constructor」で落ちる。
 * 作れない Fragment は、何も表示せずすぐ消える空の Fragment に置き換える（開いていたメニューは閉じた扱い）。
 * Activity の super.onCreate より前に install を呼ぶこと。
 */
public final class CcmFragmentGuard {
	private CcmFragmentGuard() {}

	public static void install(FragmentActivity activity) {
		activity.getSupportFragmentManager().setFragmentFactory(new FragmentFactory() {
			@NonNull
			@Override
			public Fragment instantiate(@NonNull ClassLoader classLoader, @NonNull String className) {
				try {
					return super.instantiate(classLoader, className);
				} catch (Fragment.InstantiationException e) {
					src.comitton.jni.CallCcmLibrary.log(src.comitton.jni.CallCcmLibrary.LOG_INFO,
							"画面の作り直しで開き直せないメニューを閉じた: " + className);
					return new Gone();
				}
			}
		});
	}

	/** 作り直しで戻せなかった Fragment の代わり。表示せず、すぐ自分を外す。 */
	public static class Gone extends DialogFragment {
		public Gone() {}

		@Override
		public void onCreate(@Nullable Bundle savedInstanceState) {
			super.onCreate(savedInstanceState);
			setShowsDialog(false);
		}

		@Nullable
		@Override
		public View onCreateView(@NonNull LayoutInflater inflater, @Nullable ViewGroup container, @Nullable Bundle savedInstanceState) {
			return null;
		}

		@Override
		public void onStart() {
			super.onStart();
			try {
				getParentFragmentManager().beginTransaction().remove(this).commitAllowingStateLoss();
			} catch (Exception ignored) {
			}
		}
	}
}
