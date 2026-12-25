package src.comitton.fileview.view.list;

import src.comitton.common.DEF;
import src.comitton.common.ImageAccess;
import src.comitton.fileview.FileSelectActivity;
import src.comitton.fileview.view.DrawNoticeListener;
import jp.dip.muracoro.comittonx.R;
import android.content.Context;
import android.content.res.Configuration;
import android.content.res.Resources;
import android.graphics.Bitmap;
import android.graphics.Canvas;
import android.graphics.Paint;
import android.graphics.Paint.FontMetrics;
import android.graphics.Paint.Style;
import android.graphics.Rect;
import android.graphics.Typeface;
import android.view.MotionEvent;

public class ToolbarArea {
	private static final int BUTTON_NUM = 6;

	// ComiColorMate: 末尾の「AI先読み」ボタン（アイコンはコードで描く）
	private int mCcmDone = 0;
	private int mCcmTotal = 0;
	private boolean mCcmRunning = false;
	private Paint mCcmPaint;

	private Bitmap[] mBitmap;
	private int mTouchIndex;
	private String[] mNameText;

	int mColorShadow;

	private boolean mShowToolbar;	/* ツールバー表示ON/OFF */
	private boolean mShowLabel;		/* ラベル表示ON/OFF */
	private int mBakColor;
	private int mToolbarSize;
	private int mSizeFont;
	private int mSizeBitmap;
	private int mTextMargin;
	private int mTextAscent;

	private Paint mBitmapPaint;
	private Paint mFillPaint;
	private Paint mLinePaint;
	private Paint mTextPaint;

	private DrawNoticeListener mDrawNoticeListener = null;

	private int mAreaWidth;
	private int mAreaHeight;

	private Context mContext;

	// ビューサイズ
	public ToolbarArea(Context context, DrawNoticeListener listener) {
		mContext = context;
		Resources res = mContext.getResources();
		// ボタン名称をリソースから読み込み
		loadNames(res);
		mCcmPaint = new Paint(Paint.ANTI_ALIAS_FLAG);

		mTouchIndex = -1;

		mBitmapPaint = new Paint();
		mFillPaint = new Paint();
		mFillPaint.setStyle(Style.FILL);
		mLinePaint = new Paint();
		mLinePaint.setStyle(Style.STROKE);
		mTextPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
		mTextPaint.setTypeface(Typeface.DEFAULT);
		mTextPaint.setTextAlign(Paint.Align.CENTER);

		mDrawNoticeListener = listener;
	}

	// ボタン名称（表示するボタンは設定で増減するので、表示の設定のたびに読み直す）
	private void loadNames(Resources res) {
		int[] listtype = getToolbartext();
		mNameText = new String[listtype.length];
		for (int i = 0; i < listtype.length; i++) {
			mNameText[i] = listtype[i] != 0 ? res.getString(listtype[i])
					: src.comitton.dialog.CcmMotionDialog.t("AI先読み", "Prefetch", "AI预读");
		}
	}

	protected void drawArea(Canvas canvas, int baseX, int baseY) {
		if (!mShowToolbar) {
			return;
		}

		int cx = mAreaWidth;
		int cy = mAreaHeight;
		int[] drawarea = getToolbarTypes();
		int button_num = drawarea.length;

		// グラデーション幅算出
		int[] bmp_x = new int[button_num];
		int[] bmp_y = new int[button_num];
		int line1, line2;

		for (int i = 0; i < button_num; i++) {
			boolean btnDown = false;
			if (mTouchIndex == i) {
				btnDown = true;
			}

			if (btnDown) {
				mFillPaint.setColor(mColorShadow);
			}
			else {
				mFillPaint.setColor(mBakColor);
			}
			if (cx > cy) {
				line1 = baseX + cx * i / button_num;
				line2 = baseX + cx * (i + 1) / button_num;

				bmp_x[i] = baseX + cx * (i * 2 + 1) / (button_num * 2) - mSizeBitmap / 2;
				bmp_y[i] = baseY + (cy - (mSizeBitmap + (mShowLabel ? mSizeFont + mTextMargin : 0))) / 2;

				// 押されていないか押されてても違うボタン
				canvas.drawRect(line1, baseY + 0, line2, baseY + cy, mFillPaint);
			}
			else {
				line1 = baseY + cy * i / button_num;
				line2 = baseY + cy * (i + 1) / button_num;

				bmp_x[i] = baseX + (cx - mSizeBitmap) / 2;
				bmp_y[i] = baseY + cy * (i * 2 + 1) / (button_num * 2) - (mSizeBitmap + (mShowLabel ? mSizeFont + mTextMargin : 0)) / 2;

				// 押されていないか押されてても違うボタン
				canvas.drawRect(baseX + 0, line1, baseX + cx, line2, mFillPaint);
			}
		}

		// ビットマップ描画
		for (int i = 0; i < button_num; i++) {
			if (drawarea[i] == DEF.TOOLBAR_CCM) {
				drawCcmIcon(canvas, bmp_x[i], bmp_y[i]);
				continue;
			}
			Bitmap bm = mBitmap[i];
			canvas.drawBitmap(bm,  bmp_x[i], bmp_y[i], mBitmapPaint);
		}

		if (mShowLabel) {
			for (int i = 0; i < button_num; i++) {
				int tx = bmp_x[i] + mSizeBitmap / 2;
				int ty = bmp_y[i] + mSizeBitmap + mTextMargin + mTextAscent;
				String label = mNameText[i];
				if (drawarea[i] == DEF.TOOLBAR_CCM && mCcmTotal > 0) {
					label = mCcmDone + "/" + mCcmTotal;
				}
				canvas.drawText(label, tx, ty, mTextPaint);
			}
		}
		return;
	}

	public Rect setDrawArea(int x1, int y1, int x2, int y2, int orientation) {
		int cx = 0;
		int cy = 0;

		if (mShowToolbar) {
			cx = x2 - x1;
			cy = y2 - y1;

			if (orientation == Configuration.ORIENTATION_LANDSCAPE) {
				cx = mToolbarSize;
			}
			else if (orientation == Configuration.ORIENTATION_PORTRAIT) {
				cy = mToolbarSize;
			}
		}
		mAreaWidth = cx;
		mAreaHeight = cy;
		return new Rect(x1, y1, x1 + cx, y1 + cy);
	}

	// 終了時に解放
	protected void onDetachedFromWindow() {
		// スクロールの停止
	}

	public int sendTouchEvent(int action, int x, int y) {
		int cx = mAreaWidth;
		int cy = mAreaHeight;
		int index;
		boolean inArea;
		int ret = -1;
		int[] drawarea = getToolbarTypes();
		int button_num = drawarea.length;

		// エリア内かを求める
		if (0 <= x && x < cx && 0 <= y && y <= cy) {
			inArea = true;
		}
		else {
			inArea = false;
		}

		// タッチしたボタンのインデックスを求める
		if (!inArea) {
			index = -1;
		}
		else if (cx > cy) {
			index = x * button_num / cx;
		}
		else {
			index = y * button_num / cy;
		}

		// イベント処理
		switch (action) {
			case MotionEvent.ACTION_DOWN:
				if (inArea) {
					// 押された
					mTouchIndex = index;
					update();
				}
				break;

			case MotionEvent.ACTION_MOVE:
				if (index != mTouchIndex) {
					mTouchIndex = index;
					update();
				}
				break;

			case MotionEvent.ACTION_UP:
				if (index != -1) {
					ret = index;
				}
				mTouchIndex = -1;
				update();
				break;
		}
		return ret;
	}

	public void setDisplay(boolean show, int size, boolean label, int drawcolor, int bakcolor) {
		mShowToolbar = show;
		if (show) {
			mShowLabel = label;
			if (label) {
				mSizeBitmap = (int)(size * 0.60);
				mSizeFont = (int)(size * 0.20);
				mTextMargin = (int)(size * 0.05);
				mTextPaint.setTextSize(mSizeFont);
				FontMetrics fm = mTextPaint.getFontMetrics();
				mTextAscent = (int) (-fm.ascent);
			}
			else {
				mSizeBitmap = (int)(size * 0.6);
				mSizeFont = 0;
				mTextMargin = 0;
			}
		}
		mToolbarSize = size;

		mBakColor = bakcolor;
		mColorShadow = DEF.calcColor(mBakColor, -16);

		// ビットマップリソースを読み込み
		Resources res = mContext.getResources();
		loadNames(res);
		int[] listtype = getToolbaricon();
		mBitmap = new Bitmap[listtype.length];
		if (mShowToolbar) {
			for (int i = 0; i < listtype.length; i++) {
				if (listtype[i] != 0) {
					mBitmap[i] = ImageAccess.createIcon(res, listtype[i], mSizeBitmap, drawcolor);
				}
			}
			mTextPaint.setColor(drawcolor);
		}
		return;
	}

	/** AI先読みボタンの進み具合（total=0 で非表示） */
	public void setCcmProgress(int done, int total, boolean running) {
		if (done == mCcmDone && total == mCcmTotal && running == mCcmRunning) {
			return;
		}
		mCcmDone = done;
		mCcmTotal = total;
		mCcmRunning = running;
		if (mDrawNoticeListener != null && mShowToolbar) {
			update();
		}
	}

	/** 色の輪のアイコン＋外周に進み具合のゲージ */
	private void drawCcmIcon(Canvas canvas, int x, int y) {
		float size = mSizeBitmap;
		float cx = x + size / 2f;
		float cy = y + size / 2f;
		Paint p = mCcmPaint;
		p.setShader(null);
		// 外側のゲージ
		float gw = Math.max(2f, size * 0.10f);
		float gr = size / 2f - gw / 2f;
		android.graphics.RectF oval = new android.graphics.RectF(cx - gr, cy - gr, cx + gr, cy + gr);
		p.setStyle(Style.STROKE);
		p.setStrokeWidth(gw);
		p.setStrokeCap(Paint.Cap.ROUND);
		p.setColor(0x40808080);
		canvas.drawArc(oval, 0, 360, false, p);
		if (mCcmTotal > 0) {
			float sweep = 360f * Math.min(1f, mCcmDone / (float) mCcmTotal);
			p.setColor(mCcmRunning ? 0xFF2EC27E : 0xFF3584E4);
			if (sweep > 0) {
				canvas.drawArc(oval, -90, sweep, false, p);
			}
		}
		// 中の色の輪（虹色）
		float ir = size * 0.30f;
		int[] colors = { 0xFFFF5252, 0xFFFFC107, 0xFF8BC34A, 0xFF26C6DA, 0xFF5C6BC0, 0xFFEC407A, 0xFFFF5252 };
		p.setShader(new android.graphics.SweepGradient(cx, cy, colors, null));
		p.setStyle(Style.FILL);
		canvas.drawCircle(cx, cy, ir, p);
		p.setShader(null);
		// 再生マーク（動いていない時）か停止マーク（まとめて先読み中）
		p.setColor(0xFFFFFFFF);
		float m = ir * 0.45f;
		if (mCcmRunning) {
			canvas.drawRect(cx - m * 0.8f, cy - m * 0.8f, cx + m * 0.8f, cy + m * 0.8f, p);
		}
		else {
			android.graphics.Path tri = new android.graphics.Path();
			tri.moveTo(cx - m * 0.6f, cy - m);
			tri.lineTo(cx + m, cy);
			tri.lineTo(cx - m * 0.6f, cy + m);
			tri.close();
			canvas.drawPath(tri, p);
		}
	}

	private int[] getToolbartext() {
		int listnum = BUTTON_NUM;
		boolean mReadPositionSyncSet = FileSelectActivity.getReadPositionSyncSet();
		boolean mWebServerIconSet = FileSelectActivity.getWebServerIcon();
		boolean mSearchSettingIcon = FileSelectActivity.getSearchSettingIcon();
		listnum = (mReadPositionSyncSet) ? (listnum + 1) : listnum;
		listnum = (mWebServerIconSet) ? (listnum + 1) : listnum;
		listnum = (mSearchSettingIcon) ? (listnum + 1) : listnum;
		int[] listtype = new int[listnum + 1];	// 最後の 0 は AI先読み
		int index = 0;
		listtype[index] = R.string.toolbar00;
		index++;
		listtype[index] = R.string.toolbar01;
		index++;
		listtype[index] = R.string.toolbar02;
		index++;
		listtype[index] = R.string.toolbar03;
		index++;
		if (mReadPositionSyncSet) {
			listtype[index] = R.string.toolbar06;
			index++;
		}
		if (mWebServerIconSet) {
			listtype[index] = R.string.toolbar07;
			index++;
		}
		if (mSearchSettingIcon) {
			listtype[index] = R.string.toolbar08;
			index++;
		}
		listtype[index] = R.string.toolbar04;
		index++;
		listtype[index] = R.string.toolbar05;
		return listtype;
	}

	private int[] getToolbaricon() {
		int listnum = BUTTON_NUM;
		boolean mReadPositionSyncSet = FileSelectActivity.getReadPositionSyncSet();
		boolean mWebServerIconSet = FileSelectActivity.getWebServerIcon();
		boolean mSearchSettingIcon = FileSelectActivity.getSearchSettingIcon();
		listnum = (mReadPositionSyncSet) ? (listnum + 1) : listnum;
		listnum = (mWebServerIconSet) ? (listnum + 1) : listnum;
		listnum = (mSearchSettingIcon) ? (listnum + 1) : listnum;
		int[] listtype = new int[listnum + 1];	// 最後の 0 は AI先読み（コードで描く）
		int index = 0;
		listtype[index] = R.drawable.toolbar_back;
		index++;
		listtype[index] = R.drawable.toolbar_refresh;
		index++;
		listtype[index] = R.drawable.toolbar_mode;
		index++;
		listtype[index] = R.drawable.toolbar_search;
		index++;
		if (mReadPositionSyncSet) {
			listtype[index] = R.drawable.toolbar_sync;
			index++;
		}
		if (mWebServerIconSet) {
			listtype[index] = R.drawable.websharingicon;
			index++;
		}
		if (mSearchSettingIcon) {
			listtype[index] = android.R.drawable.ic_menu_search;
			index++;
		}
		listtype[index] = R.drawable.add_directory;
		index++;
		listtype[index] = R.drawable.toolbar_exit;
		return listtype;
	}

	public static int[] getToolbarTypes() {
		int listnum = BUTTON_NUM;
		boolean mReadPositionSyncSet = FileSelectActivity.getReadPositionSyncSet();
		boolean mWebServerIconSet = FileSelectActivity.getWebServerIcon();
		boolean mSearchSettingIcon = FileSelectActivity.getSearchSettingIcon();
		listnum = (mReadPositionSyncSet) ? (listnum + 1) : listnum;
		listnum = (mWebServerIconSet) ? (listnum + 1) : listnum;
		listnum = (mSearchSettingIcon) ? (listnum + 1) : listnum;
		int[] listtype = new int[listnum + 1];
		int index = 0;
		listtype[index] = DEF.TOOLBAR_PARENT;
		index++;
		listtype[index] = DEF.TOOLBAR_REFRESH;
		index++;
		listtype[index] = DEF.TOOLBAR_THUMBNAIL;
		index++;
		listtype[index] = DEF.TOOLBAR_MARKER;
		index++;
		if (mReadPositionSyncSet) {
			listtype[index] = DEF.TOOLBAR_UPDATE_READPOSITION;
			index++;
		}
		if (mWebServerIconSet) {
			listtype[index] = DEF.TOOLBAR_WEB_SHARING;
			index++;
		}
		if (mSearchSettingIcon) {
			listtype[index] = DEF.TOOLBAR_SEARCHSETTING;
			index++;
		}
		listtype[index] = DEF.TOOLBAR_ADDDIR;
		index++;
		listtype[index] = DEF.TOOLBAR_EXIT;
		index++;
		listtype[index] = DEF.TOOLBAR_CCM;
		return listtype;
	}

	private void update() {
		mDrawNoticeListener.onUpdateArea(ListScreenView.AREATYPE_TOOLBAR, false);
	}
}
