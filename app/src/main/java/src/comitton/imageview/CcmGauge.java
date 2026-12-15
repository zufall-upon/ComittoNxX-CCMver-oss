package src.comitton.imageview;

/** ComiColorMate: 画面左上のゲージ1本（着色・動き・まるごと先読み）。 */
public final class CcmGauge {
	public static final int KIND_COLOR = 0;
	public static final int KIND_MOTION = 1;
	public static final int KIND_BATCH = 2;

	/** 色分け（KIND_*） */
	public final int kind;
	/** 左の短い名前（着色・動き・先読み） */
	public final String label;
	/** 0〜1。負なら「動いているが量は分からない」（流れる帯で描く） */
	public final float frac;
	/** 右の短い数字（34/80 など） */
	public final String right;
	/** 名前の横の小さな札（GPU・CPU など）。無ければ null */
	public final String tag;
	/** 名前の前の丸の色（0 なら描かない）。今のページの状態など */
	public final int dot;
	/** 失敗中（赤で描く） */
	public final boolean bad;

	public CcmGauge(int kind, String label, float frac, String right, String tag, int dot, boolean bad) {
		this.kind = kind;
		this.label = label;
		this.frac = frac;
		this.right = right;
		this.tag = tag;
		this.dot = dot;
		this.bad = bad;
	}

	/** 描き直しが要るか比べる用 */
	String key() {
		return kind + "|" + label + "|" + Math.round(frac * 200) + "|" + right + "|" + tag + "|" + dot + "|" + bad;
	}
}
