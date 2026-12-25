# ccm-motion（共通クレートのコピー）

`ccm-motion-core` と `ccm-motion-ort` は、ComiColorMate Windows版の軽量モード
（windows-lite/proto/crates、MIT）からそのままコピーしたもの。Android では ccm-core が
path 依存で使う（ccm-core/src/motion.rs）。直すときは元の windows-lite 側を直してからコピーし直す。

人物検出 RT-DETRv4-X（Manga109-s、Apache-2.0）は、静的 INT8 に量子化し、640 版は位置の定数を
作り直した改変版（int8-bench で作成）。ccm-assets/ccm/rtdetr-640-int8.onnx / rtdetr-1280-int8.onnx。
顔検出 lbpcascade_animeface（MIT）は ccm-motion-core/assets に同梱。

2026-12-13: windows-lite 側で直した終了時の後片付け順（モデル→環境→ORT の順に解放し、ORT のライブラリは
プロセス終了まで外さない）を ccm-motion-ort に取り込んだ（ort.rs は丸ごと、lib.rs は RtDetr の並びだけ）。
表情・擬音（WdTagger、Koharu、ccm-motion-core の新しいモジュール）はまだ取り込んでいない。

2026-12-13 22:10: Windows版 v0.4.0（windows-app/ComiColorMate-v0.4.0-src.zip の crates/）の ccm-motion-core と
ccm-motion-ort を丸ごとコピーし直した（無改変）。表情（wd-tagger INT8）・擬音（Koharu 768 INT8）・口元の小物・
head_slide / shaft_bob / hip_bob_aggressive・動かさない理由（PanelScene.notes）が入っている。
モデル wd-tagger-int8.onnx / selected_tags.csv / koharu-layout-768-int8.onnx は Windows版 zip の motion-lite/ から
ccm-assets/ccm/ へ。描画（window_motion.rs の SceneRender 相当）は ccm-core/src/motion.rs に移植した。

2026-12-25: Windows版 v0.6.1（945be39）の変更を取り込んだ。

- ccm-motion-core は丸ごとコピー（無改変）。縦長のページは同じページを横に並べて読む（rtdetr::doubled / single）、
  1枚の絵が2つのコマに分かれて重なったときは1つに戻す（overlapping_halves）、はっきりしない人物の見直し
  （unsure / halves / surer）、顔の枠と涙・汗（SCENE 行の "F"）が入った。
- ccm-motion-ort は Android だけの作り（XNNPACK、NNAPI、RtDetrSplit、KoharuSplit）があるので丸ごとコピーしないこと。
  RtDetr と RtDetrSplit に、1回だけ動かす look と、上の読み方をする detect（read_page）を足した。
  見直しは2回目の推論になるので、GPU で動く RtDetrSplit だけがする。GPU の試しと診断は look どうしを比べる。
  RtDetrSplit の入力も rtdetr::input（平均して縮める）の画素から作り、CPU と同じページを見せる（split_input）。
- ccm-core/src/frame_pool.rs は Windows版の src/frame_pool.rs から（スレッドは4つまで）。
- ccm-core/src/lib.rs の pick_reference は、Windows版の「このページの色で読む」にあたる（表紙の特徴だけ。配色の後処理は無い）。

取り込んでいないもの:

- AI で作る動きと、その上に出る涙・汗のきらめき（Windows版でも軽量モードだけのときは出ない）。"F" は読み飛ばす。
- 見開きを1ページずつ解析する analyze_pages: Android では、別々のファイルのページはもともと1ページずつ解析している。
- 移動量の単位（Scene::unit）: Android は表示する大きさのページを解析するので、いつも等倍。
- DirectML、GPU の取り外しの検出、大きい画面の描画間隔、ウィンドウ・ブラウザ・NeeView・書き出しの変更: Windows だけのもの。
- V6 を 512・SAM なしで動かす変更、着色の合成の並列化、最初のカラーページの色を保つ変更、fix1 の揺れ方: すでに入っている。
