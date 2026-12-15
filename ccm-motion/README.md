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
