# ccm-assets/ccm の小さいファイル

`ccm-assets/ccm/` は APK に入れる ComiColorMate のファイルを置く場所です。

## リポジトリに入っているもの（小さいファイル3つ）

`app/build.gradle` の `ccmSmallAssets` が APK に同梱します。ビルド時に sha256 を確かめ、無いか違えばビルドを止めます。

| ファイル | 出どころ | ライセンス | sha256 |
|---|---|---|---|
| `ccm-assets/ccm/null-tokens.bin` | ColorUNet-Manga-61M（PianoNic、https://huggingface.co/PianoNic/ColorUNet-Manga-61M ）の `onnx/null-tokens.bin`、そのまま | MIT | `37523a2703eb1fdf9e2a78c0df34314a39cfb3d0cb737aea8c9075fb6317c402` |
| `ccm-assets/ccm/selected_tags.csv` | wd-convnext-tagger-v3（SmilingWolf、https://huggingface.co/SmilingWolf/wd-convnext-tagger-v3 ）の `selected_tags.csv`、そのまま | Apache-2.0 | `298633d94d0031d2081c0893f29c82eab7f0df00b08483ba8f29d1e979441217` |
| `ccm-assets/ccm/trial-page.gray` | ComiColorMate（https://github.com/zufall-upon/ComiColorMate ）の作例 `docs/flower-shop-page.png`（作者が AI で生成）を 720×1080 のグレーにしたもの。先頭に幅・高さ（u32 LE）、そのあとに画素 | MIT | `95d005176237da475356313a10d61363d77ee04e98bc74078f1a26220dcadd8d` |

ライセンスの全文は `app/src/main/assets/ccm_licenses.txt` にあります。

## リポジトリに入っていないもの

大きいモデル（`*.onnx`、`*.tfl`）はアプリが初めて使うときに
https://github.com/zufall-upon/ComittoNxX-CCMver-models のリリースからダウンロードします（`CcmModels.java`）。
手で入れて試す APK（`assemble*`）を作るのにモデルは要りません。
