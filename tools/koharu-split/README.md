# 擬音（Koharu 768）を前半LiteRT（GPU）・後半ONNXに分ける（v0.4.1 試用版10）

元: koharu-layout-768-int8.onnx（アプリのCPU版と同じ重み）。

1. gpu-check/dequant_dynamic.py で INT8 の MatMulInteger を FP32 に戻す → onnxsim（deqs.onnx）。
2. 前半/後半に切る（onnx.utils.extract_model）。境目は
   /backbone/backbone.0/projector/stages.0/stages.0.1/Transpose_1_output_0（[1,256,64,64]）。
   前半 enc.onnx（入力 input [1,3,768,768]）、後半 dec.onnx（dets・labels）。後半は GridSample・TopK・6次元があり CPU のまま。
3. fix5.py: 窓分けの5次元 Transpose（perm 0,2,1,3,4）を4次元の Reshape+Transpose に書き換える（GPU は4次元まで）。onnxsim。
4. lnfix.py: LayerNorm の入力の最大（平均を引いた値）を見本ページで測り、64 を超えるものは 1/k（2の累乗）を掛けて
   epsilon を 1/k² にする（FP16 で (x-mean)² が 65504 を超えないように。投影部の Conv 出力が約460）。FP32 では答えは変わらない。
5. onnx2tf 2.6.9 -n -kat input（入力 NCHW のまま、出力は NHWC [1,64,64,256]）→ fp16w.py で重みを FP16＋DEQUANTIZE（52.5MB）
   → koharu-768-enc.tfl。
6. 後半は f16w_onnx.py で重みを FP16（読み込み時に FP32 に戻す）、入力名を features に → koharu-768-dec.onnx（19MB）。
   動的INT8にすると検出が1〜2個減ったので使わない（per-channel は ORT で動かない）。
7. cmp.py で比べる（3枚×左右反転）: FP32版との一致 85/86、元のINT8との一致 85/88（FP32版とINT8の差と同じ）。

アプリ側: ccm-motion-ort の KoharuSplit（前半の NHWC を NCHW に並べ替えて後半へ）、ccm-core motion の gpu_trial_letters
（GPU と LiteRT CPU の前半の特徴の差 ≤5%、CPU の INT8 より 2割以上速いときだけ使う）。
