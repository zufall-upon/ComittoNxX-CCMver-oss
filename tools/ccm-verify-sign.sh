#!/bin/sh
# 配布する APK が固定の鍵（v0.4.1〜）で署名されているかを確かめる。違えば 1 で終わる。
# 使い方: tools/ccm-verify-sign.sh <APK>   （apksigner は ANDROID_HOME の build-tools から）
EXPECTED=62e9bd259de2d0d03f73de51d4ae523802bca732ee58a473e2737d6172fc039b
APK="$1"
SDK="${ANDROID_HOME:-${ANDROID_SDK_ROOT:-/opt/android-sdk}}"
SIGNER=$(ls -d "$SDK"/build-tools/*/apksigner 2>/dev/null | sort | tail -1)
[ -n "$SIGNER" ] || { echo "apksigner が見つかりません"; exit 2; }
GOT=$("$SIGNER" verify --print-certs "$APK" 2>/dev/null | sed -n 's/^Signer #1 certificate SHA-256 digest: //p')
if [ "$GOT" = "$EXPECTED" ]; then echo "OK 固定の鍵で署名済み: $APK"; exit 0; fi
echo "NG 署名が違います（$GOT）: $APK"; exit 1
