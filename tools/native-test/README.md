# 着色の3段（Begin/Run/End）のPC上の試験（v0.4.1-wait）
ImageColorize.cpp と ImageCommon.cpp の ReleaseBuff/BumpSclGen を PC でコンパイルし、偽の着色関数で
「着色中にページが解放・作り直し・本を閉じても、壊れたバッファに書かない／落ちない」を確かめる。
```
SRC=app/src/main/jni/comitton; JNI=$JAVA_HOME/include; cd tools/native-test
python3 -c "s=open('../../$SRC/ImageCommon.cpp').read();g=lambda n:s[s.index(n):s.index('\n}\n',s.index(n))+3];open('extracted.inc','w').write(g('int ReleaseBuff(int index, int page, int type, int half)')+'\n'+g('void BumpSclGen(int index, int page, int half)'))"
sed 's/^#include "Image.h"//' ../../$SRC/ImageColorize.cpp > colorize_noheader.inc
g++ -std=c++17 -g -fsanitize=address,undefined -I stub -I $JNI -I $JNI/linux -I ../../$SRC colorize_job_test.cpp -o t -lpthread && ./t
```
