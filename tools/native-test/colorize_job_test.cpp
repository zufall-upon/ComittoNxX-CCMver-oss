#include <assert.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <thread>
#include <atomic>
#include <unistd.h>
#include <malloc.h>
#include <sys/types.h>
#include "Image.h"
#define _IMAGE_H_ONCE
LONG **gLinesPtr[MAX_BUFFER_INDEX];
LONG **gSclLinesPtr[MAX_BUFFER_INDEX];
int gCancel[MAX_BUFFER_INDEX];
IMAGEDATA *gImageData[MAX_BUFFER_INDEX];
BUFFMNG *gBuffMng[MAX_BUFFER_INDEX];
long gBuffNum[MAX_BUFFER_INDEX];
bool gIsInit[MAX_BUFFER_INDEX];
long gTotalPages[MAX_BUFFER_INDEX];
#include "extracted.inc"
#define Image_h_included
#include "colorize_noheader.inc"

static const int W = 300, H = 400, PAGES = 5, BUFS = 40;
static std::atomic<int> gFakeDelayMs{0};
static int FakeColorize(unsigned char *px, int w, int h, int stride, const int *cancel, int tag) {
	for (int i = 0; i < gFakeDelayMs; i += 5) { if (*cancel) return CCM_RESULT_CANCELED; usleep(5000); }
	for (int y = 0; y < h; y++) for (int x = 0; x < w; x++) ((LONG*)(px + (size_t)y*stride))[x] = 0x11223344;
	return CCM_RESULT_MODEL;
}
static int FakeCancel(int tag) { return 0; }

static void Init(int index) {
	gTotalPages[index] = PAGES;
	gImageData[index] = (IMAGEDATA*)calloc(PAGES, sizeof(IMAGEDATA));
	gBuffNum[index] = BUFS;
	gBuffMng[index] = (BUFFMNG*)calloc(BUFS, sizeof(BUFFMNG));
	for (int i = 0; i < BUFS; i++) { gBuffMng[index][i].Buff = (LONG*)calloc(BLOCKSIZE, sizeof(LONG)); gBuffMng[index][i].Page = -1; }
	gIsInit[index] = true;
}
static void Term(int index) {
	gIsInit[index] = false;
	for (int i = 0; i < BUFS; i++) free(gBuffMng[index][i].Buff);
	free(gBuffMng[index]); gBuffMng[index] = nullptr;
	free(gImageData[index]); gImageData[index] = nullptr;
}
// ImageScale と同じ: 世代を進めて空きブロックにページを置き、gray 値で埋める
static void Scale(int index, int page, int half, LONG fill) {
	IMAGEDATA *p = &gImageData[index][page];
	p->SclFlag[half] = 0; p->SclGen[half]++;
	ReleaseBuff(index, page, 1, half);
	int linesize = W + HOKAN_DOTS, perblock = BLOCKSIZE / linesize, need = (H + perblock - 1) / perblock, got = 0;
	for (int i = 0; i < BUFS && got < need; i++) if (gBuffMng[index][i].Page == -1) {
		gBuffMng[index][i].Page = page; gBuffMng[index][i].Type = 1; gBuffMng[index][i].Half = half;
		for (int k = 0; k < BLOCKSIZE; k++) gBuffMng[index][i].Buff[k] = fill;
		got++;
	}
	assert(got == need);
	p->SclWidth[half] = W; p->SclHeight[half] = H; p->SclFlag[half] = 1; p->SclGen[half]++;
}
static LONG Pixel(int index, int page, int half) {
	LONG **l = CollectSclLines(index, page, half, W, H); assert(l); LONG v = l[H/2][W/2]; free(l); return v;
}
int main() {
	pthread_once(&gCcmOnce, CcmLoad);
	gCcmColorize2 = FakeColorize; gCcmCancel = FakeCancel;
	int ix = 1;
	Init(ix);
	// 1. 普通に書き戻す
	Scale(ix, 2, 0, 0x808080);
	assert(ImageColorizeBegin(ix, 2, 0) == 0);
	assert(ImageColorizeRun(ix) == CCM_RESULT_MODEL);
	assert(ImageColorizeEnd(ix, 1) == 0);
	assert(Pixel(ix, 2, 0) == 0x11223344);
	puts("1 ok: 書き戻した");
	// 2. 着色中にページが解放され、同じページが同じ大きさで作り直された → 捨てる
	Scale(ix, 2, 0, 0x808080);
	assert(ImageColorizeBegin(ix, 2, 0) == 0);
	assert(ImageColorizeRun(ix) == CCM_RESULT_MODEL);
	ReleaseBuff(ix, 2, -1, -1);		// ImageFree（memFreeCache）
	Scale(ix, 2, 0, 0x555555);
	assert(ImageColorizeEnd(ix, 1) == 1);
	assert(Pixel(ix, 2, 0) == 0x555555);
	puts("2 ok: 解放→作り直しは書き戻さない");
	// 3. 拡大縮小を全部捨てた（設定変更）→ 捨てる。ブロックは別ページが使う
	Scale(ix, 2, 0, 0x808080);
	assert(ImageColorizeBegin(ix, 2, 0) == 0);
	ReleaseBuff(ix, -1, 1, -1);		// ImageScaleFree(-1,-1)
	Scale(ix, 3, 0, 0x333333);		// 空いたブロックを別ページが使う
	assert(ImageColorizeRun(ix) == CCM_RESULT_MODEL);
	assert(ImageColorizeEnd(ix, 1) == 1);
	assert(Pixel(ix, 3, 0) == 0x333333);
	puts("3 ok: 全部捨てた後・別ページのブロックに書かない");
	// 4. 片方の half だけ作り直し → その half の結果だけ捨てる
	Scale(ix, 4, 1, 0x808080); Scale(ix, 4, 2, 0x808080);
	assert(ImageColorizeBegin(ix, 4, 1) == 0);
	Scale(ix, 4, 2, 0x444444);
	assert(ImageColorizeRun(ix) == CCM_RESULT_MODEL);
	assert(ImageColorizeEnd(ix, 1) == 0);
	assert(Pixel(ix, 4, 1) == 0x11223344 && Pixel(ix, 4, 2) == 0x444444);
	puts("4 ok: 別の half の作り直しは関係ない");
	// 5. Begin 中は次の Begin は待たせる（本を閉じて同じ index を使う場合）
	Scale(ix, 1, 0, 0x808080);
	assert(ImageColorizeBegin(ix, 1, 0) == 0);
	assert(ImageColorizeBegin(ix, 1, 0) == 3);
	assert(ImageColorizeEnd(ix, 0) == 1);
	assert(Pixel(ix, 1, 0) == 0x808080);
	assert(ImageColorizeBegin(ix, 1, 0) == 0);
	assert(ImageColorizeEnd(ix, 0) == 1);
	puts("5 ok: Begin〜End は1つだけ、write=0 は触らない");
	// 6. 別スレッドで Run 中に本を閉じて（解放）、また開く → Run は落ちず、End は書かない
	Scale(ix, 0, 0, 0x808080);
	assert(ImageColorizeBegin(ix, 0, 0) == 0);
	gFakeDelayMs = 200;
	std::atomic<int> r{-99};
	std::thread t([&]{ r = ImageColorizeRun(ix); });
	usleep(50000);
	Term(ix);
	Init(ix);
	assert(ImageColorizeBegin(ix, 0, 0) == 3);	// 前の Run がまだ
	Scale(ix, 0, 0, 0x777777);
	t.join();
	assert(r == CCM_RESULT_MODEL);
	assert(ImageColorizeEnd(ix, 0) == 1);		// Java は mCloseFlag なので write=0
	assert(Pixel(ix, 0, 0) == 0x777777);
	puts("6 ok: Run 中に閉じても落ちない");
	// 7. Run 中に止める（めくった先を先に塗る）
	Scale(ix, 0, 0, 0x808080);
	assert(ImageColorizeBegin(ix, 0, 0) == 0);
	std::thread t2([&]{ r = ImageColorizeRun(ix); });
	usleep(30000);
	ImageColorizeRunCancel(ix);
	t2.join();
	assert(r == ERROR_CODE_USER_CANCELED);
	assert(ImageColorizeEnd(ix, 0) == 1);
	assert(Pixel(ix, 0, 0) == 0x808080);
	puts("7 ok: 止められる");
	// 8. Run 中にめくり（別スレッドで拡大縮小・解放を何度も）→ 落ちない・壊さない
	gFakeDelayMs = 100;
	Scale(ix, 0, 0, 0x808080);
	assert(ImageColorizeBegin(ix, 0, 0) == 0);
	std::thread t3([&]{ r = ImageColorizeRun(ix); });
	for (int k = 0; k < 20; k++) { Scale(ix, k % PAGES, 0, 0x100000 + k); ReleaseBuff(ix, (k + 1) % PAGES, -1, -1); usleep(5000); }
	t3.join();
	int e = ImageColorizeEnd(ix, 1);
	printf("8 ok: End=%d (ページ0は作り直された: 1 のはず)\n", e);
	assert(e == 1);
	Term(ix);
	puts("all ok");
}
int ScaleMemAlloc(int, int, int) { return -1; }
int RefreshSclLinesPtr(int, int, int, int, int, int) { return -1; }
