// ComiColorMate: AI着色
// ImageColorizeCached: 画面サイズに拡大縮小済みのページ（表示中は白黒のまま）を、キャッシュスレッドから
//   その場で着色する。表示用バッファは差し替えないので、着色中も白黒のページはそのまま表示できる。
//   gCancel[index]（ページ送り等で立つ）を見て途中で止まり、止まった場合はページに触らない。
// ImageColorize: 拡大縮小パイプライン内の着色ステージ（旧方式。今は Java から使っていない）。
// libccm_core.so が無い場合は何もしない（元の画像のまま）。
#include <malloc.h>
#include <string.h>
#include <dlfcn.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdio.h>
#ifdef _WIN32
#include <stdio.h>
#else
#include <android/log.h>
#endif

#include "Image.h"

extern LONG			**gLinesPtr[];
extern LONG			**gSclLinesPtr[];
extern int			gCancel[];
extern IMAGEDATA	*gImageData[];
extern BUFFMNG		*gBuffMng[];
extern long			gBuffNum[];
extern bool			gIsInit[];
extern long			gTotalPages[];

typedef int (*CcmColorizeFunc)(unsigned char *px, int w, int h, int stride);
typedef int (*CcmColorize2Func)(unsigned char *px, int w, int h, int stride, const int *cancel, int tag);
typedef int (*CcmCancelFunc)(int tag);
typedef void (*CcmLogFunc)(int prio, const char *msg);
typedef void (*CcmMotionSubmitFunc)(unsigned char *px, int w, int h, int stride, int page, int half);

static CcmColorizeFunc gCcmColorize = nullptr;
static CcmColorize2Func gCcmColorize2 = nullptr;
static CcmCancelFunc gCcmCancel = nullptr;
static CcmLogFunc gCcmLog = nullptr;
static CcmMotionSubmitFunc gCcmMotionSubmit = nullptr;
static pthread_once_t gCcmOnce = PTHREAD_ONCE_INIT;

// ccm-core の結果コード（ccm-core/src/lib.rs と合わせる）
#define CCM_RESULT_MODEL	0
#define CCM_RESULT_DUMMY	1
#define CCM_RESULT_CANCELED	(-2)

static void CcmLoad()
{
	// Java側で System.loadLibrary("ccm_core") 済みなら既存のハンドルが返る
	void *lib = dlopen("libccm_core.so", RTLD_NOW);
	if (lib == nullptr) {
		LOGE("ImageColorize: libccm_core.so not found: %s", dlerror());
		return;
	}
	gCcmColorize = (CcmColorizeFunc)dlsym(lib, "ccm_colorize_rgba");
	gCcmColorize2 = (CcmColorize2Func)dlsym(lib, "ccm_colorize_rgba2");
	gCcmCancel = (CcmCancelFunc)dlsym(lib, "ccm_cancel");
	gCcmLog = (CcmLogFunc)dlsym(lib, "ccm_log");
	gCcmMotionSubmit = (CcmMotionSubmitFunc)dlsym(lib, "ccm_motion_submit");
	if (gCcmColorize == nullptr || gCcmColorize2 == nullptr) {
		LOGE("ImageColorize: ccm_colorize_rgba not found");
	}
}

// logcat (タグ CCM) とアプリ内のログへ
static void CcmLog(int prio, const char *fmt, ...)
{
	char buf[256];
	va_list ap;
	va_start(ap, fmt);
	vsnprintf(buf, sizeof(buf), fmt, ap);
	va_end(ap);
	if (gCcmLog != nullptr) {
		gCcmLog(prio, buf);	// ccm_log が logcat にも書く
	}
#ifndef _WIN32
	else {
		__android_log_write(prio, "CCM", buf);
	}
#endif
}

// ImageCancel から呼ばれる。実行中の推論を止める（ccm-core が読み込まれていなければ何もしない）
void ImageColorizeCancel(int index)
{
	pthread_once(&gCcmOnce, CcmLoad);
	if (gCcmCancel != nullptr && gCcmCancel(index)) {
		CcmLog(3, "native: 推論に中断を通知 index=%d", index);
	}
}

// 拡大縮小済みのページ（page, half）をその場で着色する。
// 戻り値: 0=着色した, 1=仮の着色, 2=カラー/白紙で塗らなかった, 3/4=今は着色できない（あとでやり直す）,
//         ERROR_CODE_USER_CANCELED=中断（ページはそのまま）, その他の負=エラー
// 呼び出し側（Java）は ImageManager の mLock を持っているので、その間バッファは解放されない。
int ImageColorizeCached(int index, int page, int half)
{
	pthread_once(&gCcmOnce, CcmLoad);
	if (gCcmColorize2 == nullptr) {
		return -1;
	}
	if (gCancel[index]) {
		return ERROR_CODE_USER_CANCELED;
	}
	IMAGEDATA *pData = &gImageData[index][page];
	if (pData->SclFlag[half] == 0) {
		return -5;
	}
	int w = pData->SclWidth[half];
	int h = pData->SclHeight[half];
	if (w <= 0 || h <= 0) {
		return -5;
	}
	int linesize = w + HOKAN_DOTS;

	// DrawBitmap と同じ順でバッファを辿り、各ラインの先頭を集める
	LONG **lines = (LONG**)malloc(sizeof(LONG*) * h);
	if (lines == nullptr) {
		return ERROR_CODE_MALLOC_FAILURE;
	}
	int buffindex = -1;
	int buffpos = 0;
	for (int yy = 0 ; yy < h ; yy ++) {
		if (buffindex < 0 || BLOCKSIZE - buffpos < linesize) {
			for (buffindex ++ ; buffindex < gBuffNum[index] ; buffindex ++) {
				if (gBuffMng[index][buffindex].Page == page && gBuffMng[index][buffindex].Type == 1 && gBuffMng[index][buffindex].Half == half) {
					break;
				}
			}
			if (buffindex >= gBuffNum[index]) {
				free(lines);
				CcmLog(5, "native: 着色対象のバッファが見つからない page=%d half=%d line=%d", page, half, yy);
				return ERROR_CODE_CACHE_IS_FULL;
			}
			buffpos = 0;
		}
		lines[yy] = &gBuffMng[index][buffindex].Buff[buffpos + HOKAN_DOTS / 2];
		buffpos += linesize;
	}

	size_t stride = (size_t)w * 4;
	LONG *work = (LONG*)malloc(stride * h);
	if (work == nullptr) {
		free(lines);
		return ERROR_CODE_MALLOC_FAILURE;
	}
	for (int yy = 0 ; yy < h ; yy ++) {
		memcpy(&work[(size_t)yy * w], lines[yy], stride);
	}

	// 動き（軽量アニメ）の解析用に、塗る前の白黒ページを渡しておく（すぐ戻る。解析は ccm-core の別スレッド）
	if (gCcmMotionSubmit != nullptr) {
		gCcmMotionSubmit((unsigned char*)work, w, h, (int)stride, page, half);
	}

	int r = gCcmColorize2((unsigned char*)work, w, h, (int)stride, &gCancel[index], index);
	if (r == CCM_RESULT_CANCELED || gCancel[index]) {
		free(work);
		free(lines);
		return ERROR_CODE_USER_CANCELED;
	}
	if ((r == CCM_RESULT_MODEL || r == CCM_RESULT_DUMMY) && pData->SclFlag[half] != 0) {
		for (int yy = 0 ; yy < h ; yy ++) {
			LONG *buffptr = lines[yy];
			memcpy(buffptr, &work[(size_t)yy * w], stride);
			// 補完用の余裕
			buffptr[-2] = buffptr[0];
			buffptr[-1] = buffptr[0];
			buffptr[w + 0] = buffptr[w - 1];
			buffptr[w + 1] = buffptr[w - 1];
		}
	}
	free(work);
	free(lines);
	return r;
}

// ---------------------------------------------------------------- 3段の着色（v0.4.1）
// Begin（mLock あり）: ページを作業用に写す。Run（mLock なし）: 作業用を着色する。End（mLock あり）: 
// ページがその間に作り直し・解放されていなければ（SclGen が同じ）書き戻す。
// Run はページ送りの gCancel では止まらない（止めるのは ImageColorizeRunCancel だけ）。

#define CCM_RUN_TAG_BASE	1000

typedef struct {
	LONG	*work;
	int		w, h;
	int		page, half;
	int		gen;
	int		result;
} CCMJOB;

static CCMJOB	gCcmJob[MAX_BUFFER_INDEX];
static int		gCcmRunCancel[MAX_BUFFER_INDEX];
// Begin から End まで（本を閉じて同じ index が次の本に使われても、走っている Run の作業用を消さない）
static volatile int	gCcmRunActive[MAX_BUFFER_INDEX];

// page/half の拡大縮小済みバッファの各ラインの先頭（DrawBitmap と同じ順）。見つからなければ nullptr
static LONG **CollectSclLines(int index, int page, int half, int w, int h)
{
	int linesize = w + HOKAN_DOTS;
	LONG **lines = (LONG**)malloc(sizeof(LONG*) * h);
	if (lines == nullptr) {
		return nullptr;
	}
	int buffindex = -1;
	int buffpos = 0;
	for (int yy = 0 ; yy < h ; yy ++) {
		if (buffindex < 0 || BLOCKSIZE - buffpos < linesize) {
			for (buffindex ++ ; buffindex < gBuffNum[index] ; buffindex ++) {
				if (gBuffMng[index][buffindex].Page == page && gBuffMng[index][buffindex].Type == 1 && gBuffMng[index][buffindex].Half == half) {
					break;
				}
			}
			if (buffindex >= gBuffNum[index]) {
				free(lines);
				return nullptr;
			}
			buffpos = 0;
		}
		lines[yy] = &gBuffMng[index][buffindex].Buff[buffpos + HOKAN_DOTS / 2];
		buffpos += linesize;
	}
	return lines;
}

static void CcmJobFree(int index)
{
	if (gCcmJob[index].work != nullptr) {
		free(gCcmJob[index].work);
	}
	gCcmJob[index].work = nullptr;
}

// 戻り値: 0=準備できた（Run を呼ぶ）, 負=エラー（ImageColorizeCached と同じ意味）
int ImageColorizeBegin(int index, int page, int half)
{
	pthread_once(&gCcmOnce, CcmLoad);
	if (gCcmRunActive[index]) {
		return 3;	// RESULT_BUSY: 前の本の Run がまだ終わっていない
	}
	CcmJobFree(index);
	if (gCcmColorize2 == nullptr) {
		return -1;
	}
	IMAGEDATA *pData = &gImageData[index][page];
	if (pData->SclFlag[half] == 0) {
		return -5;
	}
	int w = pData->SclWidth[half];
	int h = pData->SclHeight[half];
	if (w <= 0 || h <= 0) {
		return -5;
	}
	LONG **lines = CollectSclLines(index, page, half, w, h);
	if (lines == nullptr) {
		CcmLog(5, "native: 着色対象のバッファが見つからない page=%d half=%d", page, half);
		return ERROR_CODE_CACHE_IS_FULL;
	}
	size_t stride = (size_t)w * 4;
	LONG *work = (LONG*)malloc(stride * h);
	if (work == nullptr) {
		free(lines);
		return ERROR_CODE_MALLOC_FAILURE;
	}
	for (int yy = 0 ; yy < h ; yy ++) {
		memcpy(&work[(size_t)yy * w], lines[yy], stride);
	}
	free(lines);
	gCcmJob[index].work = work;
	gCcmJob[index].w = w;
	gCcmJob[index].h = h;
	gCcmJob[index].page = page;
	gCcmJob[index].half = half;
	gCcmJob[index].gen = pData->SclGen[half];
	gCcmJob[index].result = -1;
	gCcmRunCancel[index] = 0;
	gCcmRunActive[index] = 1;	// End まで（Java は Begin が 0 なら必ず End を呼ぶ）
	return 0;
}

// 戻り値: ccm-core の結果（0=着色, 1=仮の着色, 2=塗らない, 3/4=今はできない）, ERROR_CODE_USER_CANCELED=止めた
int ImageColorizeRun(int index)
{
	CCMJOB *job = &gCcmJob[index];
	if (job->work == nullptr) {
		return -1;
	}
	int w = job->w;
	int h = job->h;
	int stride = w * 4;
	// 動きの解析用に、塗る前の白黒ページを渡す（すぐ戻る）
	if (gCcmMotionSubmit != nullptr) {
		gCcmMotionSubmit((unsigned char*)job->work, w, h, stride, job->page, job->half);
	}
	int r = gCcmColorize2((unsigned char*)job->work, w, h, stride, &gCcmRunCancel[index], index + CCM_RUN_TAG_BASE);
	if (r == CCM_RESULT_CANCELED || gCcmRunCancel[index]) {
		r = ERROR_CODE_USER_CANCELED;
	}
	job->result = r;
	return r;
}

// write=1 なら書き戻す。戻り値: 0=書き戻した, 1=書き戻さなかった（ページが作り直し・解放された、または write=0）
int ImageColorizeEnd(int index, int write)
{
	CCMJOB *job = &gCcmJob[index];
	int ret = 1;
	if (write && job->work != nullptr && gIsInit[index] && gImageData[index] != nullptr
			&& job->page >= 0 && job->page < gTotalPages[index]) {
		IMAGEDATA *pData = &gImageData[index][job->page];
		int half = job->half;
		int w = job->w;
		int h = job->h;
		if (pData->SclFlag[half] != 0 && pData->SclGen[half] == job->gen
				&& pData->SclWidth[half] == w && pData->SclHeight[half] == h) {
			LONG **lines = CollectSclLines(index, job->page, half, w, h);
			if (lines != nullptr) {
				size_t stride = (size_t)w * 4;
				for (int yy = 0 ; yy < h ; yy ++) {
					LONG *buffptr = lines[yy];
					memcpy(buffptr, &job->work[(size_t)yy * w], stride);
					// 補完用の余裕
					buffptr[-2] = buffptr[0];
					buffptr[-1] = buffptr[0];
					buffptr[w + 0] = buffptr[w - 1];
					buffptr[w + 1] = buffptr[w - 1];
				}
				free(lines);
				ret = 0;
			}
		}
		if (ret != 0) {
			CcmLog(3, "native: 着色の間にページが作り直されたので書き戻さない page=%d half=%d", job->page, half);
		}
	}
	CcmJobFree(index);
	gCcmRunActive[index] = 0;
	return ret;
}

// Run を止める（設定変更・本を閉じる・表示中のページを先に塗りたいとき）。どのスレッドからでもよい
void ImageColorizeRunCancel(int index)
{
	pthread_once(&gCcmOnce, CcmLoad);
	gCcmRunCancel[index] = 1;
	if (gCcmCancel != nullptr && gCcmCancel(index + CCM_RUN_TAG_BASE)) {
		CcmLog(3, "native: 裏の着色に中断を通知 index=%d", index);
	}
}

// 着色
// 戻り値: 0=成功, 負=エラー（ImageGray と同じ扱い）
int ImageColorize(int index, int Page, int Half, int Count, int OrgWidth, int OrgHeight)
{
	pthread_once(&gCcmOnce, CcmLoad);

	int linesize = OrgWidth + HOKAN_DOTS;

	//  サイズ変更画像待避用領域確保
	if (ScaleMemAlloc(index, linesize, OrgHeight) < 0) {
		return -6;
	}
	// データの格納先ポインタリストを更新
	if (RefreshSclLinesPtr(index, Page, Half, Count, OrgHeight, linesize) < 0) {
		return -7;
	}

	// 連続したRGBAバッファへ詰め替える（LONG は R が最下位バイト = メモリ上 R,G,B,A）
	size_t stride = (size_t)OrgWidth * 4;
	LONG *work = (LONG*)malloc(stride * OrgHeight);
	if (work == nullptr) {
		return -6;
	}
	for (int yy = 0 ; yy < OrgHeight ; yy ++) {
		LONG *orgbuff = gLinesPtr[index][yy + HOKAN_DOTS / 2];
		memcpy(&work[(size_t)yy * OrgWidth], &orgbuff[HOKAN_DOTS / 2], stride);
	}

	if (gCcmColorize != nullptr && !gCancel[index]) {
		int r = gCcmColorize((unsigned char*)work, OrgWidth, OrgHeight, (int)stride);
		LOGD("ImageColorize: page=%d %dx%d result=%d", Page, OrgWidth, OrgHeight, r);
	}

	for (int yy = 0 ; yy < OrgHeight ; yy ++) {
		if (gCancel[index]) {
			free(work);
			return ERROR_CODE_USER_CANCELED;
		}
		LONG *buffptr = gSclLinesPtr[index][yy];
		memcpy(buffptr, &work[(size_t)yy * OrgWidth], stride);
		// 補完用の余裕
		buffptr[-2] = buffptr[0];
		buffptr[-1] = buffptr[0];
		buffptr[OrgWidth + 0] = buffptr[OrgWidth - 1];
		buffptr[OrgWidth + 1] = buffptr[OrgWidth - 1];
	}
	free(work);
	return 0;
}
