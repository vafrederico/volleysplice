#include <stdint.h>
#include "ServingSideBridge.h"
#include "SideSwitchBridge.h"
#include "VideoPreprocessingBridge.h"
#ifdef __cplusplus
extern "C" {
#endif
// Legacy OpenCV primitive boundary kept intact for backwards compatibility and parity tests.
int vc_filters(const uint8_t *rgba, const uint8_t *previous, int width, int height,
               uint8_t *gray, uint8_t *hsv, uint8_t *edges,
               float *laplacian, float *gradientX, float *gradientY, float *flow,
               double *shift);

// Reusable native workspace for fused OpenCV filtering + 73-channel visual reductions.
void *vc_visual_workspace_create(int width, int height);
void vc_visual_workspace_destroy(void *ws);
void vc_visual_workspace_reset(void *ws);
int vc_visual_extract(void *ws, const uint8_t *rgba, int width, int height,
                      uint8_t *outGrayOrNull, float *outFeatures73);
int vc_visual_extract_pair(void *ws, const uint8_t *prevGrayOrNull, const uint8_t *rgba,
                           int width, int height, uint8_t *outGrayOrNull,
                           float *outFeatures73);
#ifdef __cplusplus
}
#endif
