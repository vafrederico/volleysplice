#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
// Direct NV12 conversion: no full-resolution RGB allocation. Geometry is in
// displayed coordinates; source clean aperture is applied before rotation.
int vc_nv12_area(const uint8_t *y, int yStride, const uint8_t *uv, int uvStride,
                 int sourceLeft, int sourceTop, int sourceWidth, int sourceHeight,
                 int rotation, int matrix, int fullRange, const double *roi,
                 int outputWidth, int outputHeight, uint8_t *rgba);
int vc_nv12_area_gray(const uint8_t *y, int yStride, const uint8_t *uv, int uvStride,
                      int sourceLeft, int sourceTop, int sourceWidth, int sourceHeight,
                      int rotation, int matrix, int fullRange, const double *roi,
                      int outputWidth, int outputHeight, uint8_t *gray);
int vc_nv12_area_bgr(const uint8_t *y, int yStride, const uint8_t *uv, int uvStride,
                     int sourceLeft, int sourceTop, int sourceWidth, int sourceHeight,
                     int rotation, int matrix, int fullRange, const double *roi,
                     int outputWidth, int outputHeight, uint8_t *bgr);
int vc_nv12_letterbox(const uint8_t *y, int yStride, const uint8_t *uv, int uvStride,
                      int sourceLeft, int sourceTop, int sourceWidth, int sourceHeight,
                      int rotation, int matrix, int fullRange, const int *geometry,
                      int size, float *rgb);
int vc_nv12_neural_prepare(const uint8_t *y, int yStride, const uint8_t *uv, int uvStride,
                           int sourceLeft, int sourceTop, int sourceWidth, int sourceHeight,
                           int rotation, int matrix, int fullRange, const int *geometry,
                           int size, float *outCHW, float *outQuality6);
int vc_player_crop(const uint8_t *y, int ys, const uint8_t *uv, int uvs,
                   int left, int top, int w, int h, int rotation, int matrix, int full,
                   uint8_t *bgr224x96);
void vc_player_pack(const uint8_t *current, const uint8_t *previous, float *chw);
int vc_player_patch(const uint8_t *image, int left, int top, int right, int bottom, uint8_t *bgr16x32);
int vc_ball_crop(const uint8_t *y, int ys, const uint8_t *uv, int uvs,
                 int left, int top, int w, int h, int matrix, int full, uint8_t *bgr512x288);
void vc_ball_bgr(const uint8_t *y, const uint8_t *uv, int matrix, int full, uint8_t *out);
void vc_ball_pack(const uint8_t *previous, const uint8_t *current, const uint8_t *next, float *features);
#ifdef __cplusplus
}
#endif
