#include <stdint.h>
#ifndef __clang__
#define _Nonnull
#define _Nullable
#endif
/// Handheld merge of Bayer frames before demosaicing: every sensor sample lands where it belongs on a finer grid,
/// so small hand movements bring real detail and colour needs no guessing.
typedef struct {
    const uint16_t * _Nonnull raw;      // whole sensor
    int width, height, stride;          // stride in samples
    int red;                            // where red sits in the 2x2 cell: x + 2 * y
    float black[4];                     // by place in the cell
    float gain[4];                      // to white balanced 0...1, by place in the cell
} FuseFrame;
typedef struct { int x, y, w, h; } FuseWindow;                  // half size cells
typedef struct { float a, b, c, d, e, f; } FuseMap;             // base to frame, sensor pixels from the window centre
/// Cells of the window as RGB, 3 x w x h.
void FuseCells(const FuseFrame * _Nonnull f, FuseWindow win, float * _Nonnull rgb);
/// Noise variance = slope * signal + floor, for white balanced green.
void FuseNoise(const FuseFrame * _Nonnull f, FuseWindow win, float * _Nonnull slope, float * _Nonnull floor);
/// How well the frame agrees with the base, w x h, 0...1.
void FuseTrust(const float * _Nonnull base, const float * _Nonnull frame, FuseMap map, int w, int h, float slope, float floor, float * _Nonnull trust);
/// Shape of the gathering kernel per cell: inverse covariance xx, xy, yy.
void FuseKernels(const float * _Nonnull base, int w, int h, float slope, float floor, int frames, float * _Nonnull kernels);
/// Rows of the result: linear RGB, `scale` output pixels per sensor pixel, centred on the window. `trust[i]` may be NULL.
void FuseRows(const FuseFrame * _Nonnull frames, const FuseMap * _Nonnull maps, const float * _Nullable const * _Nonnull trust, const float * _Nonnull weight, int count,
              FuseWindow win, const float * _Nonnull kernels, const float * _Nonnull cells, float scale, int width, int height, int from, int to, float * _Nonnull out);
/// Takes colour noise out, keeps the brightness.
void FuseColour(float * _Nonnull rgb, int w, int h, int radius, float slope, float floor);
/// Undoes the softness of gathering where there is structure. Noise figures are those of the merged picture.
void FuseSharpen(float * _Nonnull rgb, int w, int h, float amount, float slope, float floor);
/// Whole-picture shift between two band-passed pictures by normalised correlation, up to `reach` pixels.
void MatchShift(const float * _Nonnull r, int rw, int rh, const float * _Nonnull f, int fw, int fh, int reach, int * _Nonnull dx, int * _Nonnull dy, float * _Nonnull score);
/// Squared differences of a block (2 * half wide) for shifts -3...3 in both directions. Both pointers are block centres.
void MatchCosts(const float * _Nonnull r, int rw, const float * _Nonnull f, int fw, int half, float * _Nonnull cost);
/// Averages at most 4x4 samples per cell of an 8 bit plane.
void LightReduce(const uint8_t * _Nonnull s, int sw, int sh, int stride, float * _Nonnull out, int w, int h);
/// Correlation of `r` with `f` seen through the map (pixel indices around the centre): 1 = the same picture.
float MatchScore(const float * _Nonnull r, const float * _Nonnull f, int w, int h, FuseMap map);
/// One older viewfinder frame laid over the newest: RGB times trust, then trust. RGBA8 in. Returns the mean trust.
float StackPart(const uint8_t * _Nonnull now, const uint8_t * _Nonnull old, int w, int h, FuseMap map, float * _Nonnull out);
/// Rows of a 4 times larger RGBA8 picture: where trust is low, the plain enlargement of `base` (3 floats a pixel) comes back.
void PlainRows(const float * _Nonnull base, const float * _Nonnull trust, int w, int h, int from, int to, uint8_t * _Nonnull big);
