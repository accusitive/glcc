/* glhost.c — runs the prism examples on a real OpenGL context.
 *
 * Each example executable loads the example's .sbc modules, generates
 * GL-flavored SPIR-V in-process with the vendored shokado library
 * (environment "opengl4.5"), compiles the stages with
 * ARB_gl_spirv, feeds geometry/uniforms/textures from the scene table
 * below (located through GL reflection), renders offscreen to an FBO,
 * and writes a PPM plus an ASCII preview.
 *
 * Headless by design (EGL surfaceless first, default display second);
 * under WSL2 set LIBGL_ALWAYS_SOFTWARE=1 if Mesa cannot open /dev/dri.
 * Build one executable per scene with -DSCENE_NAME=\"<name>\".
 */

#define _POSIX_C_SOURCE 200809L

#include <EGL/egl.h>
#include <EGL/eglext.h>
#define GL_GLEXT_PROTOTYPES
#include <GL/gl.h>
#include <GL/glext.h>

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include <X11/Xatom.h>
#include <X11/Xlib.h>
#include <X11/Xutil.h>
#include <X11/keysym.h>

#include "skd_common.h"
#include "skd_const.h"
#include "skd_context.h"
#include "skd_gen.h"
#include "skd_ir.h"
#include "skd_ir_image.h"
#include "skd_stream.h"
#include "skd_system.h"
#include "skd_type.h"

#ifndef SCENE_NAME
#define SCENE_NAME "tri"
#endif

static void die(const char* what) {
	fprintf(stderr, "glhost: %s\n", what);
	exit(1);
}

/* Seconds since window-mode start; 0 in headless one-shot mode,
 * which keeps every scene's still image deterministic. */
static float g_time = 0.0f;

static int glhost_debug(void) {
	return getenv("GLHOST_DEBUG") != NULL;
}

/* ---- shokado host glue ---- */

static void* h_alloc(void* udata, SKDLength size, SKDLength alignment) {
	(void)udata;
	alignment = SKD_MAX(alignment, sizeof(void*));
	const SKDLength extra = alignment + sizeof(void*);
	unsigned char* const raw = size > SKD_LENGTH_MAX - extra
		? SKD_NULLPTR
		: (unsigned char*)malloc(size + extra);
	if (!raw) {
		return SKD_NULLPTR;
	}
	unsigned char* const start = raw + sizeof(void*);
	void** const data = (void**)SKD_ALIGN((SKDAddress)start, alignment);
	data[-1] = raw;
	return data;
}

static void* h_realloc(void* udata, void* data, SKDLength old_size,
                       SKDLength new_size, SKDLength alignment) {
	(void)udata;
	void* const fresh = h_alloc(udata, new_size, alignment);
	if (!fresh) {
		return SKD_NULLPTR;
	}
	memcpy(fresh, data, SKD_MIN(old_size, new_size));
	free(((void**)data)[-1]);
	return fresh;
}

static void h_free(void* udata, void* data, SKDLength size, SKDLength alignment) {
	(void)udata;
	(void)size;
	(void)alignment;
	free(((void**)data)[-1]);
}

static SKDUint64 h_now(void* udata) {
	(void)udata;
	struct timespec time;
	clock_gettime(CLOCK_MONOTONIC, &time);
	return (SKDUint64)time.tv_sec * 1000000000u + (SKDUint64)time.tv_nsec;
}

static SKDBool h_fill(void* udata, void* data, SKDLength size) {
	(void)udata;
	FILE* const file = fopen("/dev/urandom", "rb");
	const SKDBool read = file && fread(data, 1, size, file) == size;
	if (file) {
		fclose(file);
	}
	return read;
}

static void h_display(void* udata, const SKDDiagnostic* diagnostic) {
	(void)udata;
	fprintf(stderr, "glhost: shokado: %.*s\n",
	        (int)skd_string_length(diagnostic->message),
	        (const char*)skd_slice_data(diagnostic->message));
}

typedef struct Host {
	SKDContext ctx;
	SKDSystem system;
	SKDAllocator allocator;
	SKDRandom random;
	SKDClock clock;
	SKDReporter reporter;
} Host;

/* ---- matrices (column-major) ---- */

typedef float Mat4[16];

static void mat_identity(Mat4 m) {
	memset(m, 0, sizeof(Mat4));
	m[0] = m[5] = m[10] = m[15] = 1.0f;
}

static void mat_mul(Mat4 out, const Mat4 a, const Mat4 b) {
	Mat4 r;
	for (int c = 0; c < 4; c++) {
		for (int row = 0; row < 4; row++) {
			float s = 0.0f;
			for (int k = 0; k < 4; k++) {
				s += a[k * 4 + row] * b[c * 4 + k];
			}
			r[c * 4 + row] = s;
		}
	}
	memcpy(out, r, sizeof r);
}

static void mat_translate(Mat4 m, float x, float y, float z) {
	mat_identity(m);
	m[12] = x;
	m[13] = y;
	m[14] = z;
}

static void mat_rot_x(Mat4 m, float a) {
	mat_identity(m);
	const float c = cosf(a), s = sinf(a);
	m[5] = c; m[6] = s; m[9] = -s; m[10] = c;
}

static void mat_rot_y(Mat4 m, float a) {
	mat_identity(m);
	const float c = cosf(a), s = sinf(a);
	m[0] = c; m[2] = -s; m[8] = s; m[10] = c;
}

static void mat_perspective(Mat4 m, float fovy, float aspect, float nearv, float farv) {
	memset(m, 0, sizeof(Mat4));
	const float f = 1.0f / tanf(fovy * 0.5f);
	m[0] = f / aspect;
	m[5] = f;
	m[10] = (farv + nearv) / (nearv - farv);
	m[11] = -1.0f;
	m[14] = (2.0f * farv * nearv) / (nearv - farv);
}

static void model_rot(Mat4 out, float rot_y, float rot_x) {
	Mat4 ry, rx, tmp;
	mat_rot_y(ry, rot_y);
	mat_rot_x(rx, rot_x);
	mat_mul(tmp, ry, rx);
	memcpy(out, tmp, sizeof tmp);
}

static void scene_mvp(Mat4 out, float rot_y, float rot_x, float dist) {
	Mat4 model, view, proj, tmp;
	model_rot(model, rot_y, rot_x);
	mat_translate(view, 0.0f, 0.0f, -dist);
	mat_perspective(proj, 1.0f, 4.0f / 3.0f, 0.1f, 100.0f);
	mat_mul(tmp, proj, view);
	mat_mul(out, tmp, model);
}

/* ---- procedural textures ---- */

static float wrap01(float x) {
	return x - floorf(x);
}

static void procedural_texel(const char* name, float u, float v, unsigned char out[4]) {
	const float uu = wrap01(u);
	const float vv = wrap01(v);
	float rgba[4];
	if (strstr(name, "detail")) {
		const int cx = (int)(uu * 16.0f) & 1;
		const int cy = (int)(vv * 16.0f) & 1;
		const float t = (cx ^ cy) ? 0.85f : 0.45f;
		rgba[0] = 0.25f * t + 0.1f;
		rgba[1] = 0.35f * t + 0.15f;
		rgba[2] = 0.55f * t + 0.2f;
		rgba[3] = 1.0f;
	} else if (strstr(name, "tex") && !strstr(name, "texture")) {
		const float dx = uu - 0.5f;
		const float dy = vv - 0.5f;
		const float r = sqrtf(dx * dx + dy * dy);
		const float ring = 0.5f + 0.5f * sinf(r * 40.0f);
		rgba[0] = 0.35f + 0.4f * ring;
		rgba[1] = 0.45f + 0.3f * ring;
		rgba[2] = 0.55f + 0.25f * (1.0f - ring);
		rgba[3] = 1.0f;
	} else {
		const int cx = (int)(uu * 4.0f) & 1;
		const int cy = (int)(vv * 4.0f) & 1;
		if ((cx ^ cy) == 0) {
			rgba[0] = 0.72f; rgba[1] = 0.62f; rgba[2] = 0.5f;
		} else {
			rgba[0] = 0.45f; rgba[1] = 0.42f; rgba[2] = 0.38f;
		}
		rgba[3] = 1.0f;
	}
	for (int i = 0; i < 4; i++) {
		float c = rgba[i] < 0.0f ? 0.0f : rgba[i] > 1.0f ? 1.0f : rgba[i];
		out[i] = (unsigned char)(c * 255.0f);
	}
}

/* ---- scenes ---- */

/* Fill uniform `name` with floats (leaf order); return count written. */
typedef int (*UniformFill)(const char* name, float* out, int max);

typedef struct Scene {
	const char* name;
	const char* vs_stem; /* NULL = fragment-only (host passthrough VS) */
	const char* fs_stem;
	const float* verts;
	int nverts;
	int floats_per_vertex;
	UniformFill fill;
} Scene;

static void set4(float* out, float x, float y, float z, float w) {
	out[0] = x; out[1] = y; out[2] = z; out[3] = w;
}

/* Prism's mul4x4 computes dot(column_i, v) per component — the
 * transpose of a column-major mat4 multiply — so upload transposed:
 * buffer vec4 i holds row i of the intended matrix. */
static void set_mat(float* out, const Mat4 m) {
	for (int c = 0; c < 4; c++) {
		for (int r = 0; r < 4; r++) {
			out[c * 4 + r] = m[r * 4 + c];
		}
	}
}

static int fill_vs(const char* name, float* out, int max) {
	(void)max;
	Mat4 mvp;
	if (strcmp(name, "mvp") == 0) {
		scene_mvp(mvp, 0.25f + g_time * 0.25f, 0.15f, 2.2f);
		set_mat(out, mvp);
		return 16;
	}
	if (strcmp(name, "light_dir") == 0) { set4(out, 0.45f, 0.8f, 0.35f, 0.0f); return 4; }
	if (strcmp(name, "light_color") == 0) { set4(out, 1.0f, 0.95f, 0.85f, 1.0f); return 4; }
	if (strcmp(name, "ambient") == 0) { set4(out, 0.22f, 0.22f, 0.26f, 1.0f); return 4; }
	return 0;
}

static int fill_frag(const char* name, float* out, int max) {
	(void)max;
	if (strcmp(name, "tint") == 0) { set4(out, 0.85f, 0.9f, 1.0f, 1.0f); return 4; }
	if (strcmp(name, "detail_strength") == 0) { out[0] = 0.06f; return 1; }
	return 0;
}

static int fill_rings(const char* name, float* out, int max) {
	(void)max;
	if (strcmp(name, "ring_color") == 0) { set4(out, 1.0f, 0.55f, 0.2f, 1.0f); return 4; }
	if (strcmp(name, "ring_scale") == 0) { out[0] = 9.0f; return 1; }
	return 0;
}

static int fill_tri(const char* name, float* out, int max) {
	(void)max;
	if (strcmp(name, "tint") == 0) { set4(out, 1.05f, 1.0f, 0.95f, 1.0f); return 4; }
	return 0;
}

static int fill_lit(const char* name, float* out, int max) {
	(void)max;
	Mat4 m, model;
	if (strcmp(name, "mvp") == 0) {
		scene_mvp(m, 0.65f + g_time * 0.35f, 0.4f + g_time * 0.13f, 3.6f);
		set_mat(out, m);
		return 16;
	}
	if (strcmp(name, "model") == 0) {
		model_rot(model, 0.65f + g_time * 0.35f, 0.4f + g_time * 0.13f);
		set_mat(out, model);
		return 16;
	}
	if (strcmp(name, "light_dir") == 0) { set4(out, 0.4f, 0.75f, 0.5f, 0.0f); return 4; }
	if (strcmp(name, "light_color") == 0) { set4(out, 1.0f, 0.9f, 0.7f, 1.0f); return 4; }
	if (strcmp(name, "cam_pos") == 0) { set4(out, 0.0f, 0.0f, 3.6f, 1.0f); return 4; }
	if (strcmp(name, "ambient") == 0) { set4(out, 0.25f, 0.23f, 0.2f, 1.0f); return 4; }
	return 0;
}

static int fill_sky(const char* name, float* out, int max) {
	(void)max;
	if (strcmp(name, "zenith") == 0) { set4(out, 0.12f, 0.3f, 0.65f, 1.0f); return 4; }
	if (strcmp(name, "horizon") == 0) { set4(out, 0.75f, 0.7f, 0.6f, 1.0f); return 4; }
	if (strcmp(name, "sun_color") == 0) { set4(out, 1.0f, 0.8f, 0.45f, 1.0f); return 4; }
	if (strcmp(name, "sun_pos") == 0) { out[0] = 0.68f; out[1] = 0.62f; return 2; }
	if (strcmp(name, "sun_soft") == 0) { out[0] = 0.35f; return 1; }
	return 0;
}

static int fill_checker(const char* name, float* out, int max) {
	(void)max;
	if (strcmp(name, "color_a") == 0) { set4(out, 0.85f, 0.8f, 0.7f, 1.0f); return 4; }
	if (strcmp(name, "color_b") == 0) { set4(out, 0.2f, 0.25f, 0.3f, 1.0f); return 4; }
	if (strcmp(name, "cells") == 0) { out[0] = 8.0f; return 1; }
	return 0;
}

static int fill_wave_vs(const char* name, float* out, int max) {
	(void)max;
	Mat4 m;
	if (strcmp(name, "mvp") == 0) {
		scene_mvp(m, 0.3f, -0.55f, 2.8f);
		set_mat(out, m);
		return 16;
	}
	if (strcmp(name, "time") == 0) { out[0] = 1.7f + g_time; return 1; }
	if (strcmp(name, "amp") == 0) { out[0] = 0.09f; return 1; }
	return 0;
}

static int fill_wave_fs(const char* name, float* out, int max) {
	(void)max;
	if (strcmp(name, "deep") == 0) { set4(out, 0.05f, 0.2f, 0.45f, 1.0f); return 4; }
	if (strcmp(name, "shallow") == 0) { set4(out, 0.2f, 0.65f, 0.7f, 1.0f); return 4; }
	if (strcmp(name, "foam") == 0) { set4(out, 0.95f, 0.98f, 1.0f, 1.0f); return 4; }
	return 0;
}

static int fill_toon(const char* name, float* out, int max) {
	(void)max;
	Mat4 m, model;
	if (strcmp(name, "mvp") == 0) {
		scene_mvp(m, -0.5f + g_time * 0.3f, 0.3f + g_time * 0.11f, 3.4f);
		set_mat(out, m);
		return 16;
	}
	if (strcmp(name, "model") == 0) {
		model_rot(model, -0.5f + g_time * 0.3f, 0.3f + g_time * 0.11f);
		set_mat(out, model);
		return 16;
	}
	if (strcmp(name, "light_dir") == 0) { set4(out, 0.5f, 0.7f, 0.4f, 0.0f); return 4; }
	if (strcmp(name, "cam_pos") == 0) { set4(out, 0.0f, 0.0f, 3.4f, 1.0f); return 4; }
	if (strcmp(name, "albedo") == 0) { set4(out, 0.9f, 0.45f, 0.25f, 1.0f); return 4; }
	if (strcmp(name, "shade") == 0) { set4(out, 0.25f, 0.16f, 0.22f, 1.0f); return 4; }
	if (strcmp(name, "rim_color") == 0) { set4(out, 0.4f, 0.8f, 1.0f, 1.0f); return 4; }
	return 0;
}

static const float fullscreen_verts[] = {
	/* pos(4) per vertex: one big triangle in clip space */
	-1.0f, -1.0f, 0.0f, 1.0f,
	 3.0f, -1.0f, 0.0f, 1.0f,
	-1.0f,  3.0f, 0.0f, 1.0f,
};

static const float tri_verts[] = {
	-0.8f, -0.7f, 0.0f, 1.0f, 1.0f, 0.25f, 0.2f, 1.0f,
	 0.8f, -0.7f, 0.0f, 1.0f, 0.2f, 1.0f, 0.3f, 1.0f,
	 0.0f,  0.85f, 0.0f, 1.0f, 0.25f, 0.3f, 1.0f, 1.0f,
};

static const float vs_verts[] = {
	-0.75f, -0.75f, 0.0f, 1.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f,
	 0.75f, -0.75f, 0.0f, 1.0f, 0.0f, 0.0f, 1.0f, 1.0f, 0.0f,
	 0.0f,  0.85f, 0.0f, 1.0f, 0.0f, 0.0f, 1.0f, 0.5f, 1.0f,
};

static float cube_verts[36 * 9];
static int cube_built = 0;

static void build_cube(void) {
	if (cube_built) {
		return;
	}
	cube_built = 1;
	static const float faces[6][3] = {
		{0, 0, 1}, {0, 0, -1}, {-1, 0, 0}, {1, 0, 0}, {0, -1, 0}, {0, 1, 0},
	};
	static const float corners[6][4][3] = {
		{{-0.7f, -0.7f, 0.7f}, {0.7f, -0.7f, 0.7f}, {0.7f, 0.7f, 0.7f}, {-0.7f, 0.7f, 0.7f}},
		{{0.7f, -0.7f, -0.7f}, {-0.7f, -0.7f, -0.7f}, {-0.7f, 0.7f, -0.7f}, {0.7f, 0.7f, -0.7f}},
		{{-0.7f, -0.7f, -0.7f}, {-0.7f, -0.7f, 0.7f}, {-0.7f, 0.7f, 0.7f}, {-0.7f, 0.7f, -0.7f}},
		{{0.7f, -0.7f, 0.7f}, {0.7f, -0.7f, -0.7f}, {0.7f, 0.7f, -0.7f}, {0.7f, 0.7f, 0.7f}},
		{{-0.7f, -0.7f, -0.7f}, {0.7f, -0.7f, -0.7f}, {0.7f, -0.7f, 0.7f}, {-0.7f, -0.7f, 0.7f}},
		{{-0.7f, 0.7f, 0.7f}, {0.7f, 0.7f, 0.7f}, {0.7f, 0.7f, -0.7f}, {-0.7f, 0.7f, -0.7f}},
	};
	static const float uvs[4][2] = {{0, 0}, {1, 0}, {1, 1}, {0, 1}};
	static const int tris[2][3] = {{0, 1, 2}, {0, 2, 3}};
	int at = 0;
	for (int f = 0; f < 6; f++) {
		for (int t = 0; t < 2; t++) {
			for (int k = 0; k < 3; k++) {
				const int c = tris[t][k];
				cube_verts[at++] = corners[f][c][0];
				cube_verts[at++] = corners[f][c][1];
				cube_verts[at++] = corners[f][c][2];
				cube_verts[at++] = 1.0f;
				cube_verts[at++] = faces[f][0];
				cube_verts[at++] = faces[f][1];
				cube_verts[at++] = faces[f][2];
				cube_verts[at++] = uvs[c][0];
				cube_verts[at++] = uvs[c][1];
			}
		}
	}
}

static float toon_verts[36 * 7];
static int toon_built = 0;

static void build_toon_verts(void) {
	if (toon_built) {
		return;
	}
	toon_built = 1;
	build_cube();
	for (int i = 0; i < 36; i++) {
		memcpy(toon_verts + i * 7, cube_verts + i * 9, sizeof(float) * 7);
	}
}

static float wave_verts[16 * 16 * 2 * 3 * 6];
static int wave_built = 0;

static void build_wave(void) {
	if (wave_built) {
		return;
	}
	wave_built = 1;
	const int n = 16;
	int at = 0;
	for (int j = 0; j < n; j++) {
		for (int i = 0; i < n; i++) {
			const float x0 = -1.0f + 2.0f * i / n;
			const float x1 = -1.0f + 2.0f * (i + 1) / n;
			const float z0 = -1.0f + 2.0f * j / n;
			const float z1 = -1.0f + 2.0f * (j + 1) / n;
			const float quad[6][2] = {
				{x0, z0}, {x1, z0}, {x1, z1}, {x0, z0}, {x1, z1}, {x0, z1},
			};
			for (int k = 0; k < 6; k++) {
				const float x = quad[k][0];
				const float z = quad[k][1];
				wave_verts[at++] = x;
				wave_verts[at++] = 0.0f;
				wave_verts[at++] = z;
				wave_verts[at++] = 1.0f;
				wave_verts[at++] = x * 0.5f + 0.5f;
				wave_verts[at++] = z * 0.5f + 0.5f;
			}
		}
	}
}

static void fill_wave_dispatch(const char* name, float* out, int max, int is_vs) {
	if (is_vs) {
		fill_wave_vs(name, out, max);
	} else {
		fill_wave_fs(name, out, max);
	}
}

static Scene get_scene(const char* name) {
	Scene s;
	memset(&s, 0, sizeof s);
	s.name = name;
	if (strcmp(name, "vs") == 0) {
		s.vs_stem = "vs"; s.fs_stem = "vs_fs";
		s.verts = vs_verts; s.nverts = 3; s.floats_per_vertex = 9;
		s.fill = fill_vs;
	} else if (strcmp(name, "frag") == 0) {
		s.vs_stem = "fullscreen_vs"; s.fs_stem = "frag";
		s.verts = fullscreen_verts; s.nverts = 3; s.floats_per_vertex = 4;
		s.fill = fill_frag;
	} else if (strcmp(name, "rings") == 0) {
		s.vs_stem = "fullscreen_vs"; s.fs_stem = "rings";
		s.verts = fullscreen_verts; s.nverts = 3; s.floats_per_vertex = 4;
		s.fill = fill_rings;
	} else if (strcmp(name, "tri") == 0) {
		s.vs_stem = "tri_vs"; s.fs_stem = "tri_fs";
		s.verts = tri_verts; s.nverts = 3; s.floats_per_vertex = 8;
		s.fill = fill_tri;
	} else if (strcmp(name, "lit") == 0) {
		build_cube();
		s.vs_stem = "lit_vs"; s.fs_stem = "lit_fs";
		s.verts = cube_verts; s.nverts = 36; s.floats_per_vertex = 9;
		s.fill = fill_lit;
	} else if (strcmp(name, "sky") == 0) {
		s.vs_stem = "fullscreen_vs"; s.fs_stem = "sky_fs";
		s.verts = fullscreen_verts; s.nverts = 3; s.floats_per_vertex = 4;
		s.fill = fill_sky;
	} else if (strcmp(name, "checker") == 0) {
		s.vs_stem = "fullscreen_vs"; s.fs_stem = "checker_fs";
		s.verts = fullscreen_verts; s.nverts = 3; s.floats_per_vertex = 4;
		s.fill = fill_checker;
	} else if (strcmp(name, "wave") == 0) {
		build_wave();
		s.vs_stem = "wave_vs"; s.fs_stem = "wave_fs";
		s.verts = wave_verts; s.nverts = 16 * 16 * 2 * 3; s.floats_per_vertex = 6;
		s.fill = NULL; /* dispatched per-module below */
	} else if (strcmp(name, "toon") == 0) {
		build_toon_verts();
		s.vs_stem = "toon_vs"; s.fs_stem = "toon_fs";
		s.verts = toon_verts; s.nverts = 36; s.floats_per_vertex = 7;
		s.fill = fill_toon;
	} else {
		fprintf(stderr, "glhost: unknown scene '%s'\n", name);
		exit(1);
	}
	return s;
}

/* ---- module loading + SPIR-V generation ---- */

typedef struct LoadedModule {
	SKDIRModule module;
	uint8_t* bytes;
	int fn_index;
	char fn_name[128];
} LoadedModule;

static void load_sbc(Host* host, LoadedModule* lm, const char* path) {
	FILE* f = fopen(path, "rb");
	if (!f) {
		fprintf(stderr, "glhost: cannot open %s (build the shaders first)\n", path);
		exit(1);
	}
	fseek(f, 0, SEEK_END);
	const long len = ftell(f);
	fseek(f, 0, SEEK_SET);
	lm->bytes = (uint8_t*)malloc(len ? (size_t)len : 1);
	if (fread(lm->bytes, 1, (size_t)len, f) != (size_t)len) {
		die("short read");
	}
	fclose(f);
	const SKDString bytes = skd_string_make(lm->bytes, (SKDLength)len);
	skd_ir_module_init(&lm->module, &host->ctx);
	if (skd_ir_image_read(&lm->module, bytes, &host->ctx) != SKD_STATUS_OK) {
		die("shokado image read failed");
	}
	lm->fn_index = -1;
	for (SKDLength i = 0; i < skd_slice_length(lm->module.functions); i++) {
		const SKDIRFunction* fn = skd_slice_load(lm->module.functions, i);
		if (fn->stage != SKD_IR_STAGE_NONE) {
			lm->fn_index = (int)i;
			snprintf(lm->fn_name, sizeof lm->fn_name, "%.*s",
			         (int)skd_string_length(fn->symbol.name),
			         (const char*)skd_slice_data(fn->symbol.name));
			break;
		}
	}
	if (lm->fn_index < 0) {
		die("no entry point in module");
	}
}

static uint8_t* gen_gl_spirv(Host* host, LoadedModule* lm, uint64_t* out_len) {
	SKDBufferStream stream;
	skd_buffer_stream_init(&stream, &host->ctx, host->system.allocator);
	SKDGenOptions options = skd_gen_default_options();
	options.target = skd_string_make((SKDUint8*)"SPIRV", 5);
	options.entry = skd_string_make((SKDUint8*)lm->fn_name, strlen(lm->fn_name));
	options.environment = skd_string_make((SKDUint8*)"opengl4.5", 9);
	const SKDStatus status = skd_gen(&options, &lm->module, &stream.stream, &host->ctx);
	if (status != SKD_STATUS_OK) {
		die("shokado SPIR-V generation failed");
	}
	SKDString text;
	if (skd_buffer_stream_result(&stream, &text) != SKD_STATUS_OK) {
		die("SPIR-V buffer result failed");
	}
	uint8_t* copy = (uint8_t*)malloc(skd_string_length(text) ? skd_string_length(text) : 1);
	memcpy(copy, skd_slice_data(text), skd_string_length(text));
	*out_len = skd_string_length(text);
	skd_buffer_stream_fini(&stream);
	return copy;
}

/* ---- GL helpers ---- */

static void check_shader(GLuint shader, const char* what) {
	GLint ok = 0;
	glGetShaderiv(shader, GL_COMPILE_STATUS, &ok);
	char log[8192];
	log[0] = '\0';
	glGetShaderInfoLog(shader, sizeof log, NULL, log);
	if (!ok) {
		fprintf(stderr, "glhost: %s failed: %s\n", what, log);
		exit(1);
	}
	if (log[0] && glhost_debug()) {
		fprintf(stderr, "glhost: %s log: %s\n", what, log);
	}
}

static GLuint compile_spirv_stage(GLenum type, const uint8_t* spirv, uint64_t len,
                                  const char* entry, const char* what) {
	GLuint shader = glCreateShader(type);
	glShaderBinary(1, &shader, GL_SHADER_BINARY_FORMAT_SPIR_V_ARB, spirv, (GLsizei)len);
	glSpecializeShader(shader, entry, 0, NULL, NULL);
	if (glhost_debug()) {
		const uint32_t* words = (const uint32_t*)spirv;
		fprintf(stderr, "glhost: %s spirv len=%llu words=%08x %08x %08x %08x shader=%u err=0x%x\n",
		        what, (unsigned long long)len, words[0], words[1], words[2], words[3],
		        shader, glGetError());
	}
	check_shader(shader, what);
	return shader;
}

static int gl_type_components(GLenum type) {
	switch (type) {
	case GL_FLOAT: case GL_INT: case GL_UNSIGNED_INT: case GL_BOOL: return 1;
	case GL_FLOAT_VEC2: case GL_INT_VEC2: case GL_UNSIGNED_INT_VEC2: case GL_BOOL_VEC2: return 2;
	case GL_FLOAT_VEC3: case GL_INT_VEC3: case GL_UNSIGNED_INT_VEC3: case GL_BOOL_VEC3: return 3;
	case GL_FLOAT_VEC4: case GL_INT_VEC4: case GL_UNSIGNED_INT_VEC4: case GL_BOOL_VEC4: return 4;
	case GL_FLOAT_MAT2: return 4;
	case GL_FLOAT_MAT3: return 9;
	case GL_FLOAT_MAT4: return 16;
	case GL_FLOAT_MAT2x3: return 6;
	case GL_FLOAT_MAT2x4: return 8;
	case GL_FLOAT_MAT3x2: return 6;
	case GL_FLOAT_MAT3x4: return 12;
	case GL_FLOAT_MAT4x2: return 8;
	case GL_FLOAT_MAT4x3: return 12;
	default: return 1;
	}
}

typedef struct GlModuleInfo {
	GLuint program;
	const SKDIRFunction* fn;
} GlModuleInfo;

static void dump_active_uniforms(GLuint prog) {
	if (!glhost_debug()) {
		return;
	}
	GLint count = 0;
	glGetProgramiv(prog, GL_ACTIVE_UNIFORMS, &count);
	fprintf(stderr, "glhost: active uniforms=%d\n", count);
	for (GLint i = 0; i < count; i++) {
		char name[256];
		GLsizei len = 0;
		GLint size = 0;
		GLenum type = 0;
		glGetActiveUniform(prog, (GLuint)i, sizeof name, &len, &size, &type, name);
		fprintf(stderr, "glhost: active[%d] %s type=0x%x size=%d loc=%d\n",
		        i, name, type, size, glGetUniformLocation(prog, name));
	}
}

static void dump_interface(GLuint prog) {
	if (!glhost_debug()) {
		return;
	}
	const GLenum ifaces[] = {GL_PROGRAM_INPUT, GL_UNIFORM_BLOCK, GL_UNIFORM};
	const char* names[] = {"input", "block", "uniform"};
	for (int k = 0; k < 3; k++) {
		GLint count = 0;
		glGetProgramInterfaceiv(prog, ifaces[k], GL_NUM_ACTIVE_VARIABLES, &count);
		for (GLint i = 0; i < count; i++) {
			char name[256];
			glGetProgramResourceName(prog, ifaces[k], (GLuint)i, sizeof name, NULL, name);
			GLint loc = -1, type = 0;
			GLenum props[] = {GL_LOCATION, GL_TYPE};
			GLint params[2] = {-1, 0};
			GLsizei got = 0;
			glGetProgramResourceiv(prog, ifaces[k], (GLuint)i, 2, props, 2, &got, params);
			loc = params[0];
			type = params[1];
			fprintf(stderr, "glhost: %s[%d] %s loc=%d type=0x%x\n", names[k], i, name, loc, type);
		}
	}
}

/* Scatter provider floats into a std140 buffer by walking the SKD
 * type (struct field offsets come from shokado's layout). Returns
 * the next provider cursor. */
static int scatter_leaves(const SKDType* type, const float* values, int cursor,
                          unsigned char* base, int base_offset, int total) {
	switch (type->kind) {
	case SKD_TYPE_KIND_STRUCT: {
		const SKDTypeStruct* st = skd_type_as_struct(type);
		for (SKDUint32 i = 0; i < st->n_fields; i++) {
			cursor = scatter_leaves(skd_type_struct_fields_(st)[i].type, values, cursor, base,
			                        base_offset + (int)skd_type_struct_fields_(st)[i].offset, total);
		}
		return cursor;
	}
	case SKD_TYPE_KIND_ARRAY: {
		const SKDTypeCounted* counted = skd_type_as_counted(type);
		const SKDType* elem = counted->elem;
		int stride = (int)elem->size;
		stride = (stride + 15) & ~15;
		if (stride == 0) {
			stride = 16;
		}
		for (uint64_t i = 0; i < counted->count; i++) {
			cursor = scatter_leaves(elem, values, cursor, base,
			                        base_offset + (int)i * stride, total);
		}
		return cursor;
	}
	case SKD_TYPE_KIND_VECTOR: {
		const SKDLength lanes = skd_type_length(type);
		for (SKDLength i = 0; i < lanes; i++) {
			if (cursor < total) {
				memcpy(base + base_offset + (int)i * 4, &values[cursor], 4);
			}
			cursor++;
		}
		return cursor;
	}
	case SKD_TYPE_KIND_MATRIX: {
		/* Column-major with std140 column stride 16. */
		const SKDType* row = skd_type_member(type, 0);
		const SKDLength cols = skd_type_length(type);
		const SKDLength rows = row->kind == SKD_TYPE_KIND_VECTOR
			? skd_type_length(row) : 1;
		for (SKDLength c = 0; c < cols; c++) {
			for (SKDLength r = 0; r < rows; r++) {
				if (cursor < total) {
					memcpy(base + base_offset + (int)c * 16 + (int)r * 4,
					       &values[cursor], 4);
				}
				cursor++;
			}
		}
		return cursor;
	}
	default: {
		if (cursor < total) {
			memcpy(base + base_offset, &values[cursor], 4);
		}
		return cursor + 1;
	}
	}
}

/* Upload every SKD constant global as a UBO at its binding point and
 * bind sampler globals to texture units. (Mesa returns no program
 * reflection for SPIR-V programs, so everything keys off the SKD
 * module: binding numbers were offset per stage at load time to be
 * program-unique.) */
typedef struct UboSlot {
	GLuint buffer;
	uint32_t binding;
	int size;
	const SKDType* type;
	char name[256];
	int is_vs;
} UboSlot;

static UboSlot g_ubos[64];
static int g_nubos = 0;

static int fill_values_for(const char* gname, int is_vs, const Scene* scene, float* values) {
	memset(values, 0, sizeof(float) * 256);
	if (strcmp(scene->name, "wave") == 0) {
		fill_wave_dispatch(gname, values, 256, is_vs);
		return 256;
	}
	if (scene->fill) {
		return scene->fill(gname, values, 256);
	}
	return 0;
}

static void setup_uniforms(GLuint prog, LoadedModule* mods, int* is_vs_flags,
                           int nmods, const Scene* scene) {
	for (int m = 0; m < nmods; m++) {
		if (!mods[m].fn_name[0]) {
			continue;
		}
		for (SKDLength gi = 0; gi < skd_slice_length(mods[m].module.globals); gi++) {
			const SKDIRGlobal* g = skd_slice_load(mods[m].module.globals, gi);
			if (g->storage != SKD_IR_STORAGE_BOUND) {
				continue;
			}
			char gname[256];
			snprintf(gname, sizeof gname, "%.*s",
			         (int)skd_string_length(g->symbol.name),
			         (const char*)skd_slice_data(g->symbol.name));
			if (g->binding.kind == SKD_IR_BIND_CONSTANT) {
				float values[256];
				int total = fill_values_for(gname, is_vs_flags[m], scene, values);
				int size = (int)g->symbol.type->size;
				if (size < 16) {
					size = 16;
				}
				size = (size + 15) & ~15;
				unsigned char* buffer = (unsigned char*)calloc(1, (size_t)size);
				scatter_leaves(g->symbol.type, values, 0, buffer, 0, total);
				GLuint ubo = 0;
				glGenBuffers(1, &ubo);
				glBindBuffer(GL_UNIFORM_BUFFER, ubo);
				glBufferData(GL_UNIFORM_BUFFER, size, buffer, GL_STATIC_DRAW);
				glBindBufferBase(GL_UNIFORM_BUFFER, g->binding.number, ubo);
				if (g_nubos < 64) {
					UboSlot* slot = &g_ubos[g_nubos++];
					slot->buffer = ubo;
					slot->binding = g->binding.number;
					slot->size = size;
					slot->type = g->symbol.type;
					snprintf(slot->name, sizeof slot->name, "%s", gname);
					slot->is_vs = is_vs_flags[m];
				}
				/* If the linker named the block, also pin its index
				 * to the same point (best effort). */
				const GLuint bindex = glGetUniformBlockIndex(prog, gname);
				if (bindex != GL_INVALID_INDEX) {
					glUniformBlockBinding(prog, bindex, g->binding.number);
				}
				if (glhost_debug()) {
					fprintf(stderr, "glhost: ubo %s binding=%u size=%d total=%d bindex=%u\n",
					        gname, g->binding.number, size, total, bindex);
					if (total >= 16) {
						fprintf(stderr, "glhost:   floats:");
						for (int fi = 0; fi < 16; fi++) {
							fprintf(stderr, " %.4f", ((float*)buffer)[fi]);
						}
						fprintf(stderr, "\n");
					}
				}
				free(buffer);
			} else if (g->binding.kind == SKD_IR_BIND_TEXTURE) {
				const int unit = (int)g->binding.number;
				static unsigned char texels[64 * 64 * 4];
				for (int y = 0; y < 64; y++) {
					for (int x = 0; x < 64; x++) {
						procedural_texel(gname, (x + 0.5f) / 64.0f, (y + 0.5f) / 64.0f,
						                 texels + (y * 64 + x) * 4);
					}
				}
				GLuint texture = 0;
				glGenTextures(1, &texture);
				glActiveTexture(GL_TEXTURE0 + unit);
				glBindTexture(GL_TEXTURE_2D, texture);
				glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
				glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
				glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_REPEAT);
				glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_REPEAT);
				glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 64, 64, 0, GL_RGBA, GL_UNSIGNED_BYTE, texels);
				GLint loc = glGetUniformLocation(prog, gname);
				if (loc >= 0) {
					glUniform1i(loc, unit);
				}
				if (glhost_debug()) {
					fprintf(stderr, "glhost: sampler %s unit=%d loc=%d\n", gname, unit, loc);
				}
			}
		}
	}
	glActiveTexture(GL_TEXTURE0);
}

/* Re-upload animated uniform values into the buffers created by
 * setup_uniforms (window mode, per frame). */
static void setup_uniforms_update(const Scene* scene) {
	for (int i = 0; i < g_nubos; i++) {
		const UboSlot* slot = &g_ubos[i];
		float values[256];
		const int total = fill_values_for(slot->name, slot->is_vs, scene, values);
		unsigned char* buffer = (unsigned char*)calloc(1, (size_t)slot->size);
		scatter_leaves(slot->type, values, 0, buffer, 0, total);
		glBindBuffer(GL_UNIFORM_BUFFER, slot->buffer);
		glBufferSubData(GL_UNIFORM_BUFFER, 0, slot->size, buffer);
		free(buffer);
	}
}

static void setup_attribs(GLuint prog, LoadedModule* lm, const Scene* scene) {
	(void)prog;
	if (!scene->verts) {
		return;
	}
	const SKDIRFunction* fn = skd_slice_load(lm->module.functions, (SKDLength)lm->fn_index);
	const SKDTypes params = skd_type_params(fn->symbol.type);
	const SKDLength nparams = skd_slice_length(params);
	if (skd_slice_length(fn->inputs) != nparams) {
		die("entry inputs do not match sig params");
	}
	GLuint vbo = 0;
	glGenBuffers(1, &vbo);
	glBindBuffer(GL_ARRAY_BUFFER, vbo);
	glBufferData(GL_ARRAY_BUFFER, (GLsizei)(sizeof(float) * (size_t)scene->nverts * (size_t)scene->floats_per_vertex),
	             scene->verts, GL_STATIC_DRAW);
	int cursor = 0;
	for (SKDLength i = 0; i < nparams; i++) {
		const SKDIRBinding b = skd_slice_load(fn->inputs, i);
		const SKDType* pt = skd_slice_load(params, i);
		const int comps = (int)skd_const_count(pt);
		glEnableVertexAttribArray((GLuint)b.number);
		glVertexAttribPointer((GLuint)b.number, comps, GL_FLOAT, GL_FALSE,
		                      scene->floats_per_vertex * (GLsizei)sizeof(float),
		                      (const void*)(uintptr_t)(cursor * sizeof(float)));
		if (glhost_debug()) {
			fprintf(stderr, "glhost: attrib loc=%d comps=%d cursor=%d\n", b.number, comps, cursor);
		}
		cursor += comps;
	}
}

#define W 320
#define H 240

static EGLContext make_gl_context(EGLDisplay* out_dpy) {
	EGLDisplay dpy = eglGetPlatformDisplay(EGL_PLATFORM_SURFACELESS_MESA, EGL_DEFAULT_DISPLAY, NULL);
	if (!dpy) {
		dpy = eglGetDisplay(EGL_DEFAULT_DISPLAY);
	}
	if (!dpy || !eglInitialize(dpy, NULL, NULL)) {
		return EGL_NO_CONTEXT;
	}
	eglBindAPI(EGL_OPENGL_API);
	const EGLint cfg_attrs[] = {
		EGL_RENDERABLE_TYPE, EGL_OPENGL_BIT,
		EGL_SURFACE_TYPE, EGL_PBUFFER_BIT,
		EGL_RED_SIZE, 8, EGL_GREEN_SIZE, 8, EGL_BLUE_SIZE, 8, EGL_ALPHA_SIZE, 8,
		EGL_NONE,
	};
	EGLConfig cfg;
	EGLint ncfg = 0;
	if (!eglChooseConfig(dpy, cfg_attrs, &cfg, 1, &ncfg) || ncfg == 0) {
		return EGL_NO_CONTEXT;
	}
	const EGLint ctx_attrs[][7] = {
		{EGL_CONTEXT_MAJOR_VERSION, 4, EGL_CONTEXT_MINOR_VERSION, 5,
		 EGL_CONTEXT_OPENGL_PROFILE_MASK, EGL_CONTEXT_OPENGL_CORE_PROFILE_BIT, EGL_NONE},
		{EGL_CONTEXT_MAJOR_VERSION, 4, EGL_CONTEXT_MINOR_VERSION, 3,
		 EGL_CONTEXT_OPENGL_PROFILE_MASK, EGL_CONTEXT_OPENGL_CORE_PROFILE_BIT, EGL_NONE},
		{EGL_CONTEXT_MAJOR_VERSION, 3, EGL_CONTEXT_MINOR_VERSION, 3,
		 EGL_CONTEXT_OPENGL_PROFILE_MASK, EGL_CONTEXT_OPENGL_CORE_PROFILE_BIT, EGL_NONE},
	};
	for (int t = 0; t < 3; t++) {
		EGLContext ctx = eglCreateContext(dpy, cfg, EGL_NO_CONTEXT, ctx_attrs[t]);
		if (ctx && eglMakeCurrent(dpy, EGL_NO_SURFACE, EGL_NO_SURFACE, ctx)) {
			*out_dpy = dpy;
			return ctx;
		}
		if (ctx) {
			eglDestroyContext(dpy, ctx);
		}
	}
	return EGL_NO_CONTEXT;
}

static void write_ppm_file(const char* path, const unsigned char* rgba, int w, int h) {
	FILE* out = fopen(path, "wb");
	if (!out) {
		die("cannot open output PPM");
	}
	fprintf(out, "P6\n%d %d\n255\n", w, h);
	for (int y = h - 1; y >= 0; y--) {
		for (int x = 0; x < w; x++) {
			fwrite(rgba + (y * w + x) * 4, 1, 3, out);
		}
	}
	fclose(out);
}

static void print_ascii(const unsigned char* rgba, int w, int h) {
	static const char shading[] = " .:-=+*#%@";
	const int aw = 72;
	const int ah = 36;
	for (int gy = 0; gy < ah; gy++) {
		for (int gx = 0; gx < aw; gx++) {
			const int x = gx * w / aw;
			const int y = h - 1 - gy * h / ah;
			const unsigned char* px = rgba + (y * w + x) * 4;
			const float lum = 0.299f * px[0] / 255.0f
			                + 0.587f * px[1] / 255.0f
			                + 0.114f * px[2] / 255.0f;
			int idx = (int)(lum * 10.0f);
			if (idx < 0) idx = 0;
			if (idx > 9) idx = 9;
			fputc(shading[idx], stdout);
		}
		fputc('\n', stdout);
	}
}

int main(int argc, char** argv) {
	int window_mode = 0;
	const char* positional[2];
	int npos = 0;
	for (int i = 1; i < argc; i++) {
		if (strcmp(argv[i], "--window") == 0) {
			window_mode = 1;
		} else if (npos < 2) {
			positional[npos++] = argv[i];
		}
	}
	const char* scene_name = npos > 0 ? positional[0] : SCENE_NAME;
	const char* out_path = npos > 1 ? positional[1] : NULL;
	Scene scene = get_scene(scene_name);

	EGLDisplay dpy = EGL_NO_DISPLAY;
	EGLContext egl_ctx = EGL_NO_CONTEXT;
	EGLSurface win_surf = EGL_NO_SURFACE;
	Display* xdpy = NULL;
	Window xwin = 0;
	Atom wm_delete = 0;
	int win_w = 640, win_h = 480;
	if (window_mode) {
		xdpy = XOpenDisplay(NULL);
		if (!xdpy) {
			die("no X display (is DISPLAY set? under WSL2, WSLg provides :0)");
		}
		const int screen = DefaultScreen(xdpy);
		dpy = eglGetPlatformDisplay(EGL_PLATFORM_X11_KHR, (EGLNativeDisplayType)xdpy, NULL);
		if (dpy == EGL_NO_DISPLAY) {
			dpy = eglGetDisplay((EGLNativeDisplayType)xdpy);
		}
		if (dpy == EGL_NO_DISPLAY || !eglInitialize(dpy, NULL, NULL)) {
			die("EGL init failed (window mode)");
		}
		eglBindAPI(EGL_OPENGL_API);
		const EGLint cfg_attrs[] = {
			EGL_RENDERABLE_TYPE, EGL_OPENGL_BIT,
			EGL_SURFACE_TYPE, EGL_WINDOW_BIT,
			EGL_RED_SIZE, 8, EGL_GREEN_SIZE, 8, EGL_BLUE_SIZE, 8, EGL_ALPHA_SIZE, 8,
			EGL_DEPTH_SIZE, 24,
			EGL_NONE,
		};
		EGLConfig cfg;
		EGLint ncfg = 0;
		if (!eglChooseConfig(dpy, cfg_attrs, &cfg, 1, &ncfg) || ncfg == 0) {
			die("no EGL window config");
		}
		EGLint vis_id = 0;
		eglGetConfigAttrib(dpy, cfg, EGL_NATIVE_VISUAL_ID, &vis_id);
		XVisualInfo vtemplate;
		memset(&vtemplate, 0, sizeof vtemplate);
		vtemplate.visualid = (VisualID)vis_id;
		int nvis = 0;
		XVisualInfo* vi = XGetVisualInfo(xdpy, VisualIDMask, &vtemplate, &nvis);
		if (!vi) {
			die("no X visual for EGL config");
		}
		Window root = RootWindow(xdpy, screen);
		Colormap cmap = XCreateColormap(xdpy, root, vi->visual, AllocNone);
		XSetWindowAttributes wa;
		memset(&wa, 0, sizeof wa);
		wa.colormap = cmap;
		wa.event_mask = ExposureMask | KeyPressMask | StructureNotifyMask;
		xwin = XCreateWindow(xdpy, root, 0, 0, win_w, win_h, 0, vi->depth,
		                     InputOutput, vi->visual, CWColormap | CWEventMask, &wa);
		wm_delete = XInternAtom(xdpy, "WM_DELETE_WINDOW", False);
		XSetWMProtocols(xdpy, xwin, &wm_delete, 1);
		char title[256];
		snprintf(title, sizeof title, "prism: %s (S=snapshot, Q=quit)", scene_name);
		XStoreName(xdpy, xwin, title);
		XMapWindow(xdpy, xwin);
		XFlush(xdpy);
		XFree(vi);
		{
			EGLint red = 0, green = 0, blue = 0, alpha = 0, depth = 0, stencil = 0, samples = 0;
			eglGetConfigAttrib(dpy, cfg, EGL_RED_SIZE, &red);
			eglGetConfigAttrib(dpy, cfg, EGL_GREEN_SIZE, &green);
			eglGetConfigAttrib(dpy, cfg, EGL_BLUE_SIZE, &blue);
			eglGetConfigAttrib(dpy, cfg, EGL_ALPHA_SIZE, &alpha);
			eglGetConfigAttrib(dpy, cfg, EGL_DEPTH_SIZE, &depth);
			eglGetConfigAttrib(dpy, cfg, EGL_STENCIL_SIZE, &stencil);
			eglGetConfigAttrib(dpy, cfg, EGL_SAMPLES, &samples);
			if (glhost_debug()) {
				fprintf(stderr, "glhost: EGL config rgba=%d%d%d%d depth=%d stencil=%d samples=%d\n",
				        red, green, blue, alpha, depth, stencil, samples);
			}
		}
		win_surf = eglCreateWindowSurface(dpy, cfg, (EGLNativeWindowType)xwin, NULL);
		if (win_surf == EGL_NO_SURFACE) {
			die("eglCreateWindowSurface failed");
		}
		const EGLint ctx45[] = {EGL_CONTEXT_MAJOR_VERSION, 4, EGL_CONTEXT_MINOR_VERSION, 5,
		                        EGL_CONTEXT_OPENGL_PROFILE_MASK, EGL_CONTEXT_OPENGL_CORE_PROFILE_BIT, EGL_NONE};
		egl_ctx = eglCreateContext(dpy, cfg, EGL_NO_CONTEXT, ctx45);
		if (!egl_ctx || !eglMakeCurrent(dpy, win_surf, win_surf, egl_ctx)) {
			die("no EGL window context");
		}
		eglSwapInterval(dpy, 1);
	} else {
		egl_ctx = make_gl_context(&dpy);
	}
	if (egl_ctx == EGL_NO_CONTEXT) {
		/* Retry on the default display (e.g. WSLg X11). */
		EGLDisplay fallback = eglGetDisplay(EGL_DEFAULT_DISPLAY);
		if (fallback && fallback != dpy) {
			dpy = fallback;
			if (eglInitialize(dpy, NULL, NULL)) {
				eglBindAPI(EGL_OPENGL_API);
				const EGLint cfg_attrs[] = {
					EGL_RENDERABLE_TYPE, EGL_OPENGL_BIT,
					EGL_SURFACE_TYPE, EGL_PBUFFER_BIT,
					EGL_RED_SIZE, 8, EGL_GREEN_SIZE, 8, EGL_BLUE_SIZE, 8, EGL_ALPHA_SIZE, 8,
					EGL_NONE,
				};
				EGLConfig cfg;
				EGLint ncfg = 0;
				if (eglChooseConfig(dpy, cfg_attrs, &cfg, 1, &ncfg) && ncfg > 0) {
					const EGLint a[] = {EGL_CONTEXT_MAJOR_VERSION, 4, EGL_CONTEXT_MINOR_VERSION, 5,
					                    EGL_CONTEXT_OPENGL_PROFILE_MASK, EGL_CONTEXT_OPENGL_CORE_PROFILE_BIT, EGL_NONE};
					egl_ctx = eglCreateContext(dpy, cfg, EGL_NO_CONTEXT, a);
					if (egl_ctx) {
						eglMakeCurrent(dpy, EGL_NO_SURFACE, EGL_NO_SURFACE, egl_ctx);
					}
				}
			}
		}
	}
	if (egl_ctx == EGL_NO_CONTEXT) {
		die("no EGL OpenGL context (try LIBGL_ALWAYS_SOFTWARE=1, e.g. under WSL)");
	}
	fprintf(stderr, "glhost: %s\n", (const char*)glGetString(GL_VERSION));
	{
		GLint next = 0;
		glGetIntegerv(GL_NUM_EXTENSIONS, &next);
		int has = 0;
		for (GLint i = 0; i < next; i++) {
			const char* e = (const char*)glGetStringi(GL_EXTENSIONS, (GLuint)i);
			if (e && strcmp(e, "GL_ARB_gl_spirv") == 0) {
				has = 1;
			}
		}
		if (!has) {
			die("GL_ARB_gl_spirv not available on this driver");
		}
	}

	Host host;
	memset(&host, 0, sizeof host);
	host.allocator = (SKDAllocator){ h_alloc, h_realloc, h_free, SKD_NULLPTR };
	host.random = (SKDRandom){ h_fill, SKD_NULLPTR };
	host.clock = (SKDClock){ h_now, SKD_NULLPTR };
	host.reporter = (SKDReporter){ h_display, SKD_NULLPTR };
	host.system = (SKDSystem){ SKD_NULLPTR, &host.allocator, &host.random, &host.clock, SKD_NULLPTR };
	if (!skd_context_init(&host.ctx, &host.system, &host.reporter)) {
		die("shokado context init failed");
	}

	LoadedModule vs_mod, fs_mod;
	memset(&vs_mod, 0, sizeof vs_mod);
	memset(&fs_mod, 0, sizeof fs_mod);
	char path[512];
	GLuint vs_shader, fs_shader;
	if (scene.vs_stem) {
		snprintf(path, sizeof path, "build/%s.sbc", scene.vs_stem);
		load_sbc(&host, &vs_mod, path);
		uint64_t len = 0;
		uint8_t* spirv = gen_gl_spirv(&host, &vs_mod, &len);
		vs_shader = compile_spirv_stage(GL_VERTEX_SHADER, spirv, len, vs_mod.fn_name, "vs");
		free(spirv);
	} else {
		die("scene has no vertex shader stem");
	}
	snprintf(path, sizeof path, "build/%s.sbc", scene.fs_stem);
	load_sbc(&host, &fs_mod, path);
	/* Binding numbers restart per stage in SKD, but GL binding
	 * points / texture units are program-wide: offset FS numbers
	 * past the VS ones before generating SPIR-V. */
	if (scene.vs_stem) {
		uint32_t off_const = 0, off_tex = 0;
		for (SKDLength gi = 0; gi < skd_slice_length(vs_mod.module.globals); gi++) {
			const SKDIRGlobal* g = skd_slice_load(vs_mod.module.globals, gi);
			if (g->storage == SKD_IR_STORAGE_BOUND && g->binding.kind == SKD_IR_BIND_CONSTANT) {
				off_const++;
			}
			if (g->storage == SKD_IR_STORAGE_BOUND && g->binding.kind == SKD_IR_BIND_TEXTURE) {
				off_tex++;
			}
		}
		for (SKDLength gi = 0; gi < skd_slice_length(fs_mod.module.globals); gi++) {
			SKDIRGlobal* g = skd_slice_load(fs_mod.module.globals, gi);
			if (g->binding.kind == SKD_IR_BIND_CONSTANT) {
				g->binding.number += off_const;
			} else if (g->binding.kind == SKD_IR_BIND_TEXTURE) {
				g->binding.number += off_tex;
			}
		}
	}
	{
		uint64_t len = 0;
		uint8_t* spirv = gen_gl_spirv(&host, &fs_mod, &len);
		fs_shader = compile_spirv_stage(GL_FRAGMENT_SHADER, spirv, len, fs_mod.fn_name, "fs");
		free(spirv);
	}

	GLuint prog = glCreateProgram();
	if (glhost_debug()) fprintf(stderr, "glhost: prog=%u vs=%u fs=%u err=0x%x\n", prog, vs_shader, fs_shader, glGetError());
	glAttachShader(prog, vs_shader);
	if (glhost_debug()) fprintf(stderr, "glhost: attached vs err=0x%x\n", glGetError());
	glAttachShader(prog, fs_shader);
	if (glhost_debug()) fprintf(stderr, "glhost: attached fs err=0x%x\n", glGetError());
	glLinkProgram(prog);
	if (glhost_debug()) fprintf(stderr, "glhost: linked err=0x%x\n", glGetError());
	{
		GLint ok = 0;
		glGetProgramiv(prog, GL_LINK_STATUS, &ok);
		char log[8192];
		log[0] = '\0';
		glGetProgramInfoLog(prog, sizeof log, NULL, log);
		if (!ok) {
			fprintf(stderr, "glhost: link failed: %s\n", log);
			exit(1);
		}
	}
	dump_interface(prog);
	dump_active_uniforms(prog);

	/* VAO + attribs before uniforms (attrib setup binds ARRAY_BUFFER). */
	GLuint vao = 0;
	glGenVertexArrays(1, &vao);
	glBindVertexArray(vao);
	if (scene.vs_stem) {
		setup_attribs(prog, &vs_mod, &scene);
	}
	{
		LoadedModule mods[2];
		int is_vs[2];
		int nmods = 0;
		if (scene.vs_stem) {
			mods[nmods] = vs_mod;
			is_vs[nmods++] = 1;
		}
		mods[nmods] = fs_mod;
		is_vs[nmods++] = 0;
		setup_uniforms(prog, mods, is_vs, nmods, &scene);
	}
	if (window_mode) {
		struct timespec t0;
		clock_gettime(CLOCK_MONOTONIC, &t0);
		unsigned char* snap = NULL;
		int snap_w = 0, snap_h = 0;
		int want_snap = 1;
		int snap_delay = 0;
		int done = 0;
		char default_path[256];
		if (!out_path) {
			snprintf(default_path, sizeof default_path, "build/%s.ppm", scene_name);
			out_path = default_path;
		}
		glUseProgram(prog);
		glEnable(GL_DEPTH_TEST);
		glDepthFunc(GL_LESS);
		glDisable(GL_CULL_FACE);
		/* Snapshot FBO: glReadPixels from the window surface's
		 * front buffer returns black under Mesa/X11, so snapshots
		 * re-render offscreen (the headless path) instead. */
		GLuint snap_fbo = 0, snap_color = 0, snap_depth = 0;
		glGenFramebuffers(1, &snap_fbo);
		glBindFramebuffer(GL_FRAMEBUFFER, snap_fbo);
		glGenTextures(1, &snap_color);
		glActiveTexture(GL_TEXTURE0 + 31);
		glBindTexture(GL_TEXTURE_2D, snap_color);
		glActiveTexture(GL_TEXTURE0);
		glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
		glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
		glGenRenderbuffers(1, &snap_depth);
		glBindRenderbuffer(GL_RENDERBUFFER, snap_depth);
		glRenderbufferStorage(GL_RENDERBUFFER, GL_DEPTH24_STENCIL8, win_w, win_h);
		glBindFramebuffer(GL_FRAMEBUFFER, 0);
		while (!done) {
			XFlush(xdpy);
			while (XPending(xdpy)) {
				XEvent ev;
				XNextEvent(xdpy, &ev);
				switch (ev.type) {
				case ClientMessage:
					if ((Atom)ev.xclient.data.l[0] == wm_delete) {
						done = 1;
					}
					break;
				case KeyPress: {
					const KeySym ks = XLookupKeysym(&ev.xkey, 0);
					if (ks == XK_q || ks == XK_Q || ks == XK_Escape) {
						done = 1;
					} else if (ks == XK_s || ks == XK_S) {
						want_snap = 1;
						snap_delay = 0;
					}
					break;
				}
				case ConfigureNotify:
					win_w = ev.xconfigure.width;
					win_h = ev.xconfigure.height;
					break;
				default:
					break;
				}
			}
			struct timespec now;
			clock_gettime(CLOCK_MONOTONIC, &now);
			g_time = (float)(now.tv_sec - t0.tv_sec)
			       + (float)(now.tv_nsec - t0.tv_nsec) / 1.0e9f;
			setup_uniforms_update(&scene);
			glViewport(0, 0, win_w, win_h);
			glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
			glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
			glDrawArrays(GL_TRIANGLES, 0, scene.nverts);
			eglSwapBuffers(dpy, win_surf);
			if (want_snap && --snap_delay <= 0) {
				snap = (unsigned char*)realloc(snap, (size_t)win_w * (size_t)win_h * 4);
				glBindFramebuffer(GL_FRAMEBUFFER, snap_fbo);
				glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
				glActiveTexture(GL_TEXTURE0 + 31);
				glBindTexture(GL_TEXTURE_2D, snap_color);
				glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, win_w, win_h, 0, GL_RGBA, GL_UNSIGNED_BYTE, NULL);
				glActiveTexture(GL_TEXTURE0);
				glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, snap_color, 0);
				glBindRenderbuffer(GL_RENDERBUFFER, snap_depth);
				glRenderbufferStorage(GL_RENDERBUFFER, GL_DEPTH24_STENCIL8, win_w, win_h);
				glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_STENCIL_ATTACHMENT, GL_RENDERBUFFER, snap_depth);
				glViewport(0, 0, win_w, win_h);
				glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
				glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
				glDrawArrays(GL_TRIANGLES, 0, scene.nverts);
				glReadPixels(0, 0, win_w, win_h, GL_RGBA, GL_UNSIGNED_BYTE, snap);
				write_ppm_file(out_path, snap, win_w, win_h);
				snap_w = win_w;
				snap_h = win_h;
				want_snap = 0;
				glBindFramebuffer(GL_FRAMEBUFFER, 0);
				fprintf(stderr, "glhost: snapshot -> %s err=0x%x\n", out_path, glGetError());
			}
			{
				struct timespec pause_ts = {0, 8000000};
				nanosleep(&pause_ts, NULL);
			}
		}
		if (snap) {
			print_ascii(snap, snap_w, snap_h);
		}
		printf("%s: wrote %s (window %dx%d)\n", scene_name, out_path, snap_w, snap_h);
		free(snap);
		return 0;
	}

	/* Framebuffer. */
	GLuint fbo = 0, color_tex = 0, depth_rb = 0;
	glGenFramebuffers(1, &fbo);
	glBindFramebuffer(GL_FRAMEBUFFER, fbo);
	glGenTextures(1, &color_tex);
	glBindTexture(GL_TEXTURE_2D, color_tex);
	glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, W, H, 0, GL_RGBA, GL_UNSIGNED_BYTE, NULL);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
	glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, color_tex, 0);
	glGenRenderbuffers(1, &depth_rb);
	glBindRenderbuffer(GL_RENDERBUFFER, depth_rb);
	glRenderbufferStorage(GL_RENDERBUFFER, GL_DEPTH24_STENCIL8, W, H);
	glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_STENCIL_ATTACHMENT, GL_RENDERBUFFER, depth_rb);
	if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE) {
		die("framebuffer incomplete");
	}
	glUseProgram(prog);
	glViewport(0, 0, W, H);
	glEnable(GL_DEPTH_TEST);
	glDepthFunc(GL_LESS);
	glDisable(GL_CULL_FACE);
	glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
	glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
	glDrawArrays(GL_TRIANGLES, 0, scene.vs_stem ? scene.nverts : 3);
	glFinish();

	static unsigned char pixels[H][W][4];
	glReadPixels(0, 0, W, H, GL_RGBA, GL_UNSIGNED_BYTE, pixels);

	char default_path[256];
	if (!out_path) {
		snprintf(default_path, sizeof default_path, "build/%s.ppm", scene_name);
		out_path = default_path;
	}
	FILE* out = fopen(out_path, "wb");
	if (!out) {
		die("cannot open output PPM");
	}
	fprintf(out, "P6\n%d %d\n255\n", W, H);
	for (int y = H - 1; y >= 0; y--) {
		for (int x = 0; x < W; x++) {
			fwrite(pixels[y][x], 1, 3, out);
		}
	}
	fclose(out);

	static const char shading[] = " .:-=+*#%@";
	const int aw = 72;
	const int ah = 36;
	for (int gy = 0; gy < ah; gy++) {
		for (int gx = 0; gx < aw; gx++) {
			const int x = gx * W / aw;
			const int y = H - 1 - gy * H / ah;
			const float lum = 0.299f * pixels[y][x][0] / 255.0f
			                + 0.587f * pixels[y][x][1] / 255.0f
			                + 0.114f * pixels[y][x][2] / 255.0f;
			int idx = (int)(lum * 10.0f);
			if (idx < 0) idx = 0;
			if (idx > 9) idx = 9;
			fputc(shading[idx], stdout);
		}
		fputc('\n', stdout);
	}
	printf("%s: wrote %s (%dx%d)\n", scene_name, out_path, W, H);
	return 0;
}
