# Shokado

GPU compiler infrastructure. Shokado does for GPU languages what LLVM does for CPU ones: an IR, a verifier, a linker, an optimizer, code generators, and a VM. It's one C library without dependencies, small enough to vendor, and [safe to run on untrusted input](https://shokado.org/bounty.html).

The documentation is on the website, [shokado.org](https://shokado.org). This is an alpha release. Its status is on the [roadmap](https://shokado.org/roadmap.html).

## Bento

Bento is the GPU language built on Shokado. Barriers, subgroups, uniformity, and uber shaders are concepts it understands rather than thinly typed intrinsics and macros bolted onto C. Take the [language tour](https://shokado.org/language.html) for more.

```
import std;

struct Pixel {
	[[location(0)]] uv: f32x2,
}

struct Color {
	[[color(0)]] rgba: f32x4,
}

[[stage(.Fragment)]]
fn main(px: Pixel) -> Color {
	let corner = px.uv.x * px.uv.y;
	let glow = std::smoothstep(0.0, 1.0, corner);
	return { f32x4 { px.uv, glow, 1.0 } };
}
```

## Targets

Shokado generates code with no other compiler in between:

- SPIR-V for Vulkan 1.0 to 1.4 and OpenGL 4.5 to 4.6
- DXIL for Direct3D 12
- AIR for Metal 3 and 4
- GLSL for OpenGL 4.5 to 4.6 and OpenGL ES 3.1 to 3.2

## Building

Shokado and Bento build with a C compiler and `make`. `make install` copies the tools to the top of the tree:

```sh
make
make install
```

To vendor the library instead, `make unified` writes it as a single header, `bento.h`, in the style of stb. Prebuilt tools and libraries for Linux and Windows are on the [releases](https://github.com/shokado/shokado/releases) page. [Getting started](https://shokado.org/start.html) walks through a first shader.

## License

Shokado is available under the MIT license in [COPYRIGHT](COPYRIGHT). Security issues are covered in [SECURITY.md](SECURITY.md).
