// Builds test surfaces with known features and handles mesh files for larger
// inputs.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <map>
#include <string>
#include <vector>

struct Vertex
{
	float position[3];
	float normal[3];
	float uv[2];
};

struct Mesh
{
	std::vector<Vertex> vertices;
	std::vector<unsigned int> indices;
};

inline const float kPi = 3.14159265358979f;

inline void fail(const std::string& message)
{
	fprintf(stderr, "%s\n", message.c_str());
	exit(1);
}

// Larger triangles contribute more to each vertex normal. Vertices at the same
// position keep separate normals.
inline void smoothNormals(Mesh& mesh)
{
	for (Vertex& v : mesh.vertices)
		v.normal[0] = v.normal[1] = v.normal[2] = 0;

	for (size_t i = 0; i < mesh.indices.size(); i += 3)
	{
		const float* a = mesh.vertices[mesh.indices[i + 0]].position;
		const float* b = mesh.vertices[mesh.indices[i + 1]].position;
		const float* c = mesh.vertices[mesh.indices[i + 2]].position;
		float u[3] = {b[0] - a[0], b[1] - a[1], b[2] - a[2]};
		float w[3] = {c[0] - a[0], c[1] - a[1], c[2] - a[2]};
		float n[3] = {u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2], u[0] * w[1] - u[1] * w[0]};
		for (int k = 0; k < 3; ++k)
			for (int d = 0; d < 3; ++d)
				mesh.vertices[mesh.indices[i + k]].normal[d] += n[d];
	}

	for (Vertex& v : mesh.vertices)
	{
		float length = sqrtf(v.normal[0] * v.normal[0] + v.normal[1] * v.normal[1] + v.normal[2] * v.normal[2]);
		if (length > 0)
			for (float& x : v.normal)
				x /= length;
	}
}

inline void quad(Mesh& mesh, unsigned a, unsigned b, unsigned c, unsigned d)
{
	for (unsigned i : {a, b, c, a, c, d})
		mesh.indices.push_back(i);
}

// Builds an open square grid of n by n cells. Set `height` to zero for a flat
// surface.
inline Mesh grid(int n, float height)
{
	Mesh mesh;
	for (int y = 0; y <= n; ++y)
		for (int x = 0; x <= n; ++x)
		{
			float u = float(x) / n, v = float(y) / n;
			mesh.vertices.push_back({{float(x), float(y), height * sinf(u * 5) * cosf(v * 4)}, {}, {u, v}});
		}
	for (int y = 0; y < n; ++y)
		for (int x = 0; x < n; ++x)
		{
			unsigned i = y * (n + 1) + x;
			quad(mesh, i, i + 1, i + n + 2, i + n + 1);
		}
	smoothNormals(mesh);
	return mesh;
}

// Each point on the sphere has a single vertex, so the surface closes without a
// seam.
inline Mesh sphere(int around, int down)
{
	Mesh mesh;
	auto add = [&](float x, float y, float z)
	{ mesh.vertices.push_back({{x, y, z}, {x, y, z}, {}}); };
	add(0, 0, 1);
	for (int j = 1; j < down; ++j)
		for (int i = 0; i < around; ++i)
		{
			float a = 2 * kPi * i / around, b = kPi * j / down;
			add(sinf(b) * cosf(a), sinf(b) * sinf(a), cosf(b));
		}
	add(0, 0, -1);

	unsigned last = unsigned(mesh.vertices.size()) - 1;
	auto ring = [&](int j, int i)
	{ return unsigned(1 + (j - 1) * around + i % around); };
	for (int i = 0; i < around; ++i)
	{
		for (unsigned k : {0u, ring(1, i), ring(1, i + 1)})
			mesh.indices.push_back(k);
		for (int j = 1; j + 1 < down; ++j)
			quad(mesh, ring(j, i), ring(j + 1, i), ring(j + 1, i + 1), ring(j, i + 1));
		for (unsigned k : {last, ring(down - 1, i + 1), ring(down - 1, i)})
			mesh.indices.push_back(k);
	}
	return mesh;
}

// Builds a closed ring with a hole through the center. Ripples vary the amount
// of detail around the ring.
inline Mesh torus(int around, int across, float ripple)
{
	Mesh mesh;
	for (int i = 0; i < around; ++i)
		for (int j = 0; j < across; ++j)
		{
			float a = 2 * kPi * i / around, b = 2 * kPi * j / across;
			float r = 0.4f + ripple * (sinf(9 * a) * cosf(5 * b) + 0.3f * sinf(41 * a + 23 * b));
			mesh.vertices.push_back({{(1 + r * cosf(b)) * cosf(a), (1 + r * cosf(b)) * sinf(a), r * sinf(b)}, {}, {}});
		}
	for (int i = 0; i < around; ++i)
		for (int j = 0; j < across; ++j)
		{
			unsigned p = (i + 1) % around, q = (j + 1) % across;
			quad(mesh, i * across + j, p * across + j, p * across + q, i * across + q);
		}
	smoothNormals(mesh);
	return mesh;
}

// Each cube face has separate vertices, normals and texture coordinates. This
// creates a seam along all 12 edges.
inline Mesh hardCube(int n)
{
	Mesh mesh;
	for (int axis = 0; axis < 3; ++axis)
		for (int side = 0; side < 2; ++side)
		{
			unsigned base = unsigned(mesh.vertices.size());
			int u = (axis + 1) % 3, v = (axis + 2) % 3;
			for (int y = 0; y <= n; ++y)
				for (int x = 0; x <= n; ++x)
				{
					Vertex p = {};
					p.position[axis] = float(side * n);
					p.position[u] = float(x);
					p.position[v] = float(y);
					p.normal[axis] = side ? 1.f : -1.f;
					p.uv[0] = float(x) / n;
					p.uv[1] = float(y) / n;
					mesh.vertices.push_back(p);
				}
			for (int y = 0; y < n; ++y)
				for (int x = 0; x < n; ++x)
				{
					unsigned i = base + y * (n + 1) + x;
					if (side)
						quad(mesh, i, i + 1, i + n + 2, i + n + 1);
					else
						quad(mesh, i, i + n + 1, i + n + 2, i + 1);
				}
		}
	return mesh;
}

// The tube has open ends. Duplicate vertices along one line let the texture
// coordinates wrap from one end of their range to the other.
inline Mesh cylinder(int around, int tall)
{
	Mesh mesh;
	for (int y = 0; y <= tall; ++y)
		for (int x = 0; x <= around; ++x)
		{
			float a = 2 * kPi * (x % around) / around;
			mesh.vertices.push_back({{cosf(a), sinf(a), 0.25f * y}, {cosf(a), sinf(a), 0}, {float(x) / around, float(y) / tall}});
		}
	for (int y = 0; y < tall; ++y)
		for (int x = 0; x < around; ++x)
		{
			unsigned i = y * (around + 1) + x;
			quad(mesh, i, i + 1, i + around + 2, i + around + 1);
		}
	return mesh;
}

// Each column owns its vertices and is one cell wide. This leaves just one edge
// between adjacent seams or between a seam and the outer border.
inline Mesh panels(int columns, int tall)
{
	Mesh mesh;
	for (int x = 0; x < columns; ++x)
	{
		unsigned base = unsigned(mesh.vertices.size());
		for (int y = 0; y <= tall; ++y)
			for (int side = 0; side < 2; ++side)
				mesh.vertices.push_back({{float(x + side), 0.5f * y, 0.2f * sinf(0.9f * y)}, {}, {float(side), float(y) / tall}});
		for (int y = 0; y < tall; ++y)
			quad(mesh, base + 2 * y, base + 2 * y + 1, base + 2 * y + 3, base + 2 * y + 2);
	}
	smoothNormals(mesh);
	return mesh;
}

// A seam runs from the edge of a wavy sheet to its middle, where both sides
// share a single vertex. Adjust `phase` to shift the waves.
inline Mesh slit(int size, float phase = 0.f)
{
	Mesh mesh;
	int middle = size / 2;
	for (int y = 0; y <= size; ++y)
		for (int x = 0; x <= size; ++x)
			mesh.vertices.push_back({{float(x), float(y), 0.3f * sinf(0.7f * x + phase) * cosf(0.5f * y + 1.7f * phase)}, {}, {float(x) / size, float(y) / size}});
	// Give the right side separate vertices along the seam up to the shared
	// tip.
	unsigned copies = unsigned(mesh.vertices.size());
	for (int y = 0; y < middle; ++y)
		mesh.vertices.push_back(mesh.vertices[y * (size + 1) + middle]);
	auto at = [&](int x, int y, bool right) -> unsigned
	{ return right && x == middle && y < middle ? copies + y : y * (size + 1) + x; };
	for (int y = 0; y < size; ++y)
		for (int x = 0; x < size; ++x)
		{
			bool right = x >= middle;
			quad(mesh, at(x, y, right), at(x + 1, y, right), at(x + 1, y + 1, right), at(x, y + 1, right));
		}
	smoothNormals(mesh);
	return mesh;
}

// Two sets of triangles radiate from a common center and share no other
// vertices.
inline Mesh pinch()
{
	Mesh mesh;
	mesh.vertices.push_back({{0, 0, 0}, {0, 0, 1}, {}});
	for (int side = -1; side <= 1; side += 2)
	{
		unsigned base = unsigned(mesh.vertices.size());
		for (int i = 0; i < 5; ++i)
		{
			float a = (i - 2) * 0.35f;
			mesh.vertices.push_back({{side * cosf(a), side * sinf(a), 0}, {0, 0, 1}, {}});
		}
		for (unsigned i = 0; i < 4; ++i)
			for (unsigned k : {0u, base + i, base + i + 1})
				mesh.indices.push_back(k);
	}
	return mesh;
}

// Three strips share a row of edges, like pages meeting at a book's spine.
inline Mesh book(int n)
{
	Mesh mesh;
	for (int y = 0; y <= n; ++y)
		mesh.vertices.push_back({{0, float(y), 0}, {0, 0, 1}, {}});
	for (int page = 0; page < 3; ++page)
	{
		float a = 2 * kPi * page / 3;
		unsigned base = unsigned(mesh.vertices.size());
		for (int y = 0; y <= n; ++y)
			for (int x = 1; x <= n; ++x)
				mesh.vertices.push_back({{x * cosf(a), float(y), x * sinf(a)}, {-sinf(a), 0, cosf(a)}, {}});
		auto at = [&](int x, int y)
		{ return x == 0 ? unsigned(y) : base + y * n + x - 1; };
		for (int y = 0; y < n; ++y)
			for (int x = 0; x < n; ++x)
				quad(mesh, at(x, y), at(x + 1, y), at(x + 1, y + 1), at(x, y + 1));
	}
	return mesh;
}

// Adds three cases to a flat grid. One triangle duplicates a face, one repeats
// a corner and one has three distinct corners on a straight line.
inline Mesh degenerate()
{
	Mesh mesh = grid(6, 0);
	for (unsigned i : {0u, 1u, 8u, 9u, 9u, 10u, 14u, 15u, 16u})
		mesh.indices.push_back(i);
	return mesh;
}

inline Mesh readOff(const std::string& path)
{
	std::ifstream in(path);
	std::string magic;
	size_t vertices = 0, faces = 0, edges = 0;
	if (!(in >> magic >> vertices >> faces >> edges) || magic != "OFF")
		fail("Cannot read an OFF mesh from " + path);

	Mesh mesh;
	for (size_t i = 0; i < vertices; ++i)
	{
		Vertex v = {};
		if (!(in >> v.position[0] >> v.position[1] >> v.position[2]))
			fail("Expected more vertices in " + path);
		mesh.vertices.push_back(v);
	}
	for (size_t i = 0; i < faces; ++i)
	{
		size_t count, a, b, c;
		if (!(in >> count >> a >> b >> c) || count != 3 || std::max(a, std::max(b, c)) >= vertices)
			fail("Expected triangles with vertices in range in " + path);
		for (size_t k : {a, b, c})
			mesh.indices.push_back(unsigned(k));
	}
	if (mesh.indices.empty())
		fail("Expected at least one triangle in " + path);
	smoothNormals(mesh);
	return mesh;
}

// Writes the vertex and index counts, eight floats per vertex and then the
// indices as native 32-bit words. The file format assumes a little-endian host.
inline void writeRaw(const Mesh& mesh, const std::string& path)
{
	std::ofstream out(path, std::ios::binary);
	uint32_t counts[2] = {uint32_t(mesh.vertices.size()), uint32_t(mesh.indices.size())};
	out.write(reinterpret_cast<const char*>(counts), sizeof(counts));
	out.write(reinterpret_cast<const char*>(mesh.vertices.data()), mesh.vertices.size() * sizeof(Vertex));
	out.write(reinterpret_cast<const char*>(mesh.indices.data()), mesh.indices.size() * 4);
	if (!out)
		fail("Cannot write " + path);
}

inline const std::map<std::string, std::function<Mesh()>>& builtins()
{
	static const std::map<std::string, std::function<Mesh()>> meshes = {
	    {"flat", [] { return grid(10, 0); }},
	    {"hills", [] { return grid(16, 1.5f); }},
	    {"sphere", [] { return sphere(24, 16); }},
	    {"torus", [] { return torus(32, 16, 0); }},
	    {"cube", [] { return hardCube(6); }},
	    {"cylinder", [] { return cylinder(24, 12); }},
	    {"strip", [] { return panels(1, 24); }},
	    {"panels", [] { return panels(4, 24); }},
	    {"slit", [] { return slit(12); }},
	    {"pinch", [] { return pinch(); }},
	    {"book", [] { return book(5); }},
	    {"degenerate", [] { return degenerate(); }},
	    {"torus20k", [] { return torus(144, 72, 0.03f); }},
	    {"torus1m", [] { return torus(1000, 501, 0.03f); }},
	};
	return meshes;
}

inline Mesh loadMesh(const std::string& name)
{
	auto found = builtins().find(name);
	return found == builtins().end() ? readOff(name) : found->second();
}
