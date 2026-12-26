// Generates meshoptimizer results for comparison with Pecania. See README.md in
// this directory for build and usage instructions.
#include "meshes.h"

#include "meshoptimizer.h"

#define CLUSTERLOD_IMPLEMENTATION
#include "clusterlod.h"

#include <algorithm>
#include <array>
#include <cfloat>
#include <chrono>
#include <cstring>
#include <set>

namespace
{

const float kNormalWeights[3] = {0.5f, 0.5f, 0.5f};

// Match Pecania's hierarchy settings. Retry a group in permissive mode only
// when simplification stalls.
clodConfig configuration()
{
	clodConfig config = clodDefaultConfig(128);
	config.simplify_permissive = false;
	config.simplify_fallback_permissive = true;
	config.simplify_fallback_sloppy = false;
	return config;
}

struct Cluster
{
	int refined;
	std::vector<unsigned int> indices;
	size_t vertices;
};

struct Group
{
	int depth;
	clodBounds bounds;
	std::vector<Cluster> clusters;
};

std::vector<Group> hierarchy(const Mesh& mesh, bool attributes)
{
	clodMesh input = {};
	input.indices = mesh.indices.data();
	input.index_count = mesh.indices.size();
	input.vertex_count = mesh.vertices.size();
	input.vertex_positions = mesh.vertices[0].position;
	input.vertex_positions_stride = sizeof(Vertex);
	input.vertex_attributes = mesh.vertices[0].normal;
	input.vertex_attributes_stride = sizeof(Vertex);
	input.attribute_weights = kNormalWeights;
	input.attribute_count = attributes ? 3 : 0;

	std::vector<Group> groups;
	clodBuild(configuration(), input, [&](clodGroup group, const clodCluster* clusters, size_t count)
	    {
		Group result = {group.depth, group.simplified, {}};
		for (size_t i = 0; i < count; ++i)
			result.clusters.push_back({clusters[i].refined, {clusters[i].indices, clusters[i].indices + clusters[i].index_count}, clusters[i].vertex_count});
		groups.push_back(result);
		return int(groups.size()) - 1; });
	return groups;
}

struct Point
{
	double x, y, z;
};

Point operator-(Point a, Point b)
{
	return {a.x - b.x, a.y - b.y, a.z - b.z};
}

Point along(Point a, Point d, double t)
{
	return {a.x + d.x * t, a.y + d.y * t, a.z + d.z * t};
}

double dot(Point a, Point b)
{
	return a.x * b.x + a.y * b.y + a.z * b.z;
}

Point cross(Point a, Point b)
{
	return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}

Point point(const Mesh& mesh, unsigned int v)
{
	const float* p = mesh.vertices[v].position;
	return {p[0], p[1], p[2]};
}

double segmentDistance(Point p, Point a, Point b)
{
	Point d = b - a;
	double size = dot(d, d);
	double t = size > 0 ? std::min(1.0, std::max(0.0, dot(p - a, d) / size)) : 0;
	Point r = p - along(a, d, t);
	return sqrt(dot(r, r));
}

double triangleDistance(Point p, Point a, Point b, Point c)
{
	double nearest = std::min(segmentDistance(p, a, b), std::min(segmentDistance(p, b, c), segmentDistance(p, c, a)));
	Point n = cross(b - a, c - a);
	double size = dot(n, n);
	bool inside = size > 0 && dot(cross(b - a, p - a), n) >= 0 && dot(cross(c - b, p - b), n) >= 0 && dot(cross(a - c, p - c), n) >= 0;
	return inside ? fabs(dot(p - a, n)) / sqrt(size) : nearest;
}

double totalArea(const Mesh& mesh, const std::vector<unsigned int>& tri)
{
	double total = 0;
	for (size_t i = 0; i < tri.size(); i += 3)
	{
		Point a = point(mesh, tri[i]), n = cross(point(mesh, tri[i + 1]) - a, point(mesh, tri[i + 2]) - a);
		total += sqrt(dot(n, n)) / 2;
	}
	return total;
}

// Measures the greatest distance from any original vertex to the simplified
// surface. This gives an independent check on meshoptimizer's error estimate.
double deviation(const Mesh& mesh, const std::vector<unsigned int>& tri)
{
	double worst = 0;
	for (unsigned int v : mesh.indices)
	{
		double nearest = tri.empty() ? 0 : DBL_MAX;
		for (size_t i = 0; i < tri.size(); i += 3)
			nearest = std::min(nearest, triangleDistance(point(mesh, v), point(mesh, tri[i]), point(mesh, tri[i + 1]), point(mesh, tri[i + 2])));
		worst = std::max(worst, nearest);
	}
	return worst;
}

// Adds the lengths of meshlet boundaries and open surface edges, counting each
// edge once. Duplicate and zero-area triangles do not contribute.
double borderLength(const Mesh& mesh, const std::vector<const Cluster*>& clusters)
{
	std::vector<unsigned int> remap(mesh.vertices.size());
	meshopt_generatePositionRemap(remap.data(), mesh.vertices[0].position, mesh.vertices.size(), sizeof(Vertex));

	struct Side
	{
		unsigned int a, b, cluster;
	};
	std::vector<Side> sides;
	std::set<std::array<unsigned int, 3>> seen;
	for (size_t c = 0; c < clusters.size(); ++c)
	{
		const std::vector<unsigned int>& tri = clusters[c]->indices;
		for (size_t i = 0; i < tri.size(); i += 3)
		{
			std::array<unsigned int, 3> face = {remap[tri[i]], remap[tri[i + 1]], remap[tri[i + 2]]};
			std::rotate(face.begin(), std::min_element(face.begin(), face.end()), face.end());
			if (totalArea(mesh, {face[0], face[1], face[2]}) == 0 || !seen.insert(face).second)
				continue;
			for (int k = 0; k < 3; ++k)
				sides.push_back({std::min(face[k], face[(k + 1) % 3]), std::max(face[k], face[(k + 1) % 3]), unsigned(c)});
		}
	}
	std::sort(sides.begin(), sides.end(), [](const Side& x, const Side& y)
	    { return x.a != y.a ? x.a < y.a : (x.b != y.b ? x.b < y.b : x.cluster < y.cluster); });

	double total = 0;
	for (size_t i = 0; i < sides.size();)
	{
		size_t end = i;
		while (end < sides.size() && sides[end].a == sides[i].a && sides[end].b == sides[i].b)
			end++;
		if (end - i == 1 || sides[i].cluster != sides[end - 1].cluster)
		{
			const float* p = mesh.vertices[sides[i].a].position;
			const float* q = mesh.vertices[sides[i].b].position;
			total += sqrt(double(p[0] - q[0]) * (p[0] - q[0]) + double(p[1] - q[1]) * (p[1] - q[1]) + double(p[2] - q[2]) * (p[2] - q[2]));
		}
		i = end;
	}
	return total;
}

void statistics(const std::string& name, bool attributes)
{
	Mesh mesh = loadMesh(name);
	std::vector<Group> groups = hierarchy(mesh, attributes);
	int depth = 0;
	for (const Group& group : groups)
		depth = std::max(depth, group.depth);

	printf("%s: %zu vertices, %zu triangles\n", name.c_str(), mesh.vertices.size(), mesh.indices.size() / 3);
	printf("level  groups  meshlets  triangles  tri/meshlet  vert/meshlet  border  group border  final triangles  largest error\n");
	for (int level = 0; level <= depth; ++level)
	{
		std::vector<const Cluster*> clusters;
		std::vector<Cluster> whole;
		size_t count = 0, triangles = 0, vertices = 0, final = 0;
		float error = 0;
		for (const Group& group : groups)
			if (group.depth == level)
			{
				count++;
				whole.push_back({-1, {}, 0});
				for (const Cluster& cluster : group.clusters)
				{
					clusters.push_back(&cluster);
					whole.back().indices.insert(whole.back().indices.end(), cluster.indices.begin(), cluster.indices.end());
					triangles += cluster.indices.size() / 3;
					vertices += cluster.vertices;
					final += group.bounds.error == FLT_MAX ? cluster.indices.size() / 3 : 0;
				}
				if (group.bounds.error != FLT_MAX)
					error = std::max(error, group.bounds.error);
			}
		std::vector<const Cluster*> surfaces;
		for (const Cluster& surface : whole)
			surfaces.push_back(&surface);
		printf("%5d  %6zu  %8zu  %9zu  %11.1f  %12.1f  %6.1f  %12.1f  %15zu  %g\n", level, count, clusters.size(), triangles,
		    double(triangles) / clusters.size(), double(vertices) / clusters.size(), borderLength(mesh, clusters),
		    borderLength(mesh, surfaces), final, error);
	}

	// Apply one error limit across the whole surface and count the triangles
	// selected for drawing.
	for (float threshold : {0.0001f, 0.0003f, 0.001f, 0.003f, 0.01f, 0.03f, 0.1f})
	{
		size_t drawn = 0;
		for (const Group& group : groups)
			for (const Cluster& cluster : group.clusters)
				if (group.bounds.error > threshold && (cluster.refined < 0 || groups[cluster.refined].bounds.error <= threshold))
					drawn += cluster.indices.size() / 3;
		printf("error %g draws %zu triangles\n", threshold, drawn);
	}
}

unsigned int bits(float value)
{
	unsigned int word;
	memcpy(&word, &value, 4);
	return word;
}

void writeFixture(const std::string& path, const std::vector<std::pair<const char*, std::vector<unsigned int>>>& arrays)
{
	std::ofstream out(path);
	out << "{\n";
	for (size_t k = 0; k < arrays.size(); ++k)
	{
		out << "  \"" << arrays[k].first << "\": [";
		for (size_t i = 0; i < arrays[k].second.size(); ++i)
			out << (i ? "," : "") << (i % 24 ? "" : "\n    ") << arrays[k].second[i];
		out << "\n  ]" << (k + 1 < arrays.size() ? "," : "") << "\n";
	}
	out << "}\n";
	if (!out)
		fail("Cannot write " + path);
}

// Number of triangle orders to test for each input mesh.
const int kOrders = 100;

struct Range
{
	double least = DBL_MAX, most = 0;

	void add(double value)
	{
		least = std::min(least, value);
		most = std::max(most, value);
	}
};

// Records the range of each measurement across different triangle orders.
struct Spread
{
	Range corners, error, deviation, area, border;
};

// The first three weights apply to the normal and the last two to the texture
// coordinates.
const float kWeights[5] = {0.5f, 0.5f, 0.5f, 0.25f, 0.25f};

// Use the first `attributes` components after each vertex position, starting
// with the normal.
Spread simplifySpread(const Mesh& mesh, const std::vector<unsigned char>& locked, size_t target, size_t attributes, unsigned int options)
{
	Spread result;
	std::vector<unsigned int> in = mesh.indices;
	size_t faces = in.size() / 3;
	unsigned int seed = 1;
	for (int run = 0; run < kOrders; ++run)
	{
		// Keep the original order for the first run. A fixed sequence of random
		// numbers makes later shuffles reproducible across standard libraries.
		for (size_t i = faces - 1; run > 0 && i > 0; --i)
		{
			seed ^= seed << 13;
			seed ^= seed >> 17;
			seed ^= seed << 5;
			std::swap_ranges(&in[3 * i], &in[3 * i] + 3, &in[3 * (seed % (i + 1))]);
		}
		std::vector<unsigned int> out(in.size());
		float error = 0;
		out.resize(meshopt_simplifyWithAttributes(out.data(), in.data(), in.size(), mesh.vertices[0].position, mesh.vertices.size(), sizeof(Vertex),
		    mesh.vertices[0].normal, sizeof(Vertex), kWeights, attributes, locked.data(), target, FLT_MAX,
		    meshopt_SimplifySparse | meshopt_SimplifyErrorAbsolute | meshopt_SimplifyErrorClamped | options, &error));
		Cluster whole = {-1, out, 0};
		result.corners.add(double(out.size()));
		result.error.add(error);
		result.deviation.add(deviation(mesh, out));
		result.area.add(totalArea(mesh, out));
		result.border.add(borderLength(mesh, {&whole}));
	}
	return result;
}

// Perturbs each coordinate by at most `amount` times the largest absolute
// coordinate. Use only meshes with distinct vertex positions so the offsets
// cannot pull a seam apart.
Mesh nudge(Mesh mesh, float amount, unsigned int seed)
{
	float largest = 0;
	for (const Vertex& v : mesh.vertices)
		for (float x : v.position)
			largest = std::max(largest, fabsf(x));
	for (Vertex& v : mesh.vertices)
		for (float& x : v.position)
		{
			seed ^= seed << 13;
			seed ^= seed >> 17;
			seed ^= seed << 5;
			x += amount * largest * (float(seed) / 2147483648.f - 1);
		}
	return mesh;
}

// Writes the simplification results in the format described in README.md.
void simplifyFixture(const std::string& folder)
{
	std::vector<unsigned int> cases, points, corners, locks, kinds, lines, attributes;
	std::vector<std::string> names;
	// For x greater than `lock_above`, lock only the last vertex at each
	// position. All other vertices at that position must stay fixed too.
	auto add = [&](const std::string& name, float ratio, float lock_above, size_t count = 0, unsigned int options = 0)
	{
		Mesh mesh = loadMesh(name);
		names.push_back(name);
		size_t n = mesh.vertices.size();
		std::vector<unsigned int> remap(n), last(n);
		meshopt_generatePositionRemap(remap.data(), mesh.vertices[0].position, n, sizeof(Vertex));
		for (size_t i = 0; i < n; ++i)
			last[remap[i]] = unsigned(i);
		std::vector<unsigned char> locked(n);
		for (size_t i = 0; i < n; ++i)
			locked[i] = last[remap[i]] == i && mesh.vertices[i].position[0] > lock_above ? meshopt_SimplifyVertex_Lock : 0;

		size_t target = size_t(mesh.indices.size() / 3 * ratio) * 3;
		Spread spread = simplifySpread(mesh, locked, target, count, options);
		// On symmetric meshes and curved meshes with attributes, triangle order has little effect.
		// Vary the positions slightly to sample a wider range of surface errors.
		bool symmetric = (name == "sphere" || name == "strip") && lock_above == FLT_MAX;
		if (symmetric || (count && name == "hills"))
			for (unsigned int i = 1; i < 22; ++i)
			{
				Mesh nudged = nudge(mesh, 1e-4f, i);
				spread.deviation.add(simplifySpread(nudged, locked, target, count, options).deviation.most);
			}
		// Include the original area and border length in the accepted ranges so
		// a result can preserve more of the surface than meshoptimizer does.
		if (count || options)
		{
			Cluster whole = {-1, mesh.indices, 0};
			spread.area.add(totalArea(mesh, mesh.indices));
			spread.border.add(borderLength(mesh, {&whole}));
		}
		// Few edges on the slit have equal costs, so shuffling rarely changes
		// the result. Shift the waves to sample how far an original vertex can
		// end up from the simplified surface.
		if (name == "slit")
			for (int i = 1; i < 22; ++i)
				spread.deviation.add(simplifySpread(slit(12, 0.29f * i), locked, target, count, options).deviation.most);

		// Request the original triangle count so debug output describes each
		// input corner's vertex classification. The high bit marks an outgoing
		// border or seam edge.
		std::vector<unsigned int> tagged(mesh.indices.size());
		size_t same = meshopt_simplifyWithAttributes(tagged.data(), mesh.indices.data(), mesh.indices.size(), mesh.vertices[0].position, n, sizeof(Vertex),
		    nullptr, 0, nullptr, 0, locked.data(), mesh.indices.size(), FLT_MAX, 1 << 30 | options, nullptr);
		if (same != mesh.indices.size())
			fail("Expected no simplification while reading vertex kinds");

		for (unsigned int word : {unsigned(points.size() / 3), unsigned(n), unsigned(corners.size()), unsigned(mesh.indices.size()), unsigned(target), unsigned(spread.corners.most)})
			cases.push_back(word);
		for (const Range& range : {spread.error, spread.deviation, spread.area, spread.border})
		{
			cases.push_back(bits(float(range.least)));
			cases.push_back(bits(float(range.most)));
		}
		cases.push_back(unsigned(count));
		cases.push_back(options ? 1 : 0);
		std::vector<unsigned int> kind(n, ~0u);
		for (size_t i = 0; i < tagged.size(); ++i)
		{
			kind[mesh.indices[i]] = (tagged[i] >> 28) & 7;
			lines.push_back(tagged[i] >> 31);
		}
		for (size_t i = 0; i < n; ++i)
		{
			for (float x : mesh.vertices[i].position)
				points.push_back(bits(x));
			for (int k = 0; k < 5; ++k)
				attributes.push_back(bits(k < 3 ? mesh.vertices[i].normal[k] : mesh.vertices[i].uv[k - 3]));
			locks.push_back(locked[i] ? 1 : 0);
			kinds.push_back(kind[i]);
		}
		corners.insert(corners.end(), mesh.indices.begin(), mesh.indices.end());
	};

	for (const char* name : {"flat", "hills", "sphere", "torus", "cube", "cylinder", "strip", "panels", "pinch", "book", "degenerate"})
		add(name, 0.5f, FLT_MAX);
	add("sphere", 0.5f, 0.1f);
	add("torus", 0.5f, 0.1f);
	add("hills", 0.5f, 8.f);
	add("cube", 0.5f, 2.5f);
	add("cylinder", 0.5f, 0.6f);
	for (const char* name : {"flat", "sphere", "cube", "panels"})
		add(name, 0.f, FLT_MAX);
	add("slit", 0.5f, FLT_MAX);
	add("slit", 0.1f, FLT_MAX);
	for (const char* name : {"hills", "sphere", "torus", "cube", "cylinder"})
		add(name, 0.5f, FLT_MAX, 3);
	add("cylinder", 0.1f, FLT_MAX, 5);
	add("hills", 0.5f, 8.f, 5);
	for (const char* name : {"cube", "panels", "pinch", "book"})
		add(name, 0.1f, FLT_MAX, 0, meshopt_SimplifyPermissive);
	for (const char* name : {"cube", "panels", "cylinder"})
		add(name, 0.1f, FLT_MAX, 5, meshopt_SimplifyPermissive);
	writeFixture(folder + "/simplify.json", {{"cases", cases}, {"points", points}, {"corners", corners}, {"locks", locks}, {"kinds", kinds}, {"lines", lines}, {"attributes", attributes}});

	printf("case  mesh        triangles  target  reached  error                 deviation             area                  border\n");
	for (size_t i = 0; i < cases.size(); i += 16)
	{
		float v[8];
		memcpy(v, &cases[i + 6], sizeof(v));
		printf("%4zu  %-10s  %9u  %6u  %7u", i / 16, names[i / 16].c_str(), cases[i + 3] / 3, cases[i + 4] / 3, cases[i + 5] / 3);
		for (int k = 0; k < 8; k += 2)
			printf("  %-9.4g %-10.4g", v[k], v[k + 1]);
		printf("\n");
	}
}

// Saves each meshlet before and after triangle reordering, along with its
// bounds. See README.md for the file layout.
void meshletFixture(const std::string& folder)
{
	std::vector<unsigned int> rows, points, vertices, triangles, ordered_vertices, ordered_triangles, bounds;
	// The second hills build includes a meshlet with more than 128 triangles.
	const std::pair<const char*, size_t> builds[] = {{"hills", 128}, {"torus", 128}, {"cube", 128}, {"cylinder", 128}, {"strip", 128}, {"hills", 256}};
	for (const auto& [name, limit] : builds)
	{
		Mesh mesh = loadMesh(name);
		size_t faces = mesh.indices.size() / 3, base = points.size() / 3;
		std::vector<meshopt_Meshlet> meshlets(meshopt_buildMeshletsBound(mesh.indices.size(), limit, limit / 3));
		std::vector<unsigned int> list(mesh.indices.size());
		std::vector<unsigned char> local(mesh.indices.size());
		meshlets.resize(meshopt_buildMeshletsFlex(meshlets.data(), list.data(), local.data(), mesh.indices.data(), mesh.indices.size(),
		    mesh.vertices[0].position, mesh.vertices.size(), sizeof(Vertex), limit, limit / 3, limit, 0.f, 2.f));
		if (faces == 0 || meshlets.empty())
			fail("Expected meshlets");

		auto append = [&](std::vector<unsigned int>& to_vertices, std::vector<unsigned int>& to_triangles, const meshopt_Meshlet& m)
		{
			for (size_t i = 0; i < m.vertex_count; ++i)
				to_vertices.push_back(unsigned(base + list[m.vertex_offset + i]));
			for (size_t i = 0; i < m.triangle_count; ++i)
			{
				const unsigned char* t = &local[m.triangle_offset + 3 * i];
				to_triangles.push_back(t[0] | t[1] << 8 | t[2] << 16);
			}
		};
		for (const meshopt_Meshlet& m : meshlets)
		{
			for (size_t word : {vertices.size(), size_t(m.vertex_count), triangles.size(), size_t(m.triangle_count)})
				rows.push_back(unsigned(word));
			append(vertices, triangles, m);
			meshopt_optimizeMeshletLevel(&list[m.vertex_offset], m.vertex_count, &local[m.triangle_offset], m.triangle_count, 1);
			append(ordered_vertices, ordered_triangles, m);
			meshopt_Bounds b = meshopt_computeMeshletBounds(&list[m.vertex_offset], &local[m.triangle_offset], m.triangle_count,
			    mesh.vertices[0].position, mesh.vertices.size(), sizeof(Vertex));
			for (float x : {b.center[0], b.center[1], b.center[2], b.radius, b.cone_axis[0], b.cone_axis[1], b.cone_axis[2], b.cone_cutoff})
				bounds.push_back(bits(x));
		}
		for (const Vertex& v : mesh.vertices)
			for (float x : v.position)
				points.push_back(bits(x));
	}
	writeFixture(folder + "/meshlets.json", {{"rows", rows}, {"points", points}, {"vertices", vertices}, {"triangles", triangles},
	                                            {"ordered_vertices", ordered_vertices}, {"ordered_triangles", ordered_triangles}, {"bounds", bounds}});
	printf("%zu meshlets, %zu points, %zu list entries, %zu triangles\n", rows.size() / 4, points.size() / 3, vertices.size(), triangles.size());
}

// Saves each meshlet alongside the bytes meshoptimizer produces when
// compressing it. See README.md for the file layout.
void codecFixture(const std::string& folder)
{
	std::vector<unsigned int> rows, vertices, triangles, stream;
	auto add = [&](const std::vector<unsigned int>& list, const std::vector<unsigned char>& local)
	{
		size_t faces = local.size() / 3;
		std::vector<unsigned char> bytes(meshopt_encodeMeshletBound(list.size(), faces));
		bytes.resize(meshopt_encodeMeshlet(bytes.data(), bytes.size(), list.data(), list.size(), local.data(), faces));
		if (bytes.empty())
			fail("Expected an encoded meshlet");
		for (size_t word : {vertices.size(), list.size(), triangles.size(), faces, stream.size(), bytes.size()})
			rows.push_back(unsigned(word));
		vertices.insert(vertices.end(), list.begin(), list.end());
		for (size_t i = 0; i < faces; ++i)
			triangles.push_back(local[3 * i] | local[3 * i + 1] << 8 | local[3 * i + 2] << 16);
		bytes.resize((bytes.size() + 3) / 4 * 4);
		for (size_t i = 0; i < bytes.size(); i += 4)
			stream.push_back(bytes[i] | bytes[i + 1] << 8 | bytes[i + 2] << 16 | unsigned(bytes[i + 3]) << 24);
	};

	// Reorder meshlets from test surfaces for better compression before
	// encoding them.
	for (const char* name : {"hills", "torus", "cube", "strip"})
	{
		Mesh mesh = loadMesh(name);
		std::vector<meshopt_Meshlet> meshlets(meshopt_buildMeshletsBound(mesh.indices.size(), 128, 42));
		std::vector<unsigned int> list(mesh.indices.size());
		std::vector<unsigned char> local(mesh.indices.size());
		meshlets.resize(meshopt_buildMeshletsFlex(meshlets.data(), list.data(), local.data(), mesh.indices.data(), mesh.indices.size(),
		    mesh.vertices[0].position, mesh.vertices.size(), sizeof(Vertex), 128, 42, 128, 0.f, 2.f));
		for (const meshopt_Meshlet& m : meshlets)
		{
			unsigned int* v = &list[m.vertex_offset];
			unsigned char* t = &local[m.triangle_offset];
			meshopt_optimizeMeshletLevel(v, m.vertex_count, t, m.triangle_count, 1);
			add({v, v + m.vertex_count}, {t, t + 3 * m.triangle_count});
		}
	}

	// Cover a single triangle, repeated corners and increases and decreases
	// across every encoded step size.
	add({7, 8, 9}, {0, 1, 2});
	add({0, 1, 2, 3}, {0, 0, 0, 3, 3, 3, 0, 1, 0});
	std::vector<unsigned int> steps = {0x80000000u};
	for (unsigned int size : {0u, 1u, 127u, 128u, 32767u, 32768u, 8388607u, 8388608u, 0x7fffffffu})
		for (unsigned int k = 0; k < 6; ++k)
			steps.push_back(steps.back() + (k % 2 ? size + 1 : 1 - size));
	add(steps, {0, 1, 2, 2, 1, 3});
	add(std::vector<unsigned int>(steps.begin(), steps.begin() + 17), {4, 2, 0});

	// Fill meshlets to capacity. Drawing corners from smaller sets of vertices
	// makes shared edges more common.
	unsigned int seed = 1;
	auto random = [&]() { return (seed = seed * 1664525u + 1013904223u) >> 8; };
	for (unsigned int range : {256u, 12u, 5u})
	{
		std::vector<unsigned int> list;
		std::vector<unsigned char> local;
		for (int i = 0; i < 256; ++i)
			list.push_back(random() * 257u);
		for (int i = 0; i < 3 * 256; ++i)
			local.push_back((unsigned char)(random() % range));
		add(list, local);
	}

	// Restart the fan at a previously used vertex to exercise the only encoding
	// that stores just one corner.
	add({4, 5, 6, 7, 8}, {0, 1, 2, 0, 3, 4});
	writeFixture(folder + "/codec.json", {{"rows", rows}, {"vertices", vertices}, {"triangles", triangles}, {"stream", stream}});
	printf("%zu encoded meshlets, %zu list entries, %zu triangles, %zu words\n", rows.size() / 6, vertices.size(), triangles.size(), stream.size());
}

} // end of anonymous namespace

// Measures single-threaded construction of one level, including triangle
// reordering and bounds calculation for each meshlet.
void timeMeshlets(const std::string& name)
{
	Mesh mesh = loadMesh(name);
	size_t bound = meshopt_buildMeshletsBound(mesh.indices.size(), 128, 42), count = 0;
	std::vector<meshopt_Meshlet> meshlets(bound);
	std::vector<unsigned int> list(mesh.indices.size());
	std::vector<unsigned char> local(mesh.indices.size());
	std::vector<meshopt_Bounds> bounds(bound);

	std::vector<double> build, finish;
	for (int run = 0; run < 7; ++run)
	{
		auto start = std::chrono::steady_clock::now();
		count = meshopt_buildMeshletsFlex(meshlets.data(), list.data(), local.data(), mesh.indices.data(), mesh.indices.size(),
		    mesh.vertices[0].position, mesh.vertices.size(), sizeof(Vertex), 128, 42, 128, 0.f, 2.f);
		auto built = std::chrono::steady_clock::now();
		for (size_t i = 0; i < count; ++i)
		{
			const meshopt_Meshlet& m = meshlets[i];
			meshopt_optimizeMeshletLevel(&list[m.vertex_offset], m.vertex_count, &local[m.triangle_offset], m.triangle_count, 1);
			bounds[i] = meshopt_computeMeshletBounds(&list[m.vertex_offset], &local[m.triangle_offset], m.triangle_count,
			    mesh.vertices[0].position, mesh.vertices.size(), sizeof(Vertex));
		}
		auto end = std::chrono::steady_clock::now();
		build.push_back(std::chrono::duration<double, std::milli>(built - start).count());
		finish.push_back(std::chrono::duration<double, std::milli>(end - built).count());
	}
	std::sort(build.begin(), build.end());
	std::sort(finish.begin(), finish.end());
	printf("%s: %zu triangles, %zu meshlets, median %.2f ms to build and %.2f ms for order and bounds\n", name.c_str(),
	    mesh.indices.size() / 3, count, build[build.size() / 2], finish[finish.size() / 2]);
}

// Measures the time one thread takes to build the full hierarchy of detail
// levels using vertex normals.
void timeLevels(const std::string& name)
{
	Mesh mesh = loadMesh(name);
	clodMesh input = {};
	input.indices = mesh.indices.data();
	input.index_count = mesh.indices.size();
	input.vertex_count = mesh.vertices.size();
	input.vertex_positions = mesh.vertices[0].position;
	input.vertex_positions_stride = sizeof(Vertex);
	input.vertex_attributes = mesh.vertices[0].normal;
	input.vertex_attributes_stride = sizeof(Vertex);
	input.attribute_weights = kNormalWeights;
	input.attribute_count = 3;

	std::vector<double> times;
	size_t meshlets = 0, levels = 0;
	for (int run = 0; run < 5; ++run)
	{
		auto start = std::chrono::steady_clock::now();
		std::vector<clodGroup> groups;
		meshlets = levels = 0;
		clodBuild(configuration(), input, [&](clodGroup group, const clodCluster* clusters, size_t count)
		    {
			// Include the same conversion to vertex lists and byte-sized local
			// indices that Pecania performs.
			std::vector<unsigned int> list(256);
			std::vector<unsigned char> local(3 * 256);
			for (size_t i = 0; i < count; ++i)
				clodLocalIndices(list.data(), local.data(), clusters[i].indices, clusters[i].index_count);
			groups.push_back(group);
			meshlets += count;
			levels = std::max(levels, size_t(group.depth + 1));
			return int(groups.size()) - 1; });
		std::vector<clodNode> nodes(clodBuildHierarchyBound(groups.size(), 8, levels));
		clodBuildHierarchy(nodes.data(), groups.data(), groups.size(), 8, levels);
		auto end = std::chrono::steady_clock::now();
		times.push_back(std::chrono::duration<double, std::milli>(end - start).count());
	}
	std::sort(times.begin(), times.end());
	printf("%s: %zu triangles, %zu meshlets on %zu levels, median %.2f ms\n", name.c_str(), mesh.indices.size() / 3, meshlets, levels, times[times.size() / 2]);
}

int main(int argc, char** argv)
{
	std::string command = argc > 1 ? argv[1] : "";
	if (command == "statistics" && argc >= 3)
		for (int i = 2; i < argc; ++i)
			statistics(argv[i], true);
	else if (command == "geometry" && argc >= 3)
		for (int i = 2; i < argc; ++i)
			statistics(argv[i], false);
	else if (command == "time" && argc >= 3)
		for (int i = 2; i < argc; ++i)
			timeMeshlets(argv[i]);
	else if (command == "time-levels" && argc >= 3)
		for (int i = 2; i < argc; ++i)
			timeLevels(argv[i]);
	else if (command == "export" && argc == 4)
		writeRaw(loadMesh(argv[2]), argv[3]);
	else if (command == "fixtures" && argc == 3)
	{
		simplifyFixture(argv[2]);
		meshletFixture(argv[2]);
		codecFixture(argv[2]);
	}
	else
		fail("usage: reference statistics|geometry|time|time-levels <mesh>...\n"
		     "       reference export <mesh> <file>\n"
		     "       reference fixtures <folder>");
}
