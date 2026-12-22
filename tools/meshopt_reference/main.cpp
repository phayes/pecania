// Records what meshoptimizer produces, for comparison with Pecania's port.
// See README.md in this folder for how to build and run it.
#include "meshes.h"

#include "meshoptimizer.h"

#define CLUSTERLOD_IMPLEMENTATION
#include "clusterlod.h"

#include <algorithm>
#include <cfloat>
#include <cstring>

namespace
{

const float kNormalWeights[3] = {0.5f, 0.5f, 0.5f};

// The hierarchy settings Pecania uses. Permissive mode only retries a stuck group.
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

// Total length of edges that separate two meshlets or end the surface. Each counts once.
double borderLength(const Mesh& mesh, const std::vector<const Cluster*>& clusters)
{
	std::vector<unsigned int> remap(mesh.vertices.size());
	meshopt_generatePositionRemap(remap.data(), mesh.vertices[0].position, mesh.vertices.size(), sizeof(Vertex));

	struct Side
	{
		unsigned int a, b, cluster;
	};
	std::vector<Side> sides;
	for (size_t c = 0; c < clusters.size(); ++c)
	{
		const std::vector<unsigned int>& tri = clusters[c]->indices;
		for (size_t i = 0; i < tri.size(); i += 3)
			for (int k = 0; k < 3; ++k)
			{
				unsigned int a = remap[tri[i + k]], b = remap[tri[i + (k + 1) % 3]];
				sides.push_back({std::min(a, b), std::max(a, b), unsigned(c)});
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
	printf("level  groups  meshlets  triangles  tri/meshlet  vert/meshlet  border  final triangles  largest error\n");
	for (int level = 0; level <= depth; ++level)
	{
		std::vector<const Cluster*> clusters;
		size_t count = 0, triangles = 0, vertices = 0, final = 0;
		float error = 0;
		for (const Group& group : groups)
			if (group.depth == level)
			{
				count++;
				for (const Cluster& cluster : group.clusters)
				{
					clusters.push_back(&cluster);
					triangles += cluster.indices.size() / 3;
					vertices += cluster.vertices;
					final += group.bounds.error == FLT_MAX ? cluster.indices.size() / 3 : 0;
				}
				if (group.bounds.error != FLT_MAX)
					error = std::max(error, group.bounds.error);
			}
		printf("%5d  %6zu  %8zu  %9zu  %11.1f  %12.1f  %6.1f  %15zu  %g\n", level, count, clusters.size(), triangles,
		    double(triangles) / clusters.size(), double(vertices) / clusters.size(), borderLength(mesh, clusters), final, error);
	}

	// Count the triangles drawn when the same error is allowed everywhere.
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

// Simplification results without attributes. The README describes the packing.
void simplifyFixture(const std::string& folder)
{
	std::vector<unsigned int> cases, points, corners, locks, kinds;
	// Vertices with x above `lock_above` must not move.
	auto add = [&](const Mesh& mesh, float ratio, float lock_above)
	{
		size_t n = mesh.vertices.size();
		std::vector<unsigned char> locked(n);
		for (size_t i = 0; i < n; ++i)
			locked[i] = mesh.vertices[i].position[0] > lock_above ? meshopt_SimplifyVertex_Lock : 0;

		size_t target = size_t(mesh.indices.size() / 3 * ratio) * 3;
		std::vector<unsigned int> out(mesh.indices.size());
		float error = 0;
		size_t count = meshopt_simplifyWithAttributes(out.data(), mesh.indices.data(), mesh.indices.size(), mesh.vertices[0].position, n, sizeof(Vertex),
		    nullptr, 0, nullptr, 0, locked.data(), target, FLT_MAX, meshopt_SimplifySparse | meshopt_SimplifyErrorAbsolute, &error);

		// With no work to do, the debug option returns each corner's vertex kind.
		std::vector<unsigned int> tagged(mesh.indices.size());
		size_t same = meshopt_simplifyWithAttributes(tagged.data(), mesh.indices.data(), mesh.indices.size(), mesh.vertices[0].position, n, sizeof(Vertex),
		    nullptr, 0, nullptr, 0, locked.data(), mesh.indices.size(), FLT_MAX, 1 << 30, nullptr);
		if (same != mesh.indices.size())
			fail("Expected no simplification while reading vertex kinds");

		for (unsigned int word : {unsigned(points.size() / 3), unsigned(n), unsigned(corners.size()), unsigned(mesh.indices.size()), unsigned(target), unsigned(count), bits(error), 0u})
			cases.push_back(word);
		std::vector<unsigned int> kind(n, ~0u);
		for (size_t i = 0; i < tagged.size(); ++i)
			kind[mesh.indices[i]] = (tagged[i] >> 28) & 7;
		for (size_t i = 0; i < n; ++i)
		{
			for (float x : mesh.vertices[i].position)
				points.push_back(bits(x));
			locks.push_back(locked[i] ? 1 : 0);
			kinds.push_back(kind[i]);
		}
		corners.insert(corners.end(), mesh.indices.begin(), mesh.indices.end());
	};

	for (const char* name : {"flat", "hills", "sphere", "torus", "cube", "cylinder", "pinch", "book", "degenerate"})
		add(loadMesh(name), 0.5f, FLT_MAX);
	add(loadMesh("sphere"), 0.5f, 0.1f);
	add(loadMesh("torus"), 0.5f, 0.1f);
	add(loadMesh("hills"), 0.5f, 8.f);
	for (const char* name : {"flat", "sphere", "cube"})
		add(loadMesh(name), 0.f, FLT_MAX);
	writeFixture(folder + "/simplify.json", {{"cases", cases}, {"points", points}, {"corners", corners}, {"locks", locks}, {"kinds", kinds}});

	printf("case  triangles  target  reached  error\n");
	for (size_t i = 0; i < cases.size(); i += 8)
	{
		float error;
		memcpy(&error, &cases[i + 6], 4);
		printf("%4zu  %9u  %6u  %7u  %g\n", i / 8, cases[i + 3] / 3, cases[i + 4] / 3, cases[i + 5] / 3, error);
	}
}

} // namespace

int main(int argc, char** argv)
{
	std::string command = argc > 1 ? argv[1] : "";
	if (command == "statistics" && argc >= 3)
		for (int i = 2; i < argc; ++i)
			statistics(argv[i], true);
	else if (command == "geometry" && argc >= 3)
		for (int i = 2; i < argc; ++i)
			statistics(argv[i], false);
	else if (command == "export" && argc == 4)
		writeRaw(loadMesh(argv[2]), argv[3]);
	else if (command == "fixtures" && argc == 3)
		simplifyFixture(argv[2]);
	else
		fail("usage: reference statistics|geometry <mesh>...\n"
		     "       reference export <mesh> <file>\n"
		     "       reference fixtures <folder>");
}
