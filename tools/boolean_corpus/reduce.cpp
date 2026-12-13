// Offline fixture preparation only. No CGAL dependency in MopMesh.
#include <CGAL/Exact_predicates_inexact_constructions_kernel.h>
#include <CGAL/Surface_mesh.h>
#include <CGAL/Polygon_mesh_processing/border.h>
#include <CGAL/Polygon_mesh_processing/manifoldness.h>
#include <CGAL/Polygon_mesh_processing/orientation.h>
#include <CGAL/Polygon_mesh_processing/repair.h>
#include <CGAL/Polygon_mesh_processing/self_intersections.h>
#include <CGAL/Polygon_mesh_processing/triangulate_hole.h>
#include <CGAL/Surface_mesh_simplification/edge_collapse.h>
#include <CGAL/Surface_mesh_simplification/Policies/Edge_collapse/Bounded_normal_change_filter.h>
#include <CGAL/Surface_mesh_simplification/Policies/Edge_collapse/Face_count_stop_predicate.h>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

using Mesh = CGAL::Surface_mesh<CGAL::Exact_predicates_inexact_constructions_kernel::Point_3>;
namespace PMP = CGAL::Polygon_mesh_processing;
namespace SMS = CGAL::Surface_mesh_simplification;

bool solid(const Mesh &m) {
    std::vector<Mesh::Halfedge_index> bad;
    PMP::non_manifold_vertices(m, std::back_inserter(bad));
    return bad.empty() && CGAL::is_closed(m) && !PMP::does_self_intersect(m)
           && PMP::is_outward_oriented(m) && PMP::does_bound_a_volume(m);
}

int main(int argc, char **argv) {
    Mesh m;
    // CGAL's OFF reader seeks back after inspecting the header.
    std::stringstream input;
    input << std::cin.rdbuf();
    if (argc != 3 || !CGAL::IO::read_OFF(input, m) || m.is_empty() || !CGAL::is_triangle_mesh(m))
        return 1;
    PMP::remove_isolated_vertices(m);
    m.collect_garbage();
    std::vector<Mesh::Halfedge_index> holes;
    PMP::extract_boundary_cycles(m, std::back_inserter(holes));
    if (holes.size() != std::stoul(argv[1]))
        return 2;
    for (auto h : holes)
        PMP::triangulate_hole(m, h);
    if (!solid(m))
        return 3;
    auto target = std::stoul(argv[2]);
    if (target && num_faces(m) > target) {
        SMS::edge_collapse(m, SMS::Face_count_stop_predicate<Mesh>(target + 1),
                           CGAL::parameters::filter(SMS::Bounded_normal_change_filter<>()));
        m.collect_garbage();
        if (num_faces(m) != target || !solid(m))
            return 4;
    }
    std::cout.precision(17);
    std::cout << m;
    return std::cout ? 0 : 5;
}
