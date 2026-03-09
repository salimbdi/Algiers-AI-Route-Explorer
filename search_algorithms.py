"""
Search Algorithms Implementation for Road Network Navigation
Based on original implementations from Google Colab
Implements BFS, UCS, and A* algorithms for finding paths in OSMnx graphs
"""

from math import sqrt


def bfs(G, start, goal):
    """
    Breadth-First Search algorithm
    Based on original Colab implementation
    
    Args:
        G: NetworkX graph (OSMnx road network)
        start: Start node ID
        goal: Goal node ID
    
    Returns:
        path: List of node IDs from start to goal (empty if no path found)
        expanded_nodes: Number of nodes expanded during search
        path_cost: Total cost of the path (sum of edge lengths)
    """
    if start == goal:
        return [start], 1, 0.0
    
    visited = set()
    queue = [[start]]
    expanded_nodes = 0

    while queue:
        path = queue.pop(0)
        node = path[-1]

        if node in visited:
            continue

        visited.add(node)
        expanded_nodes += 1

        if node == goal:
            # Calculate path cost
            path_cost = 0.0
            for i in range(len(path) - 1):
                edge_data = G.get_edge_data(path[i], path[i + 1])
                if edge_data:
                    # For MultiDiGraph, take minimum length if multiple edges exist
                    min_length = min(edge_data[key].get('length', 0.0) for key in edge_data)
                    path_cost += min_length
            return path, expanded_nodes, path_cost

        for neighbor in G.neighbors(node):
            if neighbor not in path:
                new_path = list(path)
                new_path.append(neighbor)
                queue.append(new_path)

    # No path found
    return [], expanded_nodes, float('inf')


def ucs(G, start, goal):
    """
    Uniform Cost Search algorithm
    Based on original Colab implementation
    
    Args:
        G: NetworkX graph (OSMnx road network)
        start: Start node ID
        goal: Goal node ID
    
    Returns:
        path: List of node IDs from start to goal (empty if no path found)
        expanded_nodes: Number of nodes expanded during search
        path_cost: Total cost of the path (sum of edge lengths)
    """
    if start == goal:
        return [start], 1, 0.0
    
    visited = set()
    queue = [[(start, 0)]]
    expanded_nodes = 0

    while queue:
        # Sort by total path length
        queue.sort(key=lambda path: sum(cost for (_, cost) in path))

        path = queue.pop(0)
        node = path[-1][0]

        if node in visited:
            continue

        visited.add(node)
        expanded_nodes += 1

        if node == goal:
            # Extract node IDs from path
            route = [node for (node, _) in path]
            # Calculate total path cost
            path_cost = sum(cost for (_, cost) in path)
            return route, expanded_nodes, path_cost

        # Iterate over neighbors
        for neighbor in G.neighbors(node):
            # For MultiDiGraph, take shortest edge if multiple exist
            edge_data = G.get_edge_data(node, neighbor)
            if edge_data:
                min_length = min(
                    edge_data[key].get('length', 0.0) for key in edge_data
                )

                new_path = list(path)
                new_path.append((neighbor, min_length))
                queue.append(new_path)

    # No path found
    return [], expanded_nodes, float('inf')


def astar(G, start, goal):
    """
    A* Search algorithm with Euclidean distance heuristic
    Based on original Colab implementation
    
    Args:
        G: NetworkX graph (OSMnx road network)
        start: Start node ID
        goal: Goal node ID
    
    Returns:
        path: List of node IDs from start to goal (empty if no path found)
        expanded_nodes: Number of nodes expanded during search
        path_cost: Total cost of the path (sum of edge lengths)
    """
    if start == goal:
        return [start], 1, 0.0
    
    # Prepare node positions for heuristic
    position = {node: (data.get('x', 0), data.get('y', 0)) for node, data in G.nodes(data=True)}
    
    # Convert OSMnx graph to adjacency dict compatible with original A* code
    graph_dict = {}
    for u, v, k, data in G.edges(keys=True, data=True):
        if u not in graph_dict:
            graph_dict[u] = []
        graph_dict[u].append((v, data.get('length', 0.0)))
    
    # Ensure all nodes from G are in graph_dict even if they have no outgoing edges
    for node in G.nodes:
        if node not in graph_dict:
            graph_dict[node] = []
    
    # Build heuristic table
    h_table = {}
    goal_x, goal_y = position[goal]
    for node in G.nodes:
        x1, y1 = position[node]
        x2, y2 = goal_x, goal_y
        h_table[node] = sqrt((x1 - x2)**2 + (y1 - y2)**2)
    
    # Path f_cost calculation function
    def path_f_cost(path):
        g_cost = 0
        for (node, cost) in path:
            g_cost += cost
        last_node = path[-1][0]
        h_cost = h_table.get(last_node, 0)
        return g_cost + h_cost
    
    # A* search function
    visited = []
    queue = [[(start, 0)]]
    expanded_nodes = 0

    while queue:
        queue.sort(key=path_f_cost)
        path = queue.pop(0)
        node = path[-1][0]

        if node in visited:
            continue

        visited.append(node)
        expanded_nodes += 1

        if node == goal:
            # Extract node IDs from path
            route = [node for (node, _) in path]
            # Calculate total path cost (g_cost)
            path_cost = sum(cost for (_, cost) in path)
            return route, expanded_nodes, path_cost

        for (neighbor, cost) in graph_dict.get(node, []):
            # Check if neighbor is already in the current path to avoid immediate cycles
            if neighbor not in [p[0] for p in path]:
                new_path = list(path)
                new_path.append((neighbor, cost))
                queue.append(new_path)

    # No path found
    return [], expanded_nodes, float('inf')
