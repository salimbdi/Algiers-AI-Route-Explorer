"""
Search Algorithms Implementation for Road Network Navigation
Based on original implementations from Google Colab
Implements BFS, DFS, UCS, and A* algorithms for finding paths in OSMnx graphs
"""

from math import sqrt


def bfs(G, start, goal):
    """
    Breadth-First Search algorithm
    
    Args:
        G: NetworkX graph
        start: Start node ID
        goal: Goal node ID
    
    Returns:
        path: List of node IDs from start to goal (empty if no path found)
        visited: List of nodes in the order they were expanded
        path_cost: Total cost of the path (sum of edge lengths)
    """
    if start == goal:
        return [start], [start], 0.0
    
    visited = []
    queue = [[start]]

    while queue:
        path = queue.pop(0)
        node = path[-1]

        if node in visited:
            continue

        visited.append(node)

        if node == goal:
            # Calculate path cost
            path_cost = 0.0
            for i in range(len(path) - 1):
                edge_data = G.get_edge_data(path[i], path[i + 1])
                if edge_data:
                    if isinstance(edge_data, dict) and (0 in edge_data or any(isinstance(k, int) for k in edge_data.keys())): 
                         min_length = min(data.get('length', 1.0) if isinstance(data, dict) else 1.0 for data in edge_data.values())
                    else:
                         min_length = edge_data.get('length', 1.0) if isinstance(edge_data, dict) else 1.0
                    path_cost += min_length
            return path, visited, path_cost

        for neighbor in G.neighbors(node):
            if neighbor not in path:
                new_path = list(path)
                new_path.append(neighbor)
                queue.append(new_path)

    return [], visited, float('inf')


def ucs(G, start, goal):
    """
    Uniform Cost Search algorithm
    
    Args:
        G: NetworkX graph
        start: Start node ID
        goal: Goal node ID
    
    Returns:
        path: List of node IDs from start to goal (empty if no path found)
        visited: List of nodes in the order they were expanded
        path_cost: Total cost of the path (sum of edge lengths)
    """
    if start == goal:
        return [start], [start], 0.0
    
    visited = []
    queue = [[(start, 0)]]

    while queue:
        queue.sort(key=lambda path: sum(cost for (_, cost) in path))
        path = queue.pop(0)
        node = path[-1][0]

        if node in visited:
            continue

        visited.append(node)

        if node == goal:
            route = [node for (node, _) in path]
            path_cost = sum(cost for (_, cost) in path)
            return route, visited, path_cost

        for neighbor in G.neighbors(node):
            edge_data = G.get_edge_data(node, neighbor)
            if edge_data:
                if isinstance(edge_data, dict) and (0 in edge_data or any(isinstance(k, int) for k in edge_data.keys())):
                    min_length = min(data.get('length', 1.0) if isinstance(data, dict) else 1.0 for data in edge_data.values())
                else:
                    min_length = edge_data.get('length', 1.0) if isinstance(edge_data, dict) else 1.0

                new_path = list(path)
                new_path.append((neighbor, min_length))
                queue.append(new_path)

    return [], visited, float('inf')


def dfs(G, start, goal):
    """
    Depth-First Search algorithm
    
    Args:
        G: NetworkX graph
        start: Start node ID
        goal: Goal node ID
    
    Returns:
        path: List of node IDs from start to goal (empty if no path found)
        visited: List of nodes in the order they were expanded
        path_cost: Total cost of the path (sum of edge lengths)
    """
    if start == goal:
        return [start], [start], 0.0
    
    visited = []
    stack = [[start]]

    while stack:
        path = stack.pop()
        node = path[-1]

        if node in visited:
            continue

        visited.append(node)

        if node == goal:
            path_cost = 0.0
            for i in range(len(path) - 1):
                edge_data = G.get_edge_data(path[i], path[i + 1])
                if edge_data:
                    if isinstance(edge_data, dict) and (0 in edge_data or any(isinstance(k, int) for k in edge_data.keys())): 
                         min_length = min(data.get('length', 1.0) if isinstance(data, dict) else 1.0 for data in edge_data.values())
                    else:
                         min_length = edge_data.get('length', 1.0) if isinstance(edge_data, dict) else 1.0
                    path_cost += min_length
            return path, visited, path_cost

        for neighbor in reversed(list(G.neighbors(node))):
            if neighbor not in path:
                new_path = list(path)
                new_path.append(neighbor)
                stack.append(new_path)

    return [], visited, float('inf')


def astar(G, start, goal, h_table=None):
    """
    A* Search algorithm
    
    Args:
        G: NetworkX graph
        start: Start node ID
        goal: Goal node ID
        h_table: Optional dict mapping node ID to heuristic cost.
    
    Returns:
        path: List of node IDs from start to goal (empty if no path found)
        visited: List of nodes in the order they were expanded
        path_cost: Total cost of the path (sum of edge lengths)
    """
    if start == goal:
        return [start], [start], 0.0
    
    if h_table is None:
        goal_data = G.nodes[goal]
        goal_x, goal_y = goal_data.get('x', 0), goal_data.get('y', 0)
        h_table = {}
        for node, data in G.nodes(data=True):
            x1, y1 = data.get('x', 0), data.get('y', 0)
            h_table[node] = sqrt((x1 - goal_x)**2 + (y1 - goal_y)**2)
    
    graph_dict = {}
    for u, v, data in G.edges(data=True):
        if u not in graph_dict:
            graph_dict[u] = []
        cost = data.get('length', 1.0) if isinstance(data, dict) else 1.0
        graph_dict[u].append((v, cost))
    
    for node in G.nodes:
        if node not in graph_dict:
            graph_dict[node] = []
    
    def path_f_cost(path):
        g_cost = sum(cost for (_, cost) in path)
        last_node = path[-1][0]
        return g_cost + h_table.get(last_node, 0)
    
    visited = []
    queue = [[(start, 0)]]

    while queue:
        queue.sort(key=path_f_cost)
        path = queue.pop(0)
        node = path[-1][0]

        if node in visited:
            continue

        visited.append(node)

        if node == goal:
            route = [node for (node, _) in path]
            path_cost = sum(cost for (_, cost) in path)
            return route, visited, path_cost

        for neighbor, cost in graph_dict.get(node, []):
            if neighbor not in [p[0] for p in path]:
                new_path = list(path)
                new_path.append((neighbor, cost))
                queue.append(new_path)

    return [], visited, float('inf')
