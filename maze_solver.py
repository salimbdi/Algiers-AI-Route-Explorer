import networkx as nx
from search_algorithms import bfs, dfs, ucs, astar

def solve_maze():
    # 1. Create the graph
    G = nx.Graph()
    
    # Define nodes
    nodes = ['A', '1', '2', '3', '4', '5', '6', '7', '8', '9', '10', '11', '12', '13', '14', '15', '16', '17', '18', '19', '20', '21', 'B']
    G.add_nodes_from(nodes)
    
    # Define edges (all cost 1 as per problem)
    edges = [
        ('A', '1'),
        ('1', '2'),
        ('2', '3'),
        ('2', '4'),
        ('3', '5'),
        ('5', '6'),
        ('5', '7'),
        ('6', '8'),
        ('7', '9'),
        ('4', '10'),
        ('4', '12'),
        ('10', '11'),
        ('12', '13'),
        ('13', '14'),
        ('14', '17'),
        ('17', '18'),
        ('17', '20'),
        ('18', '19'),
        ('20', '21'),
        ('21', 'B')
    ]
    
    # 15 and 16 seem isolated based on visual inspection, but mentioned in table
    # Adding them as isolated nodes for now.
    
    for u, v in edges:
        G.add_edge(u, v, length=1.0)
    
    # 2. Heuristic table from the image
    h_table = {
        'A': 8, '1': 6, '2': 6, '3': 6, '4': 7, '5': 4,
        '6': 12, '7': 7, '8': 15, '9': 18, '10': 6, '11': 8,
        '12': 6, '13': 5, '14': 4, '15': 8, '16': 6, '17': 3,
        '18': 5, '19': 5, '20': 2, '21': 1, 'B': 0
    }
    
    start_node = 'A'
    goal_node = 'B'
    
    print("--- Solving Maze Problem ---")
    print(f"Start: {start_node}, Goal: {goal_node}\n")
    
    # Search algorithms
    algorithms = [
        ("BFS", bfs),
        ("DFS", dfs),
        ("UCS", ucs)
    ]
    
    for name, func in algorithms:
        path, explored, cost = func(G, start_node, goal_node)
        print(f"Algorithm: {name}")
        print(f"  Solution Path: {' -> '.join(path) if path else 'No path'}")
        print(f"  Explored Path: {' -> '.join(explored)}")
        print(f"  Nodes expanded: {len(explored)}")
        print(f"  Path cost: {cost}")
        print("-" * 30)
        
    # A* algorithm
    path, explored, cost = astar(G, start_node, goal_node, h_table=h_table)
    print("Algorithm: A*")
    print(f"  Solution Path: {' -> '.join(path) if path else 'No path'}")
    print(f"  Explored Path: {' -> '.join(explored)}")
    print(f"  Nodes expanded: {len(explored)}")
    print(f"  Path cost: {cost}")
    print("-" * 30)

    # 3. Visual Representation (Question 5)
    # Using a simple grid-based layout for visualization
    pos = {
        'A': (0, 0), '1': (1,0), 
        '2': (1,1), '3': (0,1), '4': (2,1),
        '5': (0,2), '6': (-1,2), '7': (1,2),
        '8': (-1,3), '9': (1,3),
        '10': (2,2), '11': (2,3),
        '12': (3,1), '13': (4,1), '14': (5,1),
        '17': (6,1), '18': (6,2), '19': (7,2),
        '20': (6,0), '21': (7,0),
        'B': (8,1),
        '15': (4,0), '16': (8,0) # Placed arbitrarily
    }
    
    # Since matplotlib is not available, I'll print a textual grid or summary
    print("\nVisual Representation of states (approximate grid):")
    grid = [
        ["(8)", " ", "(9)", " ", "(11)", " ", " ", " ", " "],
        ["(6)", "(5)", "(7)", " ", "(10)", " ", "(18)", "(19)", " "],
        ["(3)", "(2)", "(4)", "(12)", "(13)", "(14)", "(17)", " ", "(B)"],
        ["(A)", "(1)", " ", " ", "(15)", " ", "(20)", "(21)", "(16)"]
    ]
    for row in grid:
        print("  ".join(row))

    print(f"\nOptimal path found by A*: {' -> '.join(path)}")

if __name__ == "__main__":
    solve_maze()
