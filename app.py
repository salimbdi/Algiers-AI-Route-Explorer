"""
Enhanced Streamlit Web Application for Visualizing AI Search Algorithms
Includes Algerian Road Network and Maze Exercise 3 Solver
"""

import streamlit as st
import osmnx as ox
import folium
from folium import plugins
from streamlit_folium import st_folium
import time
import networkx as nx
from search_algorithms import bfs, ucs, astar, dfs

# Page configuration
st.set_page_config(
    page_title="AI Search Algorithms Explorer",
    page_icon="🗺️",
    layout="wide"
)

# Custom CSS for better aesthetics
st.markdown("""
<style>
    .main {
        background-color: #f8f9fa;
    }
    .stButton>button {
        border-radius: 8px;
        transition: all 0.3s;
    }
    .stButton>button:hover {
        transform: scale(1.05);
        box-shadow: 0 4px 10px rgba(0,0,0,0.1);
    }
    .metric-container {
        padding: 20px;
        border-radius: 12px;
        background: white;
        box-shadow: 0 2px 5px rgba(0,0,0,0.05);
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'mode' not in st.session_state:
    st.session_state.mode = "Road Network"
if 'graph' not in st.session_state:
    st.session_state.graph = None
if 'maze_graph' not in st.session_state:
    st.session_state.maze_graph = None
if 'start_node' not in st.session_state:
    st.session_state.start_node = None
if 'goal_node' not in st.session_state:
    st.session_state.goal_node = None
if 'path' not in st.session_state:
    st.session_state.path = None
if 'explored' not in st.session_state:
    st.session_state.explored = []

# --- Maze Exercise 3 Data Init ---
def init_maze():
    G = nx.Graph()
    nodes = ['A', '1', '2', '3', '4', '5', '6', '7', '8', '9', '10', '11', '12', '13', '14', '15', '16', '17', '18', '19', '20', '21', 'B']
    G.add_nodes_from(nodes)
    edges = [
        ('A', '1'), ('1', '2'), ('2', '3'), ('2', '4'), ('3', '5'), ('5', '6'), ('5', '7'),
        ('6', '8'), ('7', '9'), ('4', '10'), ('4', '12'), ('10', '11'), ('12', '13'),
        ('13', '14'), ('14', '17'), ('17', '18'), ('17', '20'), ('18', '19'), ('19', 'B'),
        ('20', '21'), ('21', 'B')
    ]
    for u, v in edges:
        G.add_edge(u, v, length=1.0)
    
    h_table = {
        'A': 8, '1': 6, '2': 6, '3': 6, '4': 7, '5': 4,
        '6': 12, '7': 7, '8': 15, '9': 18, '10': 6, '11': 8,
        '12': 6, '13': 5, '14': 4, '15': 8, '16': 6, '17': 3,
        '18': 5, '19': 5, '20': 2, '21': 1, 'B': 0
    }
    return G, h_table

# --- Main App Logic ---
st.title("🤖 AI Search Algorithms Explorer")
st.markdown("Visualize and compare search techniques on Road Networks and Maze problems.")

# Sidebar for controls
with st.sidebar:
    st.header("⚙️ Configuration")
    
    mode = st.radio("Select Mode", ["Road Network", "Maze Exercise 3"], index=0)
    if mode != st.session_state.mode:
        st.session_state.mode = mode
        st.session_state.start_node = None
        st.session_state.goal_node = None
        st.session_state.path = None
        st.rerun()

    if mode == "Road Network":
        region_options = ["Algiers, Algeria", "Oran, Algeria", "Constantine, Algeria"]
        selected_region = st.selectbox("Select Region", region_options)
        if st.button("Load Map", type="primary"):
            with st.spinner(f"Loading {selected_region}..."):
                G = ox.graph_from_place(selected_region, network_type="drive")
                G = ox.distance.add_edge_lengths(G)
                st.session_state.graph = G
                st.session_state.start_node = None
                st.session_state.goal_node = None
                st.success("Network loaded!")
    else:
        st.info("Maze Exercise 3 Loaded")
        if st.session_state.maze_graph is None:
            G_maze, h_maze = init_maze()
            st.session_state.maze_graph = G_maze
            st.session_state.h_table_maze = h_maze
            st.session_state.start_node = 'A'
            st.session_state.goal_node = 'B'

    st.divider()
    algorithm = st.selectbox("Algorithm", ["BFS", "DFS", "UCS", "A*"], index=3)
    
    if st.button("Run Search", type="primary", disabled=st.session_state.start_node is None):
        with st.spinner(f"Calculating path using {algorithm}..."):
            start_time = time.time()
            G_to_use = st.session_state.maze_graph if mode == "Maze Exercise 3" else st.session_state.graph
            
            if mode == "Maze Exercise 3":
                start_n = st.session_state.start_node
                goal_n = st.session_state.goal_node
                if algorithm == "BFS":
                    path, explored, cost = bfs(G_to_use, start_n, goal_n)
                elif algorithm == "DFS":
                    path, explored, cost = dfs(G_to_use, start_n, goal_n)
                elif algorithm == "UCS":
                    path, explored, cost = ucs(G_to_use, start_n, goal_n)
                else: # A*
                    path, explored, cost = astar(G_to_use, start_n, goal_n, h_table=st.session_state.h_table_maze)
            else:
                if algorithm == "BFS":
                    path, explored, cost = bfs(G_to_use, st.session_state.start_node, st.session_state.goal_node)
                elif algorithm == "DFS":
                    path, explored, cost = dfs(G_to_use, st.session_state.start_node, st.session_state.goal_node)
                elif algorithm == "UCS":
                    path, explored, cost = ucs(G_to_use, st.session_state.start_node, st.session_state.goal_node)
                else: # A*
                    path, explored, cost = astar(G_to_use, st.session_state.start_node, st.session_state.goal_node)
            
            st.session_state.path = path
            st.session_state.explored = explored
            st.session_state.path_cost = cost
            st.session_state.exec_time = (time.time() - start_time) * 1000

# --- MAIN DISPLAY AREA ---
if mode == "Maze Exercise 3":
    st.subheader("🏁 Maze Visual Simulation")
    
    # Maze Grid Visualization using columns
    # Layout from image trace
    maze_layout = [
        ['8', None, '9', None, '11', None, None, None, '18', '19', None , 'B'],
        [' ', None, ' ', None, '10', '12', '13', None, ' ', None, None , ' '],
        ['6', '5', '7', None, ' ',   None, '14', ' ', '17', None,  None , ' '],
        [None, ' ', None, None, ' ', None,  ' ', None, ' ', None, None , ' '],
        [None, '3', ' ', '2', '4',   None,  ' ', None, '20', ' ', ' ' , '21'],
        [None, None, None, ' ', None, None, ' ', None, None, None, None , None],
        ['A', ' ', ' ', '1', None,   None, '15', ' ', ' ', ' ',   ' ' , '16']
    ]
    
    # Render Maze
    for row_idx, row in enumerate(maze_layout):
        cols = st.columns(len(row))
        for col_idx, cell in enumerate(row):
            if cell:
                # Color code
                style = "border: 2px solid #ddd; padding: 10px; text-align: center; border-radius: 8px;"
                if cell == st.session_state.start_node:
                    style += "background: #d4edda; border-color: #28a745;"
                elif cell == st.session_state.goal_node:
                    style += "background: #f8d7da; border-color: #dc3545;"
                
                if st.session_state.path and cell in st.session_state.path:
                    style += "background: #cce5ff; border: 2px solid #007bff; font-weight: bold;"
                elif st.session_state.explored and cell in st.session_state.explored:
                    style += "background: #fff3cd;"
                
                cols[col_idx].markdown(f"<div style='{style}'>{cell}</div>", unsafe_allow_html=True)
            else:
                cols[col_idx].markdown("<div style='background: #343a40; height: 100%; min-height: 40px; border-radius: 4px;'></div>", unsafe_allow_html=True)
    
    st.markdown("### 🧬 Legend")
    cols = st.columns(4)
    cols[0].info("🟢 Start")
    cols[1].error("🔴 Goal")
    cols[2].warning("🟡 Explored")
    cols[3].success("🔵 Optimal Path")

elif st.session_state.graph:
    G = st.session_state.graph
    # Find center
    nodes = list(G.nodes(data=True))
    c_lat = sum(n[1].get('y',0) for n in nodes)/len(nodes)
    c_lon = sum(n[1].get('x',0) for n in nodes)/len(nodes)
    
    m = folium.Map(location=[c_lat, c_lon], zoom_start=13)
    
    # Add Markers
    if st.session_state.start_node:
        lat, lon = G.nodes[st.session_state.start_node]['y'], G.nodes[st.session_state.start_node]['x']
        folium.Marker([lat, lon], icon=folium.Icon(color='green')).add_to(m)
    if st.session_state.goal_node:
        lat, lon = G.nodes[st.session_state.goal_node]['y'], G.nodes[st.session_state.goal_node]['x']
        folium.Marker([lat, lon], icon=folium.Icon(color='red')).add_to(m)
        
    if st.session_state.path:
        route_coords = [[G.nodes[node]['y'], G.nodes[node]['x']] for node in st.session_state.path]
        folium.PolyLine(route_coords, color="blue", weight=5).add_to(m)
    
    map_data = st_folium(m, height=500, width=1000)
    
    # Handle clicks
    if map_data.get("last_clicked"):
        # Simple nearest node logic
        clat, clon = map_data["last_clicked"]["lat"], map_data["last_clicked"]["lng"]
        # Find nearest
        best_node, best_dist = None, float('inf')
        for node, data in G.nodes(data=True):
            d = ((data['x']-clon)**2 + (data['y']-clat)**2)**0.5
            if d < best_dist:
                best_dist, best_node = d, node
        
        if st.session_state.start_node is None:
            st.session_state.start_node = best_node
            st.rerun()
        elif st.session_state.goal_node is None:
            st.session_state.goal_node = best_node
            st.rerun()

# Results Metrics
if st.session_state.path is not None:
    st.divider()
    st.header("📊 Performance Metrics")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Path Cost", f"{st.session_state.path_cost:.2f}")
    m2.metric("Nodes Explored", len(st.session_state.explored))
    m3.metric("Nodes in Path", len(st.session_state.path))
    m4.metric("Exec Time", f"{st.session_state.exec_time:.2f} ms")
    
    with st.expander("📝 Solution Path"):
        st.write(" → ".join(map(str, st.session_state.path)))
    with st.expander("🔍 Explored Nodes Order"):
        st.write(" → ".join(map(str, st.session_state.explored)))

# Instructions
if not st.session_state.graph and mode == "Road Network":
    st.info("👈 Use the sidebar to load a road network map.")
elif mode == "Maze Exercise 3" and st.session_state.path is None:
    st.info("👈 Select an algorithm and click 'Run Search' to see the robot's solution for the maze.")
