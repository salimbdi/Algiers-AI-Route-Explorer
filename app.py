"""
Streamlit Web Application for Visualizing AI Search Algorithms
on Algerian Road Networks using OSMnx and Folium
"""

import streamlit as st
import osmnx as ox
import folium
from folium import plugins
from streamlit_folium import st_folium
import time
from search_algorithms import bfs, ucs, astar

# Page configuration
st.set_page_config(
    page_title="AI Search Algorithms - Algerian Road Network",
    page_icon="🗺️",
    layout="wide"
)

# Initialize session state
if 'graph' not in st.session_state:
    st.session_state.graph = None
if 'start_node' not in st.session_state:
    st.session_state.start_node = None
if 'goal_node' not in st.session_state:
    st.session_state.goal_node = None
if 'start_coords' not in st.session_state:
    st.session_state.start_coords = None
if 'goal_coords' not in st.session_state:
    st.session_state.goal_coords = None
if 'path' not in st.session_state:
    st.session_state.path = None
if 'map' not in st.session_state:
    st.session_state.map = None

# Title
st.title("🗺️ AI Search Algorithms on Algerian Road Networks")
st.markdown("Visualize BFS, UCS, and A* algorithms on real road networks")


@st.cache_resource
def load_graph(region):
    """
    Load and prepare OSMnx graph for the selected region
    
    Args:
        region: String name of the region (e.g., "Algiers, Algeria")
    
    Returns:
        G: NetworkX graph with edge lengths
    """
    G = ox.graph_from_place(region, network_type="drive")
    G = ox.distance.add_edge_lengths(G)
    return G


def find_nearest_node(G, lon, lat):
    """
    Find the nearest node to given coordinates without requiring scipy/scikit-learn
    Uses simple Euclidean distance calculation
    
    Args:
        G: NetworkX graph
        lon: Longitude coordinate
        lat: Latitude coordinate
    
    Returns:
        nearest_node: Node ID closest to the given coordinates
    """
    min_dist = float('inf')
    nearest_node = None
    
    for node, data in G.nodes(data=True):
        node_lon = data.get('x', 0)
        node_lat = data.get('y', 0)
        
        # Calculate Euclidean distance
        dist = ((node_lon - lon) ** 2 + (node_lat - lat) ** 2) ** 0.5
        
        if dist < min_dist:
            min_dist = dist
            nearest_node = node
    
    return nearest_node


def reset_state():
    """Reset all session state variables"""
    st.session_state.start_node = None
    st.session_state.goal_node = None
    st.session_state.start_coords = None
    st.session_state.goal_coords = None
    st.session_state.path = None
    st.session_state.map = None


def create_map(G, start_node=None, goal_node=None, path=None):
    """
    Create Folium map with road network and route visualization
    
    Args:
        G: NetworkX graph
        start_node: Start node ID (optional)
        goal_node: Goal node ID (optional)
        path: List of node IDs representing the path (optional)
    
    Returns:
        m: Folium map object
    """
    # Get graph center
    if G.number_of_nodes() > 0:
        nodes = list(G.nodes(data=True))
        center_lat = sum(node[1].get('y', 0) for node in nodes) / len(nodes)
        center_lon = sum(node[1].get('x', 0) for node in nodes) / len(nodes)
    else:
        center_lat, center_lon = 36.7538, 3.0588  # Default to Algiers
    
    # Create map
    m = folium.Map(
        location=[center_lat, center_lon],
        zoom_start=12,
        tiles='OpenStreetMap'
    )
    
    # Add full road network (simplified visualization)
    # For performance, we'll add nodes as markers only for start/goal
    # The route will be drawn separately
    
    # Add start marker
    if start_node is not None and start_node in G.nodes:
        start_lat = G.nodes[start_node].get('y')
        start_lon = G.nodes[start_node].get('x')
        folium.Marker(
            [start_lat, start_lon],
            popup=f"Start Node: {start_node}",
            icon=folium.Icon(color='green', icon='play', prefix='fa'),
            tooltip="Start"
        ).add_to(m)
    
    # Add goal marker
    if goal_node is not None and goal_node in G.nodes:
        goal_lat = G.nodes[goal_node].get('y')
        goal_lon = G.nodes[goal_node].get('x')
        folium.Marker(
            [goal_lat, goal_lon],
            popup=f"Goal Node: {goal_node}",
            icon=folium.Icon(color='red', icon='flag', prefix='fa'),
            tooltip="Goal"
        ).add_to(m)
    
    # Add route if path exists
    if path and len(path) > 1:
        try:
            route_map = ox.plot_route_folium(G, path, route_map=m, color='blue', weight=5)
            m = route_map
        except Exception as e:
            st.warning(f"Could not plot route: {str(e)}")
            # Fallback: draw route manually
            route_coords = []
            for node in path:
                if node in G.nodes:
                    lat = G.nodes[node].get('y')
                    lon = G.nodes[node].get('x')
                    if lat and lon:
                        route_coords.append([lat, lon])
            
            if len(route_coords) > 1:
                folium.PolyLine(
                    route_coords,
                    color='blue',
                    weight=5,
                    opacity=0.7,
                    tooltip="Route"
                ).add_to(m)
    
    return m


# Sidebar for controls
with st.sidebar:
    st.header("⚙️ Controls")
    
    # Region selection
    region_options = [
        "Algiers, Algeria",
        "Oran, Algeria",
        "Constantine, Algeria",
        "Béjaïa, Algeria"
    ]
    selected_region = st.selectbox(
        "Select Region",
        region_options,
        index=0
    )
    
    # Load graph button
    if st.button("Load Road Network", type="primary"):
        with st.spinner(f"Loading road network for {selected_region}..."):
            try:
                st.session_state.graph = load_graph(selected_region)
                st.session_state.start_node = None
                st.session_state.goal_node = None
                st.session_state.start_coords = None
                st.session_state.goal_coords = None
                st.session_state.path = None
                st.success(f"Road network loaded! Nodes: {st.session_state.graph.number_of_nodes()}, Edges: {st.session_state.graph.number_of_edges()}")
            except Exception as e:
                st.error(f"Error loading graph: {str(e)}")
    
    st.divider()
    
    # Algorithm selection
    algorithm = st.selectbox(
        "Select Algorithm",
        ["BFS", "UCS", "A*"],
        index=1
    )
    
    # Run search button
    run_search = st.button("Run Search", type="primary", disabled=st.session_state.graph is None or st.session_state.start_node is None or st.session_state.goal_node is None)
    
    st.divider()
    
    # Reset button
    if st.button("Reset", type="secondary"):
        reset_state()
        st.rerun()
    
    # Display current status
    st.markdown("### Status")
    if st.session_state.graph is None:
        st.info("⚠️ Please load a road network")
    elif st.session_state.start_node is None:
        st.info("📍 Click on map to set start node")
    elif st.session_state.goal_node is None:
        st.info("📍 Click on map to set goal node")
    else:
        st.success("✅ Ready to run search!")


# Main content area
if st.session_state.graph is not None:
    G = st.session_state.graph
    
    # Create map
    m = create_map(
        G,
        st.session_state.start_node,
        st.session_state.goal_node,
        st.session_state.path
    )
    
    # Display map and handle clicks
    map_data = st_folium(
        m,
        width=None,
        height=600,
        returned_objects=["last_clicked"]
    )
    
    # Handle map clicks
    if map_data["last_clicked"] is not None:
        click_lat = map_data["last_clicked"]["lat"]
        click_lon = map_data["last_clicked"]["lng"]
        
        # Check if this is a new click (different from stored coordinates)
        is_new_click = True
        if st.session_state.start_coords is not None:
            if abs(click_lat - st.session_state.start_coords[0]) < 0.0001 and abs(click_lon - st.session_state.start_coords[1]) < 0.0001:
                is_new_click = False
        if is_new_click and st.session_state.goal_coords is not None:
            if abs(click_lat - st.session_state.goal_coords[0]) < 0.0001 and abs(click_lon - st.session_state.goal_coords[1]) < 0.0001:
                is_new_click = False
        
        if is_new_click:
            # Find nearest node using custom function (no scipy/scikit-learn needed)
            nearest_node = find_nearest_node(G, click_lon, click_lat)
            
            if st.session_state.start_node is None:
                st.session_state.start_node = nearest_node
                st.session_state.start_coords = (click_lat, click_lon)
                st.success(f"Start node set: {nearest_node}")
                st.rerun()
            elif st.session_state.goal_node is None:
                if nearest_node != st.session_state.start_node:
                    st.session_state.goal_node = nearest_node
                    st.session_state.goal_coords = (click_lat, click_lon)
                    st.success(f"Goal node set: {nearest_node}")
                    st.rerun()
                else:
                    st.warning("Goal node cannot be the same as start node!")
    
    # Run search algorithm
    if run_search and st.session_state.start_node is not None and st.session_state.goal_node is not None:
        with st.spinner(f"Running {algorithm}..."):
            start_time = time.time()
            
            # Run selected algorithm
            if algorithm == "BFS":
                path, expanded_nodes, path_cost = bfs(G, st.session_state.start_node, st.session_state.goal_node)
            elif algorithm == "UCS":
                path, expanded_nodes, path_cost = ucs(G, st.session_state.start_node, st.session_state.goal_node)
            elif algorithm == "A*":
                path, expanded_nodes, path_cost = astar(G, st.session_state.start_node, st.session_state.goal_node)
            
            execution_time = time.time() - start_time
            
            # Store results
            st.session_state.path = path
            
            # Display results
            st.divider()
            st.header("📊 Search Results")
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric("Path Length", f"{path_cost:.2f} m" if path_cost != float('inf') else "No path found")
            
            with col2:
                st.metric("Expanded Nodes", expanded_nodes)
            
            with col3:
                st.metric("Execution Time", f"{execution_time*1000:.2f} ms")
            
            if path and len(path) > 0:
                st.success(f"✅ Path found with {len(path)} nodes!")
                # Rerun to update map with route
                st.rerun()
            else:
                st.error("❌ No path found between start and goal nodes")
    
    # Display graph statistics
    with st.expander("📈 Graph Statistics"):
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Nodes", G.number_of_nodes())
        with col2:
            st.metric("Edges", G.number_of_edges())
        with col3:
            st.metric("Region", selected_region)
        
        if st.session_state.start_node is not None:
            st.info(f"Start Node: {st.session_state.start_node}")
        if st.session_state.goal_node is not None:
            st.info(f"Goal Node: {st.session_state.goal_node}")

else:
    # Initial state - show instructions
    st.info("👈 Please select a region and click 'Load Road Network' to begin")
    
    st.markdown("""
    ### How to use:
    1. **Select a region** from the dropdown (Algiers, Oran, or Constantine)
    2. **Click "Load Road Network"** to download and load the road network
    3. **Click on the map** to set the start node (green marker)
    4. **Click again** to set the goal node (red marker)
    5. **Select an algorithm** (BFS, UCS, or A*)
    6. **Click "Run Search"** to visualize the path
    7. **Use "Reset"** to clear selections and start over
    """)

