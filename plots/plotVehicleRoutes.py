
import matplotlib.pyplot as plt
import pandas as pd
import json

def load_instance(instance_path):
    with open(instance_path, 'r') as f:
        return json.load(f)

def getCoordinatesDframe(json_instance):
    num_of_cust = json_instance['number_of_clients']
    customer_list = [i for i in range(1, num_of_cust + 1)]
    x_coord_cust = [json_instance[f'customer_{i}']['coordinates']['x'] for i in customer_list]
    y_coord_cust = [json_instance[f'customer_{i}']['coordinates']['y'] for i in customer_list]
    depot_x = [json_instance['depot']['coordinates']['x']]
    depot_y = [json_instance['depot']['coordinates']['y']]
    customer_list = [0] + customer_list
    x_coord_cust = depot_x + x_coord_cust
    y_coord_cust = depot_y + y_coord_cust
    df = pd.DataFrame({"X": x_coord_cust,
                       "Y": y_coord_cust,
                       "customer_list": customer_list
                       })
    return df

def plotSubroute(subroute, dfhere, color):
    """Plot a single subroute"""
    totalSubroute = [0] + subroute + [0]
    subroutelen = len(subroute)
    for i in range(subroutelen + 1):
        firstcust = totalSubroute[0]
        secondcust = totalSubroute[1]
        plt.plot([dfhere.X[firstcust], dfhere.X[secondcust]],
                 [dfhere.Y[firstcust], dfhere.Y[secondcust]], c=color, linewidth=2)
        totalSubroute.pop(0)

def plotRoutes(routes_data, instance_path):
    """Plot all routes from the routes data"""
    # Load the instance
    json_instance = load_instance(instance_path)
    
    # Get coordinates dataframe
    dfhere = getCoordinatesDframe(json_instance)
    
    # Colors for different routes
    colorslist = ["blue", "green", "red", "cyan", "magenta", "yellow", "black", "#ff9999", "#66b3ff", "#99ff99"]
    
    # Create the plot
    plt.figure(figsize=(12, 10))
    
    # Plot all points first
    for i in range(dfhere.shape[0]):
        if i == 0:
            plt.scatter(dfhere.X[i], dfhere.Y[i], c='red', s=300, marker='s', edgecolor='black')
            plt.text(dfhere.X[i], dfhere.Y[i] + 2, "Depot", fontsize=10, ha='center', weight='bold')
        else:
            plt.scatter(dfhere.X[i], dfhere.Y[i], c='orange', s=100, edgecolor='black')
            plt.text(dfhere.X[i], dfhere.Y[i] + 1, f'{i}', fontsize=8, ha='center')
    
    # Plot each route
    for route_idx, route in enumerate(routes_data['routes']):
        if route:  # Only plot non-empty routes
            # Convert string IDs to integers for indexing
            subroute = [int(customer_id) for customer_id in route]
            color = colorslist[route_idx % len(colorslist)]
            plotSubroute(subroute, dfhere, color)
    
    # Add labels and title
    plt.xlabel("X ", fontsize=12)
    plt.ylabel("Y ", fontsize=12)
    plt.title(f"Vehicle Routes - Instance {routes_data['instance']}", fontsize=14, weight='bold')
    
    # Add legend
    legend_elements = [plt.Line2D([0], [0], color=colorslist[i % len(colorslist)], lw=2, 
                                 label=f'Route {i+1}') for i in range(len(routes_data['routes']))]
    plt.legend(handles=legend_elements, loc='upper right', bbox_to_anchor=(1.15, 1))
    
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
if __name__ == "__main__":
    with open('./saved_routes/R25_solution_20250815_230158.json', 'r') as f:
        routes_data = json.load(f)

    instance_path = './data/json/R25.json'
    plotRoutes(routes_data, instance_path)
    plt.show()