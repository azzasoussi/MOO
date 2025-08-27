import os
import io
from typing import Dict
from json import load, dump
import numpy as np

BASE_DIR = os.path.abspath(os.path.dirname(os.path.dirname(__file__)))

def calculate_distance(customer1, customer2):
    return ((customer1['coordinates']['x'] - customer2['coordinates']['x']) ** 2 + \
            (customer1['coordinates']['y'] - customer2['coordinates']['y']) ** 2) ** 0.5

def load_instance(file_path: str) -> Dict:
    with open(file_path, 'r') as f:
        return load(f)
    

def converttext2json(file_name):
    print(f'base directory is {BASE_DIR}')
    text_dir = os.path.join(BASE_DIR, 'data', 'text')
    json_dir = os.path.join(BASE_DIR, 'data', 'json')

    file_path = os.path.join(text_dir, file_name)
    json_data = {}
    customers = ['depot'] 
    numCustomers = 0

    with io.open(file_path, 'rt', newline='') as file_object:
        for line_count, line in enumerate(file_object, start=1):
            if line_count in [2, 3, 4, 6, 7, 8, 9]:
                continue  # Skip irrelevant lines
            elif line_count == 1:
                json_data['instance_name'] = line.strip()
            elif line_count == 5:
                values = line.strip().split()
                json_data['max_vehicle_number'] = int(values[0])
                json_data['vehicle_capacity'] = float(values[1])
            elif line_count == 10:
                values = line.strip().split()
                json_data['depot'] = {
                    'coordinates': {'x': float(values[1]), 'y': float(values[2])},
                    'demand': float(values[3]),
                    'ready_time': float(values[4]),
                    'due_time': float(values[5]),
                    'service_time': float(values[6]),
                }
            else: 
                values = line.strip().split()
                if not values:
                    continue
                customer_id = values[0]
                customer_key = f'customer_{customer_id}'
                json_data[customer_key] = {
                    'id': customer_id,
                    'coordinates': {'x': float(values[1]), 'y': float(values[2])},
                    'demand': float(values[3]),
                    'ready_time': float(values[4]),
                    'due_time': float(values[5]),
                    'service_time': float(values[6]),
                }
                customers.append(customer_key)  
                numCustomers += 1

    # Now generate distance matrix in correct order
    json_data['distance_matrix'] = [
    [calculate_distance(json_data[c1], json_data[c2]) for c2 in customers
    ] for c1 in customers
    ]

    json_data['number_of_clients'] = numCustomers
    json_file_name = f"{json_data['instance_name']}.json"
    json_file = os.path.join(json_dir, json_file_name)

    with io.open(json_file, 'wt', newline='') as file_object:
        dump(json_data, file_object, sort_keys=False, indent=4)

def spread_delta_prime(front_array: np.ndarray) -> float:
    # front_array shape: (N, M) for N points, M objectives
    if len(front_array) < 2:
        return 0.0
    # Sort by first objective for consistency
    fa = front_array[np.argsort(front_array[:, 0])]
    d = np.linalg.norm(fa[1:] - fa[:-1], axis=1)
    dbar = d.mean()
    if dbar == 0:
        return 0.0
    return np.sum(np.abs(d - dbar)) / (len(d) * dbar)

def split_routes(global_route: list) -> list:
    routes = []
    current_route = []

    for node in global_route:
        if node == 0:
            if current_route:  # Only add if there are clients in the current route
                routes.append(current_route)
                current_route = []
        else:
            current_route.append(node)
    return routes

def route_ids_to_clients(route_ids, all_clients):
    clients_in_route = []
    for client_id in route_ids:
        if client_id == 0:  
            continue
        client = next((c for c in all_clients if int(c.id) == int(client_id)), None)
        if client is None:
            raise ValueError(f"Client ID {client_id} not found in clients list")
        clients_in_route.append(client)
    return clients_in_route

def calculate_time_violations(route, depot, distance_matrix, speed=1.0):
    # Remove the self parameter and clients parameter since you don't need them
    total_violations = 0.0
    current_time = depot.ready_time
    last_location = 0

    for client in route:
        distance = distance_matrix[last_location][int(client.id)]
        travel_time = distance / speed
        current_time += travel_time

        if current_time < client.ready_time:
            total_violations += client.ready_time - current_time
            current_time = client.ready_time

        if current_time > client.due_time:
            total_violations += current_time - client.due_time

        current_time += client.service_time
        last_location = int(client.id)

    return total_violations

def calc_time_violations_global(global_route, clients, depot, distance_matrix):
    routes = split_routes(global_route)
    total_tv = 0
    for route in routes:
        route_of_clients = route_ids_to_clients(route, clients)
        total_tv += calculate_time_violations(route_of_clients, depot, distance_matrix)
    return total_tv
    
