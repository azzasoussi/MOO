def is_time_window_violated(route, instance, speed=1.0):
  for subroute in route:
    current_time = instance['depot']['ready_time']
    last_pos = 0
    for customer_id in subroute:
      customer = instance[f'customer_{customer_id}']
      distance = instance['distance_matrix'][last_pos][customer_id]
      travel_time = distance / speed
      current_time += travel_time
      if not (customer['ready_time'] <= current_time <= customer['due_time']):
        return False
      current_time += customer['service_time']
      last_pos = customer_id
  return True

  