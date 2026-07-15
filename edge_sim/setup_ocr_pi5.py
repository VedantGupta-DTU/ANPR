import json

input_file = '/Users/VedantGupta1/deepseek ocr-2/edge_sim/ocr_sim.json'
output_file = '/Users/VedantGupta1/deepseek ocr-2/edge_sim/ocr_sim_pi5.json'

with open(input_file, 'r') as f:
    data = json.load(f)

for server in data.get('EdgeServer', []):
    if server.get('attributes', {}).get('id') == 1:
        server['attributes']['model_name'] = 'Raspberry Pi 5'
        server['attributes']['memory'] = 8192
        server['attributes']['power_model_parameters']['max_power_consumption'] = 12
        server['attributes']['power_model_parameters']['static_power_percentage'] = 0.25

with open(output_file, 'w') as f:
    json.dump(data, f, indent=4)

print("Generated ocr_sim_pi5.json successfully.")
