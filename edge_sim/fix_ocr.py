import json

output_file = '/Users/VedantGupta1/deepseek ocr-2/edge_sim/ocr_sim_pi5.json'

with open(output_file, 'r') as f:
    data = json.load(f)

for server in data.get('EdgeServer', []):
    if server.get('attributes', {}).get('id') == 1:
        server['relationships']['container_layers'] = [
            {"class": "ContainerLayer", "id": 1}
        ]

with open(output_file, 'w') as f:
    json.dump(data, f, indent=4)

print("Fixed ocr_sim_pi5.json successfully.")
