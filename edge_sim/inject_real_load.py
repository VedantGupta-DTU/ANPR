import json

output_file = '/Users/VedantGupta1/deepseek ocr-2/edge_sim/pi5_sim.json'

with open(output_file, 'r') as f:
    data = json.load(f)

for service in data.get('Service', []):
    if service.get('attributes', {}).get('id') == 1:
        # Update parameters based on real video simulation latency report
        service['attributes']['cpu_demand'] = 4 # High intensity ONNX runtime load
        service['attributes']['memory_demand'] = 2048 # ~2GB RAM threshold
        service['attributes']['label'] = "video_pipeline_inference"
        # Detach from existing server so the scheduler can pick it up
        if 'relationships' in service:
            service['relationships']['server'] = None

# We must also ensure EdgeServer 1 doesn't have 0 max capacity for cpu
for server in data.get('EdgeServer', []):
    if server.get('attributes', {}).get('id') == 1:
        # Ensure our Pi 5 has the resources to run it
        server['attributes']['cpu'] = 4
        server['attributes']['memory'] = 8192

with open(output_file, 'w') as f:
    json.dump(data, f, indent=4)

print("Injected real video workload into pi5_sim.json successfully.")
