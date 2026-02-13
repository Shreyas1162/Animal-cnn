from waitress import serve
from app import app
import socket

# Get local IP address to print it
hostname = socket.gethostname()
try:
    local_ip = socket.gethostbyname(hostname)
except:
    local_ip = "127.0.0.1"

print("=" * 60)
print("DOG THERMAL CLASSIFIER - PRODUCTION SERVER")
print("=" * 60)
print(f"Status:  Online")
print(f"Host:    0.0.0.0 (Accessible on local network)")
print(f"Port:    5001")
print("-" * 60)
print(f"Access locally:      http://127.0.0.1:5001")
print(f"Access from network: http://{local_ip}:5001")
print("=" * 60)
print("Press Ctrl+C to stop the server")

# Run the server
serve(app, host='0.0.0.0', port=5001, threads=6)
