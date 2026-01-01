---
id: "runpod_provisioning_golden"
source_url: "https://github.com/runpod/runpod-python"
source_repo: "runpod/runpod-python"
repo_stars: 500
tags: ["infrastructure", "cloud", "runpod", "deployment", "provisioning"]
---

## Problem
Programmatically provision GPU instances on RunPod for training.
- Create secure pod with specific GPU (e.g., A6000)
- Mount network volume for persistent storage
- Wait for pod readiness (SSH/HTTP)
- Configure environment (Docker image, env vars)

## Solution
```python
# path: scripts/provision_pod.py
import runpod
import time
import requests
import os
from typing import Optional, Dict, Any

class RunPodProvisioner:
    """Manages RunPod GPU instances."""
    
    def __init__(self, api_key: str = None):
        self.api_key = api_key or os.getenv("RUNPOD_API_KEY")
        if not self.api_key:
            raise ValueError("RUNPOD_API_KEY not set")
        runpod.api_key = self.api_key

    def create_training_pod(
        self,
        name: str,
        image_name: str = "nvidia/cuda:12.1.0-cudnn8-devel-ubuntu22.04",
        gpu_type: str = "NVIDIA RTX A6000",
        volume_mount_path: str = "/workspace",
        network_volume_id: Optional[str] = None,
        ports: str = "8888/http,22/tcp",
        timeout: int = 600,
    ) -> Dict[str, Any]:
        """
        Create RunPod GPU pod and wait for readiness.
        """
        
        print(f"Creating pod '{name}' with {gpu_type}...")
        
        # Build configuration
        pod_config = {
            "name": name,
            "imageName": image_name,
            "gpuTypeId": gpu_type,
            "cloudType": "SECURE", 
            "ports": ports,
            "containerDiskInGb": 50,
            "volumeInGb": 0, # Relying on network volume or container disk
            "dockerArgs": "--shm-size=16g",  # Essential for PyTorch loaders
            "env": {
                "JUPYTER_TOKEN": os.getenv("JUPYTER_TOKEN", "securetokenset"),
                "WANDB_API_KEY": os.getenv("WANDB_API_KEY", ""),
            }
        }
        
        if network_volume_id:
            pod_config["networkVolumeId"] = network_volume_id
            pod_config["volumeMountPath"] = volume_mount_path
            
        try:
            pod = runpod.create_pod(**pod_config)
            pod_id = pod["id"]
            print(f"Pod created: {pod_id}")
        except Exception as e:
            raise RuntimeError(f"Failed to create pod: {e}")

        # Wait loop
        print(f"Waiting for pod {pod_id} to be ready (timeout={timeout}s)...")
        start_time = time.time()
        
        while time.time() - start_time < timeout:
            try:
                pod_info = runpod.get_pod(pod_id)
                status = pod_info.get('desiredStatus', 'UNKNOWN')
                
                # Check runtime state
                runtime = pod_info.get("runtime", {})
                if runtime and runtime.get("uptimeInSeconds", 0) > 10:
                    # Optional: Check optional HTTP service
                    if self.check_service_ready(pod_info, port=8888):
                        print(f"✓ Pod ready! ({time.time() - start_time:.1f}s)")
                        return self.format_pod_info(pod_info)
                    
            except Exception as e:
                print(f"Warning polling pod status: {e}")
                
            print(f"  Status: {status}...", end="\r")
            time.sleep(10)
        
        raise TimeoutError(f"Pod not ready after {timeout}s")

    def check_service_ready(self, pod_info: dict, port: int = 8888) -> bool:
        """Check if HTTP service on proxy is responding."""
        try:
            # RunPod proxy URL format
            url = f"https://{pod_info['id']}-{port}.proxy.runpod.net"
            response = requests.get(url, timeout=2)
            return response.status_code < 500  # Accept 200, 401, 403 (service is up)
        except requests.exceptions.RequestException:
            return False

    def format_pod_info(self, pod_info: dict) -> dict:
        """Extract connection info."""
        pod_id = pod_info["id"]
        return {
            "id": pod_id,
            "name": pod_info["name"],
            "gpu": pod_info.get("gpuCount", 1),
            "ssh_command": f"ssh root@{pod_id}-22.proxy.runpod.net -p 22", # Requires SSH pubkey setup in RunPod account
            "jupyter_url": f"https://{pod_id}-8888.proxy.runpod.net",
            "hourly_rate": pod_info.get("costPerHr", 0),
        }

if __name__ == "__main__":
    # Example usage
    provisioner = RunPodProvisioner()
    try:
        pod = provisioner.create_training_pod(
            name="ghostshell-trainer-1",
            gpu_type="NVIDIA RTX A6000",
            # network_volume_id="your-vol-id"
        )
        print("\nDeployment Successful!")
        print(f"SSH: {pod['ssh_command']}")
        print(f"Jupyter: {pod['jupyter_url']}")
    except Exception as e:
        print(f"\nDeployment failed: {e}")
```

## Key Techniques
- **Blocking Wait Strategy**: Polls API until `uptimeInSeconds > threshold` to ensure container is actually running before returning.
- **Service Verification**: Checks the HTTP proxy endpoint 404/200/403 status to confirm internal services (like Jupyter/API) are reachable.
- **Volume Mounting**: Attaches persistent network storage to `/workspace` for data persistence independent of pod lifecycle.
- **Docker shm-size**: Explicitly sets shared memory `16g` to prevent PyTorch `DataLoader` crashes during training.
- **Secrets Injection**: Passes WandB/Jupyter tokens via environment variables rather than command arguments.
