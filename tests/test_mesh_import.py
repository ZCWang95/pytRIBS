import subprocess
import sys


def test_mesh_imports_without_docker():
    # None in sys.modules makes `import docker` raise ImportError, installed or not
    code = ("import sys; sys.modules['docker'] = None; "
            "from pytRIBS.mesh.mesh import GenerateMesh, MeshFromPSLG")
    result = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
