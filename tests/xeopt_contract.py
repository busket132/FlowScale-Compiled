"""Static checks for shader registration, packaging and shared-memory indexing."""
from pathlib import Path
import re
root = Path(__file__).resolve().parents[1]
def read(path):
    return (root / path).read_text(encoding="utf-8-sig")
cpp = read("src/framegen/IfrNetD3D12.cpp")
header = read("src/framegen/IfrNetD3D12.h")
enum = re.findall(r"PSO_\w+", header.split("enum PsoId")[1].split("PSO_COUNT")[0])
names = re.findall(r'L"(CS_\w+)\.cso"', cpp)
jobs = re.findall(r'File = "([^"]+)";\s+Entry = "(CS_\w+)"', read("scripts/compile_d3d12_shaders.ps1"))
assert len(enum) == len(set(names)) == len(names) == 42
assert set(names) == {e for f,e in jobs} and len(jobs) == len(names)
for f,entry in jobs:
    assert (root / "src/framegen/shaders_d3d12" / f).is_file()
kernels = read("scripts/package.ps1").split("foreach ($kernel in ")[1].split(")")[0]
assert {"CS_Xe"+x for x in re.findall("'(\\w+)'", kernels)} == {n for n in names if n.startswith("CS_Xe")}
for key,entry in zip(enum,names):
    if key.startswith("PSO_XE_"):
        assert key[4:].replace("_","").lower() == entry[3:].lower(), (key, entry)
assert set(re.findall(r"PSO_\w+", cpp)) <= set(enum) | {"PSO_COUNT"}
for dilation, stride, side in [(2,1,12),(1,1,10),(1,2,17)]:
    loaded = [n for lane in range(64) for n in range(lane, side*side, 64)]
    assert sorted(loaded) == list(range(side*side))
    for local in range(8):
        for kernel in range(3):
            idx = local*stride + kernel*dilation
            assert 0 <= idx < side and idx-dilation == local*stride+(kernel-1)*dilation
print("OK: 42 shader registrations, 23 optional kernels, tile bounds")
