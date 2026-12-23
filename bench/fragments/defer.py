from pathlib import Path
import subprocess
import sys
import tempfile


def fixed(source):
    start = source.index('template <int RT, bool GT, int Tiles')
    body = source[start:source.index('\n}', start) + 2] + '\n'
    with tempfile.TemporaryDirectory() as tmp:
        source_path = Path(tmp) / "dynamic"
        source_path.write_text(body)
        result = subprocess.run(["patch", "-s", "-F0", "-o", "-", source_path, "fixed.patch"],
                                text=True, stdout=subprocess.PIPE, check=True)
    return result.stdout.rstrip('\n')


def late(source):
    start = source.index('    float ir[Tiles][2];')
    end = source.index('    float acc[Tiles]', start)
    trigger = source.index('    if (MVM_TRIG) pdl_launch();', end)
    return source[:start] + source[end:trigger] + source[start:end] + source[trigger:]


fragment = Path('frag.cu').read_text()
marker = 'template <int RT, bool GT>\n__global__ __launch_bounds__(256, 2) void ref_mma_kernel'
code = fragment[:fragment.index(marker)]
transposed = fixed(fragment)
standard = fixed(Path(sys.argv[1]).read_text())
calls = ''
for prefix, body in [('raw', transposed), ('end', late(transposed)),
                     ('ref', late(standard)), ('std', standard)]:
    name = prefix + '_mma_kernel'
    code += body.replace('fix_mma_kernel', name) + '\n'
    for tiles in [1, 2]:
        calls += (f'cudaFuncSetAttribute({name}<1,false,{tiles}>,'
                  'cudaFuncAttributeMaxDynamicSharedMemorySize,0);\n')
print(code + 'void instantiate(){\n' + calls + '}')
