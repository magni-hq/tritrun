"""Instantiate padded projection probes at both occupancy bounds."""
from pathlib import Path
import sys

root = Path(sys.argv[1])
source = (root / 'padded.cu').read_text()
end = source.index('\n}', source.index('void mvm_mma_kernel(')) + 2
source = source[:end].replace('Tiles == 2 || Tiles == 4', 'Tiles >= 2 && Tiles <= 4')
source += '\nvoid instantiate() {\n'
for tiles in (2, 3, 4):
    source += (f'cudaFuncSetAttribute(mvm_mma_kernel<1,false,{tiles},true>,'
               'cudaFuncAttributeMaxDynamicSharedMemorySize,0);\n')
source += '}\n'
for bound in (1, 2):
    (root / f'b{bound}.cu').write_text(source.replace('Tiles == 4 ? 1 : 2', str(bound)))
