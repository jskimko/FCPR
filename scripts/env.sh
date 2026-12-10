# Source in every new shell: activates mlir-aie's venv and puts its tools on PATH.
_aie=$(cd "$(dirname "${BASH_SOURCE[0]}")/../submodules/mlir-aie" && pwd)
source "$_aie/ironenv/bin/activate"
source "$_aie/utils/env_setup.sh"
unset _aie
